"""Benchmark and compare FTS-only, Vector-only, and Hybrid search variants in TRACE."""

import ast
import hashlib
from pathlib import Path
import random
import sqlite3
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from memory import lookup, semantic


class OnnxMiniLMEmbedder:
    """Real MiniLM ONNX embedder using .models/minilm."""

    def __init__(self, model_dir: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros(ids.shape, dtype=np.int64)
        hidden = self.session.run(None, feed)[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.maximum(norms, 1e-9)).astype(np.float32)


def _extract_ast_nodes(rel_path: str, source: str):
    """Extract top-level functions, class methods, nested functions, and async functions."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    nodes = []

    def visit(node, scope_parts):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, [*scope_parts, child.name])
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if scope_parts and isinstance(node, ast.ClassDef) else "function"
                qname = ".".join([rel_path, *scope_parts, child.name])
                nid = f"{rel_path}::{'.'.join([*scope_parts, child.name])}@{child.lineno}"
                end_line = getattr(child, "end_lineno", child.lineno + 20)
                nodes.append((nid, child.name, qname, kind, rel_path, child.lineno, end_line, None))
                visit(child, [*scope_parts, child.name])

    visit(tree, [])
    return nodes


def build_real_corpus(repo_root: Path, embedder: OnnxMiniLMEmbedder) -> tuple[sqlite3.Connection, float]:
    t0 = time.perf_counter()
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE graph_nodes(
            id TEXT PRIMARY KEY, name TEXT, qualified_name TEXT, kind TEXT,
            path TEXT, line INTEGER, end_line INTEGER, parent_id TEXT
        );
        CREATE TABLE structural_fragments(file TEXT PRIMARY KEY, source_hash TEXT);
        CREATE TABLE symbols(id INTEGER PRIMARY KEY, file TEXT, line INTEGER, name TEXT, kind TEXT);
        CREATE VIRTUAL TABLE symbols_fts USING fts5(name, file, kind, signature, tokenize='porter unicode61');
        CREATE INDEX idx_graph_nodes_path_line_name ON graph_nodes(path, line, name);
        """
    )
    py_files = sorted((repo_root / "memory").glob("*.py"))
    sym_id = 1
    for fpath in py_files:
        rel = fpath.relative_to(repo_root).as_posix()
        raw = fpath.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        conn.execute("INSERT INTO structural_fragments VALUES (?, ?)", (rel, digest))
        text = raw.decode("utf-8", "replace")
        for nid, name, qname, kind, path, line, end_line, parent_id in _extract_ast_nodes(rel, text):
            conn.execute("INSERT INTO graph_nodes VALUES (?,?,?,?,?,?,?,?)", (nid, name, qname, kind, path, line, end_line, parent_id))
            conn.execute("INSERT INTO symbols VALUES (?,?,?,?,?)", (sym_id, path, line, name, kind))
            conn.execute("INSERT INTO symbols_fts(rowid,name,file,kind,signature) VALUES (?,?,?,?,?)", (sym_id, name, path, kind, qname))
            sym_id += 1
    conn.commit()
    lookup.rebuild_terms(conn, repo_root)

    docs = list(lookup.code_documents(conn, repo_root))
    vecs = embedder.encode([text for _, _, _, text in docs])
    conn.execute(
        """
        CREATE TABLE semantic_vectors(
            kind TEXT NOT NULL, key TEXT NOT NULL, stamp TEXT NOT NULL, digest TEXT NOT NULL,
            model TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(kind,key)
        )
        """
    )
    for (key, stamp, _, text), vec in zip(docs, vecs, strict=True):
        conn.execute(
            "INSERT INTO semantic_vectors VALUES (?,?,?,?,?,?)",
            ("code", key, stamp, hashlib.sha256(text.encode()).hexdigest(), semantic.MINILM.version, vec.astype("<f4").tobytes()),
        )
    semantic._model = lambda kind: embedder  # type: ignore[assignment]
    return conn, (time.perf_counter() - t0) * 1000


def _run_mode(conn: sqlite3.Connection, q: str, mode: str):
    exact = lookup.exact_nodes(conn, q)
    if mode == "FTS-only":
        return exact if exact else lookup.fuse((lookup.body_nodes(conn, q, "code"), 0.65), (lookup.lexical_nodes(conn, q, 8, "code"), 0.35))
    if mode == "Vec-only":
        rows, _ = semantic._rank(conn, q, "code", "code", limit=12)
        return rows
    if exact:
        return exact
    fts_rows = lookup.fuse((lookup.body_nodes(conn, q, "code"), 0.65), (lookup.lexical_nodes(conn, q, 8, "code"), 0.35))
    if mode == "Hybrid-Base":
        rows, _ = semantic.rank_code(conn, q, fts_rows, "code", weights=(0.4, 0.6), limit=12, k=10)
        return rows
    if mode == "Exp-A (1.0/1.0)":
        rows, _ = semantic.rank_code(conn, q, fts_rows, "code", weights=(1.0, 1.0), limit=12, k=10)
        return rows
    if mode == "Exp-B (depth=20)":
        rows, _ = semantic.rank_code(conn, q, fts_rows, "code", weights=(1.0, 1.0), limit=20, k=10)
        return rows
    if mode == "Exp-C (scored)":
        rows, _ = semantic.rank_code_scored(conn, q, fts_rows, "code", weights=(0.45, 0.55), limit=20)
        return rows
    raise ValueError(mode)


def evaluate():
    repo_root = Path(__file__).resolve().parent.parent
    model_dir = repo_root / ".models" / "minilm"
    if not (model_dir / "onnx" / "model_quantized.onnx").exists():
        raise SystemExit(f"Model not found in {model_dir}.")

    t_init0 = time.perf_counter()
    embedder = OnnxMiniLMEmbedder(model_dir)
    init_ms = (time.perf_counter() - t_init0) * 1000
    conn, index_ms = build_real_corpus(repo_root, embedder)
    total_docs = conn.execute("SELECT COUNT(*) FROM semantic_vectors").fetchone()[0]
    print(f"Model init: {init_ms:.1f} ms | Corpus index ({total_docs} AST functions/methods): {index_ms:.1f} ms\n")

    queries = [
        ("superseded_map", {"superseded_map"}),
        ("map events that replace older ones", {"superseded_map"}),
        ("find call graph edges between functions", {"impact", "extract_calls", "callers"}),
        ("redact secrets from text", {"redact_text", "redact_value"}),
        ("lexical_nodes", {"lexical_nodes"}),
        ("hide api keys and credentials in logs", {"redact_text", "redact_value"}),
        ("which files depend on a changed symbol", {"impact", "find_change_impact", "changed_symbols"}),
        ("combine ranked lists from multiple retrievers", {"fuse", "rank_code", "rank_events"}),
        ("prune outdated or replaced memories", {"superseded_map"}),
        ("embed code snippets into dense vectors", {"encode", "code_documents"}),
        ("how do we prevent sensitive tokens or passwords from leaking into stored memory cards", {"redact_text", "redact_value"}),
        ("when a function signature changes how do we trace every caller and downstream module affected", {"impact", "find_change_impact", "find_callers"}),
        ("merge multiple ranked search result lists using reciprocal rank fusion weights", {"fuse"}),
        ("read source file bytes safely from disk and verify sha256 content hash", {"source_excerpt", "read_source"}),
        ("filter out deprecated or overridden decision records before returning context", {"superseded_map", "discovery_filter"}),
        ("why did my search return stale code after i edited the file without reindexing", {"rebuild_terms", "_staleness"}),
        ("where do we normalize camelCase and snake_case identifier names before indexing into fts5", {"publish_terms", "_identifier_parts"}),
        ("i want to know which downstream tests or modules break if i modify this class method", {"impact", "find_change_impact"}),
        ("how are bearer tokens and api secrets scrubbed before writing events to sqlite", {"redact_text", "redact_value"}),
        ("when semantic onnx model fails to load how does lookup gracefully degrade to keyword search", {"rank_code", "_rank"}),
        # 40 additional diverse queries (60 total)
        ("exact_nodes", {"exact_nodes"}),
        ("body_nodes", {"body_nodes"}),
        ("rebuild_terms", {"rebuild_terms"}),
        ("publish_terms", {"publish_terms"}),
        ("code_documents", {"code_documents"}),
        ("find_callers", {"find_callers"}),
        ("changed_symbols", {"changed_symbols"}),
        ("search_context", {"search_context"}),
        ("lookup_code", {"lookup_code"}),
        ("search_events", {"search_events"}),
        ("resolve a file path and symbol name separated by double colon", {"exact_nodes"}),
        ("split camelCase and snake_case identifiers into lowercase tokens", {"_identifier_parts", "_identifier_aliases"}),
        ("quote and escape special characters for sqlite fts5 match query", {"fts_query"}),
        ("check if project memory database schema needs migration or upgrade", {"_upgrade_search_indexes", "ensure_task_schema"}),
        ("compute sha256 digest of a file on disk", {"_digest", "_stage_verified_asset", "source_excerpt"}),
        ("detect whether a file path belongs to unit tests or production code", {"is_test_path", "_is_test", "discovery_filter"}),
        ("fetch incoming and outgoing function call edges for a symbol", {"_wiring", "callers", "callees"}),
        ("format bounded json cards without exceeding maximum character budget", {"_card", "lookup"}),
        ("load local onnx model and tokenizer with checksum verification", {"_stage_verified_asset", "_model", "__init__"}),
        ("encode text batches into normalized 384 dimensional embeddings", {"encode"}),
        ("find recent decisions and investigations related to a symbol", {"candidates", "_card"}),
        ("record a new episodic event into sqlite", {"record_event", "_insert_event"}),
        ("search past agent transcripts and conversation messages", {"search_transcripts", "search_context"}),
        ("extract python ast definitions classes and imports", {"extract_calls", "_definition_nodes"}),
        ("check if indexed source hash matches current file on disk", {"_staleness", "freshness", "source_excerpt"}),
        ("how does trace redact api keys from nested dictionaries and lists", {"redact_value", "redact_text"}),
        ("where do we filter out test files when discovery scope is code", {"discovery_filter", "is_test_path"}),
        ("how are multiple fts channels combined using reciprocal rank fusion", {"fuse"}),
        ("what happens when semantic_vectors table does not exist in sqlite", {"_rank", "_table_exists"}),
        ("how do we extract git commit history and changed files", {"get_git_history", "commit_files", "changed_symbols"}),
        ("remove all rows from fts5 virtual table before reindexing", {"publish_terms", "rebuild_terms"}),
        ("truncate long source code excerpts to fit within character limit", {"source_excerpt"}),
        ("prevent prompt injection by prepending safety notice to lookup output", {"lookup"}),
        ("rank episodic events using semantic vector similarity", {"rank_events", "_rank"}),
        ("open sqlite connection with wal mode and row factory", {"connect", "open_db"}),
        ("parse cli arguments for trace lookup command", {"main", "cli"}),
        ("list installed plugins and verify their entrypoints", {"inventory", "is_trace_plugin_entry"}),
        ("find symbols whose signature or body changed between commits", {"changed_symbols", "changed_definitions"}),
        ("clear all cached semantic vectors and rebuild from scratch", {"rebuild", "clear"}),
        ("check if query is an exact identifier or natural language", {"exact_nodes", "_rank"}),
    ]

    modes = ["FTS-only", "Vec-only", "Hybrid-Base", "Exp-A (1.0/1.0)", "Exp-B (depth=20)", "Exp-C (scored)"]
    # Warm-up
    for m in modes:
        _run_mode(conn, queries[0][0], m)

    rng = random.Random(42)
    cold_timings = {m: [] for m in modes}
    warm_timings = {m: [] for m in modes}
    cold_stats = {m: {"hits": 0, "misses": 0} for m in modes}
    warm_stats = {m: {"hits": 0, "misses": 0} for m in modes}
    last_results = {m: {} for m in modes}

    for _ in range(5):
        order = list(queries)
        rng.shuffle(order)
        for m in modes:
            # Cold pass for mode m: clear cache before each query (outside timer)
            for q, _ in order:
                semantic.clear_query_cache()
                b = semantic.query_cache_info()
                t0 = time.perf_counter()
                cold_rows = _run_mode(conn, q, m)
                cold_timings[m].append((time.perf_counter() - t0) * 1000)
                a = semantic.query_cache_info()
                cold_stats[m]["hits"] += a["hits"] - b["hits"]
                cold_stats[m]["misses"] += a["misses"] - b["misses"]

            # Warm pass for mode m: pre-populate cache (outside timer), then time
            semantic.clear_query_cache()
            for q, _ in order:
                _run_mode(conn, q, m)
            for q, _ in order:
                b = semantic.query_cache_info()
                t0 = time.perf_counter()
                warm_rows = _run_mode(conn, q, m)
                warm_timings[m].append((time.perf_counter() - t0) * 1000)
                a = semantic.query_cache_info()
                warm_stats[m]["hits"] += a["hits"] - b["hits"]
                warm_stats[m]["misses"] += a["misses"] - b["misses"]
                last_results[m][q] = warm_rows

    # Print per-query diagnostics comparing FTS-only, Vec-only, and Exp-A (1.0/1.0)
    for q, expected in queries:
        fts_names = [r["name"] for r in last_results["FTS-only"][q][:5]]
        vec_names = [r["name"] for r in last_results["Vec-only"][q][:5]]
        hyb_names = [r["name"] for r in last_results["Exp-A (1.0/1.0)"][q][:5]]
        print(f"QUERY: {q}")
        print(f"EXPECTED: {sorted(expected)}")
        print("FTS TOP 5:", fts_names)
        print("VECTOR TOP 5:", vec_names)
        print("HYBRID TOP 5:", hyb_names)
        fts_hit = any(n in expected for n in fts_names[:3])
        vec_hit = any(n in expected for n in vec_names[:3])
        hyb_hit = any(n in expected for n in hyb_names[:3])
        print(f"RESULT: FTS={'HIT' if fts_hit else 'MISS'} | VECTOR={'HIT' if vec_hit else 'MISS'} | HYBRID={'HIT' if hyb_hit else 'MISS'}")
        fts_only = [n for n in fts_names if n not in vec_names]
        vec_only = [n for n in vec_names if n not in fts_names]
        print(f"UNIQUE CONTRIBUTIONS: FTS-only={fts_only} | Vector-only={vec_only}")
        def _rank_of(names):
            for idx, n in enumerate(names, 1):
                if n in expected:
                    return idx
            return None
        print(f"RANKING CHANGES: FTS={_rank_of(fts_names)} | Vector={_rank_of(vec_names)} | Hybrid={_rank_of(hyb_names)}\n")

    print("Per-mode cache stats (5 trials x 60 queries):")
    for m in modes:
        print(f"  {m:<18} Cold={cold_stats[m]} | Warm={warm_stats[m]}")
    print(f"{'Mode':<18} | {'R@3':>5} | {'R@5':>5} | {'MRR':>5} | {'P@3':>5} | {'ColdAvg':>7} | {'ColdMed':>7} | {'Coldp95':>7} | {'WarmAvg':>7} | {'WarmMed':>7} | {'Warmp95':>7}")
    print("-" * 108)
    for m in modes:
        r3s, r5s, mrrs, p3s = [], [], [], []
        for q, expected in queries:
            names = [r["name"] for r in last_results[m][q]]
            r3s.append(1.0 if any(n in expected for n in names[:3]) else 0.0)
            r5s.append(1.0 if any(n in expected for n in names[:5]) else 0.0)
            rr = 0.0
            for idx, n in enumerate(names[:5], 1):
                if n in expected:
                    rr = 1.0 / idx
                    break
            mrrs.append(rr)
            p3s.append(sum(1 for n in names[:3] if n in expected) / 3.0)
        cts = sorted(cold_timings[m])
        cp95 = cts[int(0.95 * (len(cts) - 1))]
        wts = sorted(warm_timings[m])
        wp95 = wts[int(0.95 * (len(wts) - 1))]
        print(
            f"{m:<18} | {sum(r3s)/len(r3s):>5.2f} | {sum(r5s)/len(r5s):>5.2f} | "
            f"{sum(mrrs)/len(mrrs):>5.2f} | {sum(p3s)/len(p3s):>5.2f} | "
            f"{statistics.mean(cts):>7.2f} | {statistics.median(cts):>7.2f} | {cp95:>7.2f} | "
            f"{statistics.mean(wts):>7.2f} | {statistics.median(wts):>7.2f} | {wp95:>7.2f}"
        )


if __name__ == "__main__":
    evaluate()
