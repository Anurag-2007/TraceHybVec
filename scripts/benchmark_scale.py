"""Scalability evaluation for TRACE FTS5 + MiniLM + Hybrid Exp-B across ~500, ~5k, and ~20k functions."""

import ast
import hashlib
import os
from pathlib import Path
import random
import sqlite3
import statistics
import sys
import tempfile
import time
import tracemalloc

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory import lookup, semantic
from scripts.compare_search import OnnxMiniLMEmbedder, _extract_ast_nodes


def _collect_python_files(roots: list[Path], target_funcs: int) -> list[tuple[str, Path]]:
    """Collect real Python files from given roots until target_funcs AST functions are reached."""
    collected = []
    count = 0
    for root in roots:
        if not root.exists():
            continue
        for fpath in sorted(root.rglob("*.py")):
            if "__pycache__" in fpath.parts:
                continue
            try:
                src = fpath.read_text(encoding="utf-8", errors="replace")
                nodes = _extract_ast_nodes(fpath.name, src)
            except Exception:
                continue
            if not nodes:
                continue
            rel = f"{root.name}/{fpath.relative_to(root).as_posix()}"
            collected.append((rel, fpath))
            count += len(nodes)
            if count >= target_funcs:
                return collected
    return collected


def _build_disk_corpus(db_path: Path, files: list[tuple[str, Path]], embedder: OnnxMiniLMEmbedder):
    tracemalloc.start()
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        CREATE TABLE graph_nodes(
            id TEXT PRIMARY KEY, name TEXT, qualified_name TEXT, kind TEXT,
            path TEXT, line INTEGER, end_line INTEGER, parent_id TEXT
        );
        CREATE TABLE structural_fragments(file TEXT PRIMARY KEY, source_hash TEXT);
        CREATE TABLE symbols(id INTEGER PRIMARY KEY, file TEXT, line INTEGER, name TEXT, kind TEXT);
        CREATE VIRTUAL TABLE symbols_fts USING fts5(name, file, kind, signature, tokenize='porter unicode61');
        CREATE INDEX idx_graph_nodes_path_line_name ON graph_nodes(path, line, name);
        CREATE TABLE semantic_vectors(
            kind TEXT NOT NULL, key TEXT NOT NULL, stamp TEXT NOT NULL, digest TEXT NOT NULL,
            model TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(kind,key)
        );
        """
    )
    sym_id = 1
    docs = []
    for rel, fpath in files:
        raw = fpath.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        conn.execute("INSERT OR IGNORE INTO structural_fragments VALUES (?, ?)", (rel, digest))
        text = raw.decode("utf-8", "replace")
        lines = text.splitlines()
        for nid, name, qname, kind, _, line, end_line, parent_id in _extract_ast_nodes(rel, text):
            conn.execute(
                "INSERT OR IGNORE INTO graph_nodes VALUES (?,?,?,?,?,?,?,?)",
                (nid, name, qname, kind, rel, line, end_line, parent_id),
            )
            conn.execute("INSERT INTO symbols VALUES (?,?,?,?,?)", (sym_id, rel, line, name, kind))
            conn.execute(
                "INSERT INTO symbols_fts(rowid,name,file,kind,signature) VALUES (?,?,?,?,?)",
                (sym_id, name, rel, kind, qname),
            )
            sym_id += 1
            excerpt = "\n".join(lines[line - 1 : min(end_line, line + 25)])[:1500]
            if excerpt:
                doc_text = f"{name}. {rel}. {excerpt}"
                docs.append((nid, digest, name, doc_text))
    conn.commit()
    lookup.publish_terms(conn, docs)

    # Batch encode embeddings
    batch_size = 64
    vec_rows = []
    for i in range(0, len(docs), batch_size):
        chunk = docs[i : i + batch_size]
        vecs = embedder.encode([d[3] for d in chunk])
        for (nid, stamp, _, doc_text), vec in zip(chunk, vecs, strict=True):
            vec_rows.append(
                ("code", nid, stamp, hashlib.sha256(doc_text.encode()).hexdigest(), semantic.MINILM.version, vec.astype("<f4").tobytes())
            )
    conn.executemany("INSERT OR IGNORE INTO semantic_vectors VALUES (?,?,?,?,?,?)", vec_rows)
    conn.commit()
    index_s = time.perf_counter() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    semantic._model = lambda kind: embedder  # type: ignore[assignment]
    return conn, len(docs), index_s, peak_mem / (1024 * 1024)


def _eval_scale(label: str, files: list[tuple[str, Path]], embedder: OnnxMiniLMEmbedder):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "scale.db"
        conn, n_funcs, index_s, peak_mb = _build_disk_corpus(db_path, files, embedder)
        db_mb = db_path.stat().st_size / (1024 * 1024)
        vec_bytes = conn.execute("SELECT SUM(LENGTH(vector)) FROM semantic_vectors").fetchone()[0] or 0
        vec_mb = vec_bytes / (1024 * 1024)

        # Sample 20 labelled queries from actual indexed functions (10 exact + 10 natural-language)
        sample_rows = conn.execute(
            "SELECT name, path FROM graph_nodes WHERE length(name) > 5 ORDER BY RANDOM() LIMIT 20"
        ).fetchall()
        queries = []
        for idx, r in enumerate(sample_rows):
            if idx < 10:
                queries.append((r["name"], r["name"]))
            else:
                words = r["name"].replace("_", " ").strip()
                queries.append((f"function to {words} in {Path(r['path']).stem}", r["name"]))

        modes = ["FTS-only", "Vec-only", "Hybrid-ExpB"]
        cold_t = {m: [] for m in modes}
        warm_t = {m: [] for m in modes}
        hits = {m: 0 for m in modes}
        mrrs = {m: 0.0 for m in modes}

        for m in modes:
            for q, expected in queries:
                semantic.clear_query_cache()
                t0 = time.perf_counter()
                if m == "FTS-only":
                    exact = lookup.exact_nodes(conn, q)
                    rows = exact if exact else lookup.fuse(
                        (lookup.body_nodes(conn, q, "code"), 0.65),
                        (lookup.lexical_nodes(conn, q, 8, "code"), 0.35),
                    )
                elif m == "Vec-only":
                    rows, _ = semantic._rank(conn, q, "code", "code", limit=20)
                else:
                    exact = lookup.exact_nodes(conn, q)
                    if exact:
                        rows = exact
                    else:
                        fts = lookup.fuse(
                            (lookup.body_nodes(conn, q, "code"), 0.65),
                            (lookup.lexical_nodes(conn, q, 8, "code"), 0.35),
                        )
                        rows, _ = semantic.rank_code(conn, q, fts, "code", weights=(1.0, 1.0), limit=20, k=10)
                cold_t[m].append((time.perf_counter() - t0) * 1000)

                names = [r["name"] for r in rows[:3]]
                if expected in names:
                    hits[m] += 1
                    mrrs[m] += 1.0 / (names.index(expected) + 1)

            # Warm pass (2 trials)
            for _ in range(2):
                for q, _ in queries:
                    t0 = time.perf_counter()
                    if m == "FTS-only":
                        exact = lookup.exact_nodes(conn, q)
                        _ = exact if exact else lookup.fuse(
                            (lookup.body_nodes(conn, q, "code"), 0.65),
                            (lookup.lexical_nodes(conn, q, 8, "code"), 0.35),
                        )
                    elif m == "Vec-only":
                        semantic._rank(conn, q, "code", "code", limit=20)
                    else:
                        exact = lookup.exact_nodes(conn, q)
                        if not exact:
                            fts = lookup.fuse(
                                (lookup.body_nodes(conn, q, "code"), 0.65),
                                (lookup.lexical_nodes(conn, q, 8, "code"), 0.35),
                            )
                            semantic.rank_code(conn, q, fts, "code", weights=(1.0, 1.0), limit=20, k=10)
                    warm_t[m].append((time.perf_counter() - t0) * 1000)

        conn.close()
        print(f"\n=== {label}: {n_funcs} functions | Index={index_s:.2f}s | DB={db_mb:.2f}MB | Vecs={vec_mb:.2f}MB | PeakMem={peak_mb:.1f}MB ===")
        print(f"{'Mode':<14} | {'R@3':>5} | {'MRR':>5} | {'Coldp50':>7} | {'Coldp95':>7} | {'Warmp50':>7} | {'Warmp95':>7}")
        print("-" * 68)
        for m in modes:
            cs = sorted(cold_t[m])
            ws = sorted(warm_t[m])
            cp95 = cs[int(0.95 * (len(cs) - 1))]
            wp95 = ws[int(0.95 * (len(ws) - 1))]
            print(
                f"{m:<14} | {hits[m]/len(queries):>5.2f} | {mrrs[m]/len(queries):>5.2f} | "
                f"{statistics.median(cs):>7.2f} | {cp95:>7.2f} | {statistics.median(ws):>7.2f} | {wp95:>7.2f}"
            )


def main():
    repo_root = Path(__file__).resolve().parent.parent
    embedder = OnnxMiniLMEmbedder(repo_root / ".models" / "minilm")
    site_pkgs = repo_root / ".venv" / "Lib" / "site-packages"

    f_500 = _collect_python_files([repo_root / "memory"], 500)
    f_5k = _collect_python_files([repo_root / "memory", repo_root / "benchmark", repo_root / "tests", site_pkgs], 5000)
    f_20k = _collect_python_files([repo_root / "memory", repo_root / "benchmark", repo_root / "tests", site_pkgs], 20000)

    _eval_scale("Small (~500)", f_500, embedder)
    _eval_scale("Medium (~5k)", f_5k, embedder)
    _eval_scale("Large (~20k)", f_20k, embedder)


if __name__ == "__main__":
    main()
