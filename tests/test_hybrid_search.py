"""Tests for FTS-only, Vector-only, and Hybrid (FTS + Vec) search in TRACE."""

import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from memory import lookup, semantic, store


class _ConceptEmbedder:
    """Deterministic lightweight embedder mapping semantic concepts to unit vectors."""

    CONCEPTS = [
        ("auth", ("auth", "login", "credential", "password", "token", "jwt", "session", "verify", "expire")),
        ("network", ("http", "request", "retry", "backoff", "timeout", "socket", "fetch", "url")),
        ("database", ("sql", "sqlite", "query", "db", "database", "connection", "pool", "transaction")),
        ("cache", ("cache", "memoize", "ttl", "evict", "redis", "store")),
    ]

    def __init__(self, dim: int = 384):
        self.np = np
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            low = text.lower()
            for idx, (_, keywords) in enumerate(self.CONCEPTS):
                score = sum(1.0 for kw in keywords if kw in low)
                vecs[i, idx] = score
            norm = np.linalg.norm(vecs[i])
            if norm > 0:
                vecs[i] /= norm
            else:
                vecs[i, self.dim - 1] = 1.0
        return vecs


def _setup_project(tmp_path: Path) -> tuple[sqlite3.Connection, Path]:
    project = tmp_path / "proj"
    project.mkdir()
    src = project / "app.py"
    src.write_text(
        '''def check_credentials(user, secret):
    """Validate user login and expiration."""
    return bool(user and secret)

def exponential_wait(attempt):
    """Sleep with backoff before trying again."""
    return 2 ** attempt

def open_db_pool(dsn):
    """Create a database connection pool."""
    return {"dsn": dsn}
''',
        encoding="utf-8",
    )
    digest = hashlib.sha256(src.read_bytes()).hexdigest()

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE graph_nodes(
            id TEXT PRIMARY KEY, name TEXT, qualified_name TEXT, kind TEXT,
            path TEXT, line INTEGER, end_line INTEGER, parent_id TEXT
        );
        CREATE TABLE graph_edges(
            id INTEGER PRIMARY KEY, source_id TEXT, target_id TEXT, kind TEXT, path TEXT, line INTEGER
        );
        CREATE TABLE structural_fragments(file TEXT PRIMARY KEY, source_hash TEXT);
        CREATE TABLE symbols(id INTEGER PRIMARY KEY, file TEXT, line INTEGER, name TEXT, kind TEXT);
        CREATE VIRTUAL TABLE symbols_fts USING fts5(name, file, kind, signature, tokenize='porter unicode61');
        CREATE TABLE events(
            id INTEGER PRIMARY KEY, task_id TEXT, source TEXT, type TEXT,
            timestamp TEXT, summary TEXT, details TEXT, payload TEXT, file TEXT, symbol TEXT
        );
        CREATE TABLE event_evidence(event_id INTEGER, git_path TEXT);
        CREATE TABLE entity_history(id INTEGER PRIMARY KEY, entity_id TEXT, event_id INTEGER);
        """
    )
    conn.execute("INSERT INTO structural_fragments VALUES ('app.py', ?)", (digest,))
    nodes = [
        ("n1", "check_credentials", "app.check_credentials", "function", "app.py", 1, 3, None),
        ("n2", "exponential_wait", "app.exponential_wait", "function", "app.py", 5, 7, None),
        ("n3", "open_db_pool", "app.open_db_pool", "function", "app.py", 9, 11, None),
    ]
    conn.executemany("INSERT INTO graph_nodes VALUES (?,?,?,?,?,?,?,?)", nodes)
    for idx, (nid, name, qname, kind, path, line, _, _) in enumerate(nodes, 1):
        conn.execute("INSERT INTO symbols VALUES (?,?,?,?,?)", (idx, path, line, name, kind))
        conn.execute("INSERT INTO symbols_fts(rowid,name,file,kind,signature) VALUES (?,?,?,?,?)", (idx, name, path, kind, qname))

    conn.commit()
    lookup.rebuild_terms(conn, project)

    # Populate semantic_vectors using _ConceptEmbedder
    embedder = _ConceptEmbedder(dim=semantic.MINILM.dimension)
    docs = list(lookup.code_documents(conn, project))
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
    return conn, project


def test_hybrid_search_ranks_meaning_aware_query(tmp_path, monkeypatch):
    conn, project = _setup_project(tmp_path)
    embedder = _ConceptEmbedder(dim=semantic.MINILM.dimension)
    monkeypatch.setattr(semantic, "_model", lambda kind: embedder)

    # Query uses synonyms ("authentication", "jwt", "session") not in function name
    out = lookup.lookup(conn, project, query="authentication jwt session", semantic=True)
    assert "Search mode: hybrid." in out
    assert "check_credentials" in out


def test_fts_only_misses_pure_synonym_query(tmp_path):
    conn, project = _setup_project(tmp_path)
    out = lookup.lookup(conn, project, query="authentication jwt session", semantic=False)
    assert '"status":"not_found"' in out


def test_exact_query_bypasses_semantic(tmp_path, monkeypatch):
    conn, project = _setup_project(tmp_path)
    embedder = _ConceptEmbedder(dim=semantic.MINILM.dimension)
    monkeypatch.setattr(semantic, "_model", lambda kind: embedder)

    out = lookup.lookup(conn, project, query="open_db_pool", semantic=True)
    assert "open_db_pool" in out
    assert "Search mode: hybrid." not in out


def test_semantic_fallback_when_index_missing(tmp_path):
    conn, project = _setup_project(tmp_path)
    conn.execute("DROP TABLE semantic_vectors")
    out = lookup.lookup(conn, project, query="database connection pool", semantic=True)
    assert "Search mode: lexical (semantic index unavailable)." in out
    assert "open_db_pool" in out


def test_rank_code_scored_and_equal_weights(tmp_path, monkeypatch):
    conn, project = _setup_project(tmp_path)
    embedder = _ConceptEmbedder(dim=semantic.MINILM.dimension)
    monkeypatch.setattr(semantic, "_model", lambda kind: embedder)

    lex = lookup.fuse(
        (lookup.body_nodes(conn, "authentication jwt session", "code"), 0.65),
        (lookup.lexical_nodes(conn, "authentication jwt session", 8, "code"), 0.35),
    )
    eq_rows, eq_mode = semantic.rank_code(conn, "authentication jwt session", lex, "code", weights=(1.0, 1.0), limit=20)
    assert eq_mode == "hybrid"
    assert eq_rows[0]["name"] == "check_credentials"

    scored_rows, scored_mode = semantic.rank_code_scored(conn, "authentication jwt session", lex, "code")
    assert scored_mode == "hybrid"
    assert scored_rows[0]["name"] == "check_credentials"
    assert len({r["id"] for r in scored_rows}) == len(scored_rows)


def test_rank_code_scored_equal_scores_and_missing_candidates(tmp_path, monkeypatch):
    conn, project = _setup_project(tmp_path)

    class _FlatEmbedder:
        np = np
        def encode(self, texts):
            v = np.zeros((len(texts), semantic.MINILM.dimension), dtype=np.float32)
            v[:, 0] = 1.0
            return v

    monkeypatch.setattr(semantic, "_model", lambda kind: _FlatEmbedder())
    # Equal semantic scores across all docs, empty lexical -> should not divide by zero
    rows, mode = semantic.rank_code_scored(conn, "any conceptual query", [], "code")
    assert mode == "hybrid"
    assert len(rows) >= 1
    assert len({r["id"] for r in rows}) == len(rows)


def test_query_embedding_cache_correctness():
    semantic.clear_query_cache()

    class _CountingEmbedder:
        cache_key = "model-v1"
        def __init__(self):
            self.calls = 0
        def encode(self, texts):
            self.calls += 1
            return np.ones((len(texts), 4), dtype=np.float32) * (1.0 if "alpha" in texts[0] else 2.0)

    m1 = _CountingEmbedder()
    v1 = semantic._cached_query_embedding("model-v1", "alpha query", m1)
    v2 = semantic._cached_query_embedding("model-v1", "alpha query", m1)
    assert m1.calls == 1
    assert np.array_equal(v1, v2)
    assert semantic.query_cache_info()["hits"] == 1

    # Different query does not share embedding
    v3 = semantic._cached_query_embedding("model-v1", "beta query", m1)
    assert m1.calls == 2
    assert not np.array_equal(v1, v3)

    # Different model identity does not share embedding
    m2 = _CountingEmbedder()
    m2.cache_key = "model-v2"
    _ = semantic._cached_query_embedding("model-v2", "alpha query", m2)
    assert m2.calls == 1

    # Cached array is immutable
    with pytest.raises(ValueError):
        v1[0] = 999.0

    # Cache clearing works
    semantic.clear_query_cache()
    assert semantic.query_cache_info() == {"hits": 0, "misses": 0, "size": 0}
    _ = semantic._cached_query_embedding("model-v1", "alpha query", m1)
    assert m1.calls == 3


def test_incremental_rebuild_no_duplicates_or_stale_entries(tmp_path):
    conn, project = _setup_project(tmp_path)
    before = conn.execute("SELECT COUNT(*) FROM code_lookup_documents").fetchone()[0]
    # Modify file and update stamp, then rebuild_terms
    src = project / "app.py"
    src.write_text(src.read_text(encoding="utf-8") + "\n# updated\n", encoding="utf-8")
    new_digest = hashlib.sha256(src.read_bytes()).hexdigest()
    conn.execute("UPDATE structural_fragments SET source_hash=? WHERE file='app.py'", (new_digest,))
    conn.commit()
    lookup.rebuild_terms(conn, project)
    after = conn.execute("SELECT COUNT(*) FROM code_lookup_documents").fetchone()[0]
    assert after == before
    stamps = {r[0] for r in conn.execute("SELECT DISTINCT stamp FROM code_lookup_documents")}
    assert stamps == {new_digest}


def test_stale_vectors_ignored_and_encoder_failure_fallback(tmp_path, monkeypatch):
    conn, project = _setup_project(tmp_path)
    # 1. Stale vector: update structural_fragments stamp without updating semantic_vectors
    conn.execute("UPDATE structural_fragments SET source_hash='stale-hash' WHERE file='app.py'")
    out = lookup.lookup(conn, project, query="authentication jwt session", semantic=True)
    assert "Search mode: lexical (semantic index has no current candidates)." in out

    # 2. Encoder failure: restore stamp, make model.encode raise
    digest = hashlib.sha256((project / "app.py").read_bytes()).hexdigest()
    conn.execute("UPDATE structural_fragments SET source_hash=? WHERE file='app.py'", (digest,))

    class _BrokenModel:
        def encode(self, texts):
            raise RuntimeError("ONNX failure")

    monkeypatch.setattr(semantic, "_model", lambda kind: _BrokenModel())
    semantic.clear_query_cache()
    out2 = lookup.lookup(conn, project, query="database connection pool", semantic=True)
    assert "Search mode: lexical (local model unavailable)." in out2
    assert "open_db_pool" in out2


def test_empty_semantic_index_and_event_retrieval(tmp_path, monkeypatch):
    conn, project = _setup_project(tmp_path)
    conn.execute("DELETE FROM semantic_vectors")
    out = lookup.lookup(conn, project, query="database connection pool", semantic=True)
    assert "Search mode: lexical (semantic index has no current candidates)." in out

    # Event retrieval fallback when no event vectors exist
    conn.execute(
        "INSERT INTO events(id, task_id, source, type, timestamp, summary, details, payload) "
        "VALUES (1, NULL, 'agent', 'decision', '2026-01-01T00:00:00Z', 'Use SQLite FTS5', 'details', '{}')"
    )
    ids, mode = semantic.rank_events(conn, "sqlite fts5", [1])
    assert ids == []
    assert "lexical" in mode


def test_nl_query_with_identifier_reaches_hybrid(tmp_path, monkeypatch):
    conn, project = _setup_project(tmp_path)
    embedder = _ConceptEmbedder(dim=semantic.MINILM.dimension)
    monkeypatch.setattr(semantic, "_model", lambda kind: embedder)

    # Multi-word NL question mentioning a camelCase identifier must reach hybrid, not exact-only bypass
    out = lookup.lookup(conn, project, query="how does useGetList handle jwt auth session", semantic=True)
    assert "Search mode: hybrid." in out
    assert "check_credentials" in out


def test_module_level_python_constants_extracted_and_lookup(tmp_path):
    import subprocess
    from memory import episodic, structural
    from trace_memory import project as proj_mod

    (tmp_path / "auth.py").write_text(
        "SESSION_IDLE_TIMEOUT = 900\n"
        "lowercase_var = 1\n"
        "def login():\n"
        "    LOCAL_CONST = 42\n"
        "    return SESSION_IDLE_TIMEOUT + LOCAL_CONST\n",
        encoding="utf-8",
    )
    (tmp_path / "payments.py").write_text(
        "GATEWAY_TIMEOUT_SECONDS = 30\n"
        "MAX_ATTEMPTS: int = 3\n",
        encoding="utf-8",
    )
    (tmp_path / "database.py").write_text(
        "CONNECTION_TIMEOUT_SECONDS = 10\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    proj_mod.init_project(tmp_path)

    with store.connect(tmp_path / ".agent-memory" / "memory.db") as conn:
        for const in ("SESSION_IDLE_TIMEOUT", "GATEWAY_TIMEOUT_SECONDS", "MAX_ATTEMPTS", "CONNECTION_TIMEOUT_SECONDS"):
            out = lookup.lookup(conn, tmp_path, query=const, semantic=False)
            assert const in out, f"Expected {const} in lookup output: {out}"
            row = conn.execute("SELECT kind FROM graph_nodes WHERE name=?", (const,)).fetchone()
            assert row is not None and row["kind"] == "constant"

        assert conn.execute("SELECT 1 FROM graph_nodes WHERE name='lowercase_var'").fetchone() is None
        assert conn.execute("SELECT 1 FROM graph_nodes WHERE name='LOCAL_CONST'").fetchone() is None
        assert "login" in lookup.lookup(conn, tmp_path, query="login", semantic=False)
