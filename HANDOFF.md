# TRACE Hybrid Search (FTS5 + Vector) Project Handoff

## 1. Project Overview
**TRACE** (`TraceHybVec`) is a persistent local memory and code-context retrieval system for coding agents. It combines:
- **AST extraction**: Parses Python source files into functions, class methods, nested functions, and `async def` functions with line ranges and qualified names.
- **SQLite FTS5 (Lexical Search)**: Full-text search over symbol names (`symbols_fts`) and code bodies (`code_lookup_fts`) using BM25 scoring.
- **MiniLM ONNX Embeddings (Semantic Search)**: Local 384-dimensional dense vectors (`Xenova/all-MiniLM-L6-v2` quantized ONNX) stored as `<f4` BLOBs in SQLite (`semantic_vectors`).
- **Reciprocal Rank Fusion (RRF)**: Combines lexical and semantic rankings via `score += weight / (k + rank)` (`lookup.fuse`).

**Retrieval Flow (`memory/lookup.py` -> `lookup()`)**:
1. **Exact-match fast path**: `exact_nodes(conn, query)` resolves exact symbol names or `path::symbol` selectors immediately, bypassing FTS5 and semantic search.
2. **Lexical FTS5**: `body_nodes(conn, query, scope)` (weight `0.65`) and `lexical_nodes(conn, query, 8, scope)` (weight `0.35`) are fused via `lookup.fuse()`.
3. **Semantic + Hybrid**: When `semantic=True`, `semantic.rank_code()` embeds the query (using a bounded cache), scores against `semantic_vectors` (`MIN_SIMILARITY["code"] = 0.23`), and fuses lexical + semantic lists via `lookup.fuse()`.
4. **Graceful fallback**: If `semantic_vectors` is missing or the ONNX model is unavailable, `lookup()` falls back to lexical results.

---

## 2. Implementation Completed
- **SQLite Schema & Index (`memory/store.py`)**:
  - Added `idx_graph_nodes_path_line_name ON graph_nodes(path, line, name)` (line 86) to eliminate full table scans (`SCAN n`) during `lexical_nodes()` joins.
- **FTS5 Lexical Retrieval & Stop-Word Filtering (`memory/lookup.py`)**:
  - Updated `lexical_nodes()` (lines 53–61) to filter `store._QUERY_STOP | _CODE_STOP` and short tokens (`len(t) > 2`), reducing long-query FTS5 latency from ~1607 ms to ~35 ms.
  - Added configurable `k=10` to `fuse(*channels, k=10)` (lines 164–171).
- **MiniLM ONNX Semantic Retrieval & Caching (`memory/semantic.py`)**:
  - Added `limit` and `return_scores` to `_rank()`, and configurable `weights=(0.4, 0.6)`, `limit=12`, `k=10` to `rank_code()`.
  - Implemented **Hybrid Exp-B** configuration (`weights=(1.0, 1.0)`, `limit=20`, `k=10` in benchmarks; `lookup.lookup()` still defaults to `rank_code` defaults).
  - Implemented **Exp-C** (`rank_code_scored()`): min-max normalized lexical rank + cosine similarity + overlap bonus (tested, not selected as baseline).
  - Implemented thread-safe bounded query embedding cache (`_QUERY_CACHE`: `OrderedDict`, `maxsize=256`, `threading.Lock`), keyed by `(f"{spec.version}:{model_key}", text)`, returning read-only NumPy arrays (`vec.setflags(write=False)`), with `clear_query_cache()` and `query_cache_info()`.
- **Benchmarks & Regression Tests**:
  - `scripts/compare_search.py`: AST-based 504-function corpus, 60 queries × 5 paired cold/warm trials, per-query diagnostics, Recall@3/5, MRR, Precision@3, Avg/Med/p95 latency.
  - `scripts/benchmark_scale.py`: Reproducible ~500, ~5k, ~20k function corpora from `memory/`, `benchmark/`, `tests/`, and `.venv/Lib/site-packages/`.
  - `tests/test_hybrid_search.py`: 8 passing tests covering hybrid ranking, FTS-only synonym miss, exact-query bypass, missing-index fallback, `rank_code_scored` + equal weights, equal-score normalization edge cases, query embedding cache correctness/immutability, and incremental `rebuild_terms` without duplicates/stale entries.

---

## 3. Benchmark Results (Existing Measurements, Not Production Guarantees)

### Controlled 504-Function Benchmark (60 Queries × 5 Paired Trials)
| Mode | Recall@3 | Recall@5 | MRR | Precision@3 |
| :--- | :---: | :---: | :---: | :---: |
| FTS-only | 0.70 | 0.78 | 0.62 | 0.29 |
| Vec-only | 0.50 | 0.57 | 0.43 | 0.22 |
| Hybrid Base | 0.77 | 0.82 | 0.71 | 0.33 |
| Exp-A | 0.78 | 0.83 | 0.70 | 0.34 |
| **Exp-B (depth 20)** | **0.80** | **0.83** | **0.71** | **0.36** |
| Exp-C | 0.77 | 0.83 | 0.70 | 0.34 |

### Scalability Benchmark (20 Sampled Queries per Corpus; includes `.venv` third-party code)
| Functions | Index time | DB size | Vector BLOBs | Peak Python memory |
| :--- | :---: | :---: | :---: | :---: |
| 507 | 5.38 s | <1 MB | 0.74 MB | 13.7 MB |
| 5,000 | 156.55 s | 15.62 MB | 7.32 MB | 25.1 MB |
| 20,117 | 628.40 s | 64.92 MB | 29.47 MB | 73.4 MB |

| Corpus | Mode | Recall@3 | MRR | Cold p50 (ms) | Cold p95 (ms) | Warm p50 (ms) | Warm p95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 507 | FTS | 1.00 | 0.97 | 0.44 | 1.13 | 0.28 | 1.11 |
| 507 | Vec | 0.10 | 0.07 | 0.00 | 5.59 | 0.00 | 5.64 |
| 507 | Hybrid | 1.00 | 0.97 | 0.29 | 6.93 | 0.27 | 5.05 |
| 5,000 | FTS | 0.85 | 0.85 | 2.30 | 12.89 | 1.63 | 11.19 |
| 5,000 | Vec | 0.30 | 0.28 | 0.02 | 51.66 | 0.01 | 234.78 |
| 5,000 | Hybrid | 0.85 | 0.85 | 10.73 | 316.76 | 9.50 | 333.97 |
| 20,117 | FTS | 0.90 | 0.90 | 11.36 | 30.22 | 14.21 | 30.36 |
| 20,117 | Vec | 0.30 | 0.24 | 0.34 | 213.76 | 0.01 | 214.59 |
| 20,117 | Hybrid | 0.95 | 0.92 | 11.60 | 240.89 | 12.24 | 236.78 |

---

## 4. Current Problems & Next Steps

### Immediate Next Task
Audit `scripts/benchmark_scale.py` and validate cold/warm timing, percentile calculations, cache behavior, and per-stage vector retrieval latency.

### Known Bottlenecks
- Brute-force vector scanning (`SELECT ... FROM semantic_vectors` + `np.frombuffer`) scales linearly with corpus size.
- At 20k functions, vector and hybrid p95 latency is high (`~214–241 ms`).
- Indexing 20k functions takes ~628 seconds.
- Warm hybrid measurements in `benchmark_scale.py` are unexpectedly worse than cold in some cases (e.g., 5,000 functions: Cold p95 `316.76 ms` vs Warm p95 `333.97 ms`) and need investigation.

### Do Not Prematurely
- Introduce an ANN index or add a vector database.
- Replace SQLite or MiniLM.
- Change Hybrid-ExpB candidate depth 20.
- Refactor unrelated code.
- Recommend optimizations only after profiling evidence.

---

## 5. Development Environment & Commands
- **OS / Repo**: Windows, `C:\Code Platform new\TRACEVEC\TraceHybVec`
- **Virtual Environment**: `TraceHybVec\.venv`
  - Activate (PowerShell): `Set-Location "C:\Code Platform new\TRACEVEC\TraceHybVec"; .\.venv\Scripts\Activate.ps1`
- **Run Hybrid Tests**: `.\.venv\Scripts\python.exe -m pytest tests\test_hybrid_search.py -v` (8 passed in 0.81s)
- **Run Normal Benchmark**: `.\.venv\Scripts\python.exe scripts\compare_search.py`
- **Run Scalability Benchmark**: `.\.venv\Scripts\python.exe scripts\benchmark_scale.py`
- **Key Dependencies**: `pytest`, `numpy`, `onnxruntime`, `tokenizers`, `pyyaml`, `mcp`, `tree-sitter`.
- **Local ONNX Model**: `TraceHybVec\.models\minilm\` (`onnx\model_quantized.onnx` + `tokenizer.json`).

---

## 6. Current Repository State
- **Branch**: `main`
- **Latest Commits**:
  - `d720eb1` Merge pull request #25 from PruvCode/feat/trace-preview-0.1.1
  - `fd8e935` Verify model assets before loading and isolate the benchmark worker
  - `a8ed037` Check benchmark provenance against the installed TRACE version
- **Modified (uncommitted)**:
  - `memory/lookup.py`
  - `memory/semantic.py`
  - `memory/store.py`
- **Untracked**:
  - `.models/`
  - `scripts/benchmark_scale.py`
  - `scripts/compare_search.py`
  - `tests/test_hybrid_search.py`
  - `HANDOFF.md`

---

## 7. Instructions for the Next AI Agent
1. Read `HANDOFF.md` before changing any code.
2. Inspect the actual implementation (`memory/lookup.py`, `memory/semantic.py`, `memory/store.py`, `scripts/benchmark_scale.py`) before assuming this document is fully up to date.
3. Preserve existing functionality and regression tests (`tests/test_hybrid_search.py`).
4. Avoid unnecessary full benchmarks and expensive model calls.
5. Make small, evidence-driven changes.
6. Report exact files changed, tests run, and benchmark results.
