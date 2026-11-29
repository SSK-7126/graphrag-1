# hpc-parallel

Integrated multi-platform HPC parallelization, profiling, and benchmarking extension for **Microsoft GraphRAG 3.3.0** (`packages/hpc-parallel`).

Default GraphRAG behavior is preserved untouched. `hpc_parallel` provides configurable execution modes (`baseline`, `serial`, `asyncio_optimized`, `cpu_hybrid`, `multi_platform_hybrid`), function-level timing/concurrency instrumentation, and multi-mode benchmarking.

---

## 1. Installation & Setup

Run all commands from the repository root (`graphrag/`).

### Windows (PowerShell)
```powershell
# 1. Sync base GraphRAG workspace dependencies (if not already set up)
uv sync --all-packages

# 2. Install hpc-parallel in editable mode (zero extra dependencies)
uv pip install --python .\.venv\Scripts\python.exe -e packages/hpc-parallel

# 3. Optional: install Ray, Dask, PyTorch, and Numba for distributed/CUDA execution
uv pip install --python .\.venv\Scripts\python.exe -e "packages/hpc-parallel[all]"
```

### Linux / HPC Clusters (bash/zsh)
```bash
# 1. Sync base GraphRAG workspace dependencies (if not already set up)
uv sync --all-packages

# 2. Install hpc-parallel in editable mode (zero extra dependencies)
uv pip install --python .venv/bin/python -e packages/hpc-parallel

# 3. Optional: install Ray, Dask, PyTorch, and Numba for distributed/CUDA execution
uv pip install --python .venv/bin/python -e "packages/hpc-parallel[all]"
```

> **Note for Linux:** In `settings.yaml`, ensure `vector_store.db_uri` uses forward slashes (`output/lancedb` instead of `output\lancedb`).

### Workspace Configuration (`settings.yaml` & `.env`)
Before indexing, ensure your workspace root contains:
- `.env` with `GRAPHRAG_API_KEY=<your-api-key>`
- `settings.yaml` (generated via `graphrag init --root .` if not present)
- `input/` directory containing source `.txt`/`.csv`/`.json` documents

---

## 2. Execution Modes

| Mode (`--mode`) | Description |
| :--- | :--- |
| `baseline` | Original GraphRAG execution path (reference baseline). |
| `serial` | Strict single-worker sequential execution (`concurrent_requests=1`, `AsyncType.AsyncIO`). |
| `asyncio_optimized` | Bounded `asyncio.Queue` worker pool, barrier-free entity/relationship summarization, parallel community context sorting, and pipelined embedding persistence. |
| `cpu_hybrid` | `asyncio_optimized` for network-bound LLM calls + `ProcessPoolExecutor` for CPU-bound chunking and NLP extraction. |
| `multi_platform_hybrid` | Integrated hybrid orchestrator combining `asyncio` (LLM I/O), Ray (large doc/NLP partitions), Dask (large DataFrame merges), and CUDA (large local embedding post-processing) with automatic threshold gating and safe CPU fallback. |
| `ray` / `dask` / `cuda` | Focused single-backend overrides (require corresponding optional dependencies unless fallback is enabled). |

---

## 3. Running the Project

### Windows (PowerShell)
```powershell
# Original baseline with profiling
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode baseline --no-cache --profile --profile-dir benchmark/baseline

# Strict serial
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode serial --no-cache --profile --profile-dir benchmark/serial

# Asyncio optimized
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode asyncio_optimized --concurrency 25 --no-cache --profile --profile-dir benchmark/asyncio_optimized

# CPU hybrid
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode cpu_hybrid --concurrency 25 --cpu-workers 4 --no-cache --profile --profile-dir benchmark/cpu_hybrid

# Multi-platform hybrid (asyncio + Ray + Dask + CUDA)
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode multi_platform_hybrid --concurrency 25 --cpu-workers 4 --no-cache --profile --profile-dir benchmark/multi_platform_hybrid
```

### Linux (bash/zsh)
```bash
# Original baseline with profiling
.venv/bin/python -m hpc_parallel index --root . --mode baseline --no-cache --profile --profile-dir benchmark/baseline

# Strict serial
.venv/bin/python -m hpc_parallel index --root . --mode serial --no-cache --profile --profile-dir benchmark/serial

# Asyncio optimized
.venv/bin/python -m hpc_parallel index --root . --mode asyncio_optimized --concurrency 25 --no-cache --profile --profile-dir benchmark/asyncio_optimized

# CPU hybrid
.venv/bin/python -m hpc_parallel index --root . --mode cpu_hybrid --concurrency 25 --cpu-workers 4 --no-cache --profile --profile-dir benchmark/cpu_hybrid

# Multi-platform hybrid (asyncio + Ray + Dask + CUDA)
.venv/bin/python -m hpc_parallel index --root . --mode multi_platform_hybrid --concurrency 25 --cpu-workers 4 --no-cache --profile --profile-dir benchmark/multi_platform_hybrid
```

### Running Original GraphRAG CLI (Unchanged)
```powershell
# Standard GraphRAG (profiling disabled)
.\.venv\Scripts\python.exe -m graphrag index --root .

# Standard GraphRAG with environment-variable profiling enabled
$env:GRAPHRAG_HPC_PROFILE = "1"
$env:GRAPHRAG_HPC_PROFILE_DIR = "benchmark/graphrag_env"
.\.venv\Scripts\python.exe -m graphrag index --root .
```
On Linux:
```bash
export GRAPHRAG_HPC_PROFILE=1
export GRAPHRAG_HPC_PROFILE_DIR=benchmark/graphrag_env
.venv/bin/python -m graphrag index --root .
```

---

## 4. CLI Flags Reference (`python -m hpc_parallel index`)

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--root`, `-r` | `.` (cwd) | GraphRAG workspace root containing `settings.yaml`, `.env`, and `input/`. |
| `--method`, `-m` | `standard` | GraphRAG indexing pipeline: `standard` (LLM graph), `fast` (NLP graph), `standard-update`, or `fast-update`. |
| `--mode` | `baseline` | Execution mode: `baseline`, `serial`, `asyncio_optimized`, `cpu_hybrid`, `multi_platform_hybrid`, `ray`, `dask`, `cuda`. |
| `--profile` / `--no-profile` | `--profile` | Enable or disable function-level timing, concurrency, and resource instrumentation. |
| `--profile-dir` | `benchmark/hpc_profile` | Output directory where `function_timings.csv`, `function_summary.csv`, and `function_timings.json` are written. |
| `--profile-format` | `both` | Export format for profiling reports: `csv`, `json`, or `both`. |
| `--run-id` | `None` | Custom identifier attached to every profiling record for this run. |
| `--concurrency` | `None` | Overrides `concurrent_requests` for non-baseline modes (e.g., `25`). |
| `--cpu-workers` | `None` | Shared CPU worker budget across `ProcessPoolExecutor`, Ray, and Dask (prevents CPU oversubscription; defaults to `os.cpu_count()`). |
| `--distributed-min-items` | `500` | Minimum document/text-unit count before Ray distributed dispatch is triggered. |
| `--dataframe-min-rows` | `5000` | Minimum extracted entity/relationship row count before Dask DataFrame merging is triggered. |
| `--force-distributed` | `False` | Bypass small-workload thresholds and force Ray/Dask dispatch (useful for benchmarking). |
| `--cuda-threads-per-block` | `256` | CUDA kernel threads per block (`1–1024`) for local embedding vector post-processing. |
| `--cuda-blocks` | `None` | Explicit CUDA grid block count (auto-computed as `ceil(dim / threads_per_block)` when omitted). |
| `--no-fallback` | `False` | Fail immediately instead of falling back to CPU/asyncio when Ray, Dask, or CUDA is unavailable. |
| `--no-cache` | `False` | Disable LLM response caching (recommended for clean benchmarking). |
| `--skip-validation` | `False` | Skip preflight LLM endpoint validation (useful for offline or NLP-only runs). |
| `--verbose`, `-v` | `False` | Enable verbose console logging. |

### Environment Variables (for `graphrag index` or programmatic runs)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GRAPHRAG_HPC_PROFILE` | `0` | Set to `1` / `true` / `yes` / `on` to enable profiling in standard `graphrag`. |
| `GRAPHRAG_HPC_MODE` | `baseline` | Execution mode name. |
| `GRAPHRAG_HPC_PROFILE_DIR` | `benchmark/hpc_profile` | Output directory for CSV/JSON reports. |
| `GRAPHRAG_HPC_PROFILE_FORMAT` | `both` | `csv`, `json`, or `both`. |
| `GRAPHRAG_HPC_RUN_ID` | `None` | Optional run ID. |
| `GRAPHRAG_HPC_CONCURRENCY` | `None` | Optional concurrency limit. |
| `GRAPHRAG_HPC_DISTRIBUTED_MIN_ITEMS` | `500` | Ray threshold override. |
| `GRAPHRAG_HPC_DATAFRAME_MIN_ROWS` | `5000` | Dask DataFrame threshold override. |
| `GRAPHRAG_HPC_FORCE_DISTRIBUTED` | `0` | Set to `1` to bypass distributed thresholds. |

---

## 5. Profiling Output Files

When `--profile` is enabled, `<profile-dir>/` contains:
- `function_timings.csv`: Per-invocation records (`execution_mode`, `platform`, `function_name`, `workflow_name`, `wall_clock_seconds`, `scheduling_overhead_seconds`, `input_count`, `output_count`, `request_count`, `batch_count`, `errors`, `retries`, `worker_count`, `configured_concurrency`, `concurrency_at_start`, `peak_concurrency`, `cpu_percent`, `memory_rss_mb`, `gpu_utilization_percent`, `gpu_memory_used_mb`, `status`, `error_type`). Prompt contents and API credentials are never logged.
- `function_summary.csv`: Aggregated per-function counts, mean/min/max durations, total errors, platforms used, and peak memory.
- `function_timings.json`: Full structured report with run metadata, summaries, and records.

---

## 6. Running Tests & Linters

### Windows (PowerShell)
```powershell
# HPC parallel & instrumentation tests
.\.venv\Scripts\python.exe -m pytest tests/unit/hpc_parallel -v

# Lint & type-check
.\.venv\Scripts\ruff.exe check packages/hpc-parallel packages/graphrag/graphrag/index/run/hpc_hooks.py tests/unit/hpc_parallel
.\.venv\Scripts\pyright.exe --pythonpath .\.venv\Scripts\python.exe packages/hpc-parallel/hpc_parallel packages/graphrag/graphrag/index/run/hpc_hooks.py tests/unit/hpc_parallel
```

### Linux (bash/zsh)
```bash
.venv/bin/python -m pytest tests/unit/hpc_parallel -v
.venv/bin/ruff check packages/hpc-parallel packages/graphrag/graphrag/index/run/hpc_hooks.py tests/unit/hpc_parallel
```
