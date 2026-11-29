# GraphRAG

> [!WARNING]
> GraphRAG is a research project that explores the functional use of graphs to form a targeted context for question answering. Since our first release in July 2024 the capabilities of frontier models have changed dramatically, and our portfolio of research projects has diversified to match. This project is largely in maintenance mode, and won't be accepting new PRs or implementing new features. We'll perform bug fixes and dependency updates as appropriate, particularly to address CVEs as they arise.

👉 [Microsoft Research Blog Post](https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/)<br/>
👉 [Read the docs](https://microsoft.github.io/graphrag)<br/>
👉 [GraphRAG Arxiv](https://arxiv.org/pdf/2404.16130)

<div align="left">
  <a href="https://pypi.org/project/graphrag/">
    <img alt="PyPI - Version" src="https://img.shields.io/pypi/v/graphrag">
  </a>
  <a href="https://pypi.org/project/graphrag/">
    <img alt="PyPI - Downloads" src="https://img.shields.io/pypi/dm/graphrag">
  </a>
  <a href="https://github.com/microsoft/graphrag/issues">
    <img alt="GitHub Issues" src="https://img.shields.io/github/issues/microsoft/graphrag">
  </a>
  <a href="https://github.com/microsoft/graphrag/discussions">
    <img alt="GitHub Discussions" src="https://img.shields.io/github/discussions/microsoft/graphrag">
  </a>
</div>

## Overview

The GraphRAG project is a data pipeline and transformation suite that is designed to extract meaningful, structured data from unstructured text using the power of LLMs.

To learn more about GraphRAG and how it can be used to enhance your LLM's ability to reason about your private data, please visit the <a href="https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/" target="_blank">Microsoft Research Blog Post.</a>

## Quickstart

To get started with the GraphRAG system we recommend trying the [command line quickstart](https://microsoft.github.io/graphrag/get_started/).

---

## HPC Parallelization & Instrumentation (`hpc_parallel`)

This repository includes a separate `hpc_parallel` package ([packages/hpc-parallel/README.md](./packages/hpc-parallel/README.md)) that adds configurable parallel execution modes and function-level profiling without changing default GraphRAG behavior.

### 1. Installation & Setup

There is no Dataset added have to add explicitly by your self

From the repository root:

**Windows (PowerShell):**
```powershell
uv sync --all-packages
uv pip install --python .\.venv\Scripts\python.exe -e packages/hpc-parallel
# Optional (Ray, Dask, PyTorch, Numba CUDA):
uv pip install --python .\.venv\Scripts\python.exe -e "packages/hpc-parallel[all]"
```

**Linux / HPC Clusters (bash/zsh):**
```bash
uv sync --all-packages
uv pip install --python .venv/bin/python -e packages/hpc-parallel
# Optional (Ray, Dask, PyTorch, Numba CUDA):
uv pip install --python .venv/bin/python -e "packages/hpc-parallel[all]"
```

> Make sure `.env` contains `GRAPHRAG_API_KEY` and `settings.yaml` is configured for your workspace (on Linux, use `output/lancedb` instead of `output\lancedb` in `settings.yaml`).

### 2. Commands to Run

**Windows (PowerShell):**
```powershell
# Original GraphRAG baseline (unchanged)
.\.venv\Scripts\python.exe -m graphrag index --root .

# Instrumented baseline
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode baseline --no-cache --profile --profile-dir benchmark/baseline

# Strict serial (1 concurrent request)
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode serial --no-cache --profile --profile-dir benchmark/serial

# Asyncio optimized
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode asyncio_optimized --concurrency 25 --no-cache --profile --profile-dir benchmark/asyncio_optimized

# CPU hybrid (asyncio for LLM I/O + ProcessPoolExecutor for CPU stages)
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode cpu_hybrid --concurrency 25 --cpu-workers 4 --no-cache --profile --profile-dir benchmark/cpu_hybrid

# Multi-platform hybrid (asyncio + Ray + Dask + CUDA with threshold gating & safe fallbacks)
.\.venv\Scripts\python.exe -m hpc_parallel index --root . --mode multi_platform_hybrid --concurrency 25 --cpu-workers 4 --no-cache --profile --profile-dir benchmark/multi_platform_hybrid
```

**Linux (bash/zsh):** replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`:
```bash
.venv/bin/python -m hpc_parallel index --root . --mode multi_platform_hybrid --concurrency 25 --cpu-workers 4 --no-cache --profile --profile-dir benchmark/multi_platform_hybrid
```

**Enable profiling on standard `graphrag` CLI via environment variables:**
```powershell
$env:GRAPHRAG_HPC_PROFILE = "1"
$env:GRAPHRAG_HPC_PROFILE_DIR = "benchmark/graphrag_env"
.\.venv\Scripts\python.exe -m graphrag index --root .
```

### 3. CLI Flags Explained

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--root`, `-r` | `.` | Workspace root directory containing `settings.yaml`, `.env`, and `input/`. |
| `--method`, `-m` | `standard` | Indexing workflow method: `standard` (LLM graph), `fast` (NLP graph), `standard-update`, or `fast-update`. |
| `--mode` | `baseline` | Execution mode: `baseline`, `serial`, `asyncio_optimized`, `cpu_hybrid`, `multi_platform_hybrid`, `ray`, `dask`, `cuda`. |
| `--profile` / `--no-profile` | `--profile` | Enable or disable per-function timing, concurrency, CPU/RAM, and error instrumentation. |
| `--profile-dir` | `benchmark/hpc_profile` | Output folder for `function_timings.csv`, `function_summary.csv`, and `function_timings.json`. |
| `--profile-format` | `both` | Export format: `csv`, `json`, or `both`. |
| `--run-id` | `None` | Optional identifier recorded in profiling outputs. |
| `--concurrency` | `None` | Override `concurrent_requests` for non-baseline modes (e.g., `25`). |
| `--cpu-workers` | `None` | Shared CPU worker limit across `ProcessPoolExecutor`, Ray, and Dask (prevents CPU oversubscription). |
| `--distributed-min-items` | `500` | Minimum document/text-unit count before Ray dispatch is triggered. |
| `--dataframe-min-rows` | `5000` | Minimum entity/relationship row count before Dask DataFrame merge is triggered. |
| `--force-distributed` | `False` | Bypass small-workload thresholds and force Ray/Dask dispatch. |
| `--cuda-threads-per-block` | `256` | CUDA threads per block (`1–1024`) for local vector post-processing. |
| `--cuda-blocks` | `None` | Explicit CUDA grid blocks (auto-computed as `ceil(dim / threads_per_block)` if omitted). |
| `--no-fallback` | `False` | Raise an error instead of falling back when Ray, Dask, or CUDA is unavailable. |
| `--no-cache` | `False` | Disable LLM response cache (recommended for benchmarking). |
| `--skip-validation` | `False` | Skip preflight LLM endpoint validation. |
| `--verbose`, `-v` | `False` | Enable verbose console logging. |

### 4. Tests & Verification

```powershell
# Run HPC parallelization & instrumentation tests
.\.venv\Scripts\python.exe -m pytest tests/unit/hpc_parallel -v

# Run standard GraphRAG unit & verb tests
.\.venv\Scripts\python.exe -m pytest tests/unit -q
.\.venv\Scripts\python.exe -m pytest tests/verbs -q
```

See [packages/hpc-parallel/README.md](./packages/hpc-parallel/README.md) for environment variables, Python API usage (`run_index`, `compare_modes`), and detailed profiling output schemas.

## Repository Guidance

This repository presents a methodology for using knowledge graph memory structures to enhance LLM outputs. Please note that the provided code serves as a demonstration and is not an officially supported Microsoft offering.

⚠️ _Warning: GraphRAG indexing can be an expensive operation, please read all of the documentation to understand the process and costs involved, and start small._

## Diving Deeper

- To learn about our contribution guidelines, see [CONTRIBUTING.md](./CONTRIBUTING.md)
- To start developing _GraphRAG_, see [DEVELOPING.md](./DEVELOPING.md)
- Join the conversation and provide feedback in the [GitHub Discussions tab!](https://github.com/microsoft/graphrag/discussions)

## Prompt Tuning

Using _GraphRAG_ with your data out of the box may not yield the best possible results.
We strongly recommend to fine-tune your prompts following the [Prompt Tuning Guide](https://microsoft.github.io/graphrag/prompt_tuning/overview/) in our documentation.

## Versioning

Please see the [breaking changes](./breaking-changes.md) document for notes on our approach to versioning the project.

_Always run `graphrag init --root [path] --force` between minor version bumps to ensure you have the latest config format. Run the provided migration notebook between major version bumps if you want to avoid re-indexing prior datasets. Note that this will overwrite your configuration and prompts, so back them up if necessary._

## Responsible AI FAQ

See [RAI_TRANSPARENCY.md](./RAI_TRANSPARENCY.md)

- [What is GraphRAG?](./RAI_TRANSPARENCY.md#what-is-graphrag)
- [What can GraphRAG do?](./RAI_TRANSPARENCY.md#what-can-graphrag-do)
- [What are GraphRAG’s intended use(s)?](./RAI_TRANSPARENCY.md#what-are-graphrags-intended-uses)
- [How was GraphRAG evaluated? What metrics are used to measure performance?](./RAI_TRANSPARENCY.md#how-was-graphrag-evaluated-what-metrics-are-used-to-measure-performance)
- [What are the limitations of GraphRAG? How can users minimize the impact of GraphRAG’s limitations when using the system?](./RAI_TRANSPARENCY.md#what-are-the-limitations-of-graphrag-how-can-users-minimize-the-impact-of-graphrags-limitations-when-using-the-system)
- [What operational factors and settings allow for effective and responsible use of GraphRAG?](./RAI_TRANSPARENCY.md#what-operational-factors-and-settings-allow-for-effective-and-responsible-use-of-graphrag)

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.

## Privacy

[Microsoft Privacy Statement](https://privacy.microsoft.com/en-us/privacystatement)
