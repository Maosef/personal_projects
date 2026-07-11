# vllm_bench

Benchmarking harness for a [vLLM](https://github.com/vllm-project/vllm) inference server.
Simulates realistic multi-org traffic, measures per-org latency percentiles, and runs
parameter sweeps on Bolt (Apple's GPU cluster platform).

## Overview

```
vllm_bench/
├── bench.py          # benchmark client — sends traffic, records latency
├── config.yaml       # traffic config (orgs, busyness phases)
├── requirements.txt  # aiohttp, pyyaml
└── bolt/
    ├── config.yaml   # Bolt task definition (GPU resources, vLLM parameters)
    ├── run.py        # Bolt entrypoint — starts vLLM server, runs bench.py
    ├── wait_server.py# polls /health until vLLM is ready
    └── sweep.py      # submits a grid of Bolt tasks for parameter comparison
```

## Concepts

### Traffic model

Each "org" is an independent tenant sending requests to the same vLLM server.
Requests arrive according to a **Poisson process** at `base_rps × busyness` requests/sec.

A **busyness schedule** defines phases that scale all orgs simultaneously:

```yaml
phases:
  - duration: 60   busyness: 0.25   # warmup
  - duration: 120  busyness: 1.0    # normal load
  - duration: 60   busyness: 2.5    # traffic spike
  - duration: 60   busyness: 0.5    # drain
```

This lets you observe how latency degrades under load and recovers afterward,
across every org at once.

### Metrics

| Metric | What it measures |
|---|---|
| **TTFT** | Time to First Token — latency from request sent to first streaming chunk received. Sensitive to queue depth and prefill cost. |
| **Total latency** | End-to-end time until the full response is received. Includes TTFT + decode time. |
| **p50 / p99 / p99.9** | Percentiles across all requests in the run. p99 is the primary SLA signal. |
| **Throughput (rps)** | Successful requests per second over the full benchmark duration. |

All metrics are reported **per org**, so you can see if one tenant's long prompts are
hurting another tenant's latency (head-of-line blocking).

### Key vLLM parameters

| Parameter | Effect on latency |
|---|---|
| `max_num_seqs` | Max sequences in a continuous batch. Higher → more throughput but higher p99 latency under load. The primary throughput/latency knob. |
| `gpu_memory_utilization` | Fraction of GPU VRAM reserved for KV cache. Higher → more concurrent context fits in memory → better throughput. Too high risks OOM. Safe range: 0.85–0.93 on H100 with a 7B model. |
| `enable_chunked_prefill` | Splits long prefill operations across scheduler steps, interleaving them with decode work. Reduces TTFT variance at a small throughput cost (~5–10%). Most useful when org traffic mixes short and long prompts. |
| `scheduling_policy` | `fcfs` (default) serves requests in arrival order. `priority` allows per-request priority weights. |

---

## Running locally (against an existing vLLM server)

```bash
pip install -r requirements.txt

# Edit config.yaml to point at your server and define orgs/phases
python bench.py --config config.yaml

# Override server/model on the fly
python bench.py --config config.yaml --server http://localhost:8000 --model my-model

# Save raw per-request results for offline analysis
python bench.py --config config.yaml --out results.csv
```

### Output

```
════════════════════════════════════════════════════════════════════════════════
  Org                Reqs   Err    RPS   TTFT p50   TTFT p99    Lat p50    Lat p99   Lat p99.9
  ────────────────────────────────────────────────────────────────────────────
  org-realtime        480     0   1.60     42ms      180ms      210ms      850ms      1200ms
  org-standard        240     0   0.80     95ms      420ms      890ms     3100ms      4500ms
  org-batch            60     0   0.20    310ms     1800ms     4200ms    12000ms     15000ms
  org-sla             360     0   1.20     38ms      160ms      190ms      720ms      1050ms
════════════════════════════════════════════════════════════════════════════════
  OVERALL  1140 ok / 0 err  ·  TTFT p99 = 820ms  ·  Lat p50 = 410ms  ·  Lat p99 = 4800ms  ·  Throughput = 3.80 rps
```

---

## Running on Bolt (GPU cluster)

Submit a single run with the default parameters from `bolt/config.yaml`:

```bash
cd ~/git/personal_projects/vllm_bench
bolt task submit --tar . --config bolt/config.yaml --watch
```

### Configuring the run

All vLLM knobs are exposed as `parameters` in `bolt/config.yaml` and can be
overridden at submit time:

```bash
bolt task submit --tar . --config bolt/config.yaml \
  --update-config '{"parameters": {"max_num_seqs": 128, "enable_chunked_prefill": true}}'
```

Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `model` | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace model ID |
| `max_num_seqs` | `64` | Max concurrent sequences |
| `gpu_memory_utilization` | `0.90` | KV cache VRAM fraction |
| `max_model_len` | `4096` | Max context length |
| `enable_chunked_prefill` | `false` | Enable chunked prefill |
| `bench_concurrency` | `32` | Max in-flight HTTP requests from client |

### Artifacts

After the task completes, download results with:

```bash
bolt task copy_artifacts <task_id> --dest ./results
```

| Artifact | Contents |
|---|---|
| `results.csv` | One row per request: org, latencies, token counts, busyness at time of request |
| `vllm_server.log` | Full vLLM server stdout/stderr |
| `server_params.json` | The exact vLLM parameters used in this run |

---

## Parameter sweep

`bolt/sweep.py` submits a grid of Bolt tasks to study how vLLM parameters affect latency:

| Sweep axis | Values |
|---|---|
| `max_num_seqs` | 8, 16, 32, 64, 128, 256 |
| `enable_chunked_prefill` | False, True (at seq=64) |
| `gpu_memory_utilization` | 0.70, 0.80, 0.90, 0.95 (at seq=64) |

```bash
# Preview — print configs without submitting
python bolt/sweep.py --dry-run

# Submit all ~10 tasks
python bolt/sweep.py

# Submit and block until all finish, then print a summary table
python bolt/sweep.py --wait

# Tag this sweep for easy filtering in the Bolt UI
python bolt/sweep.py --tag my-sweep-v1 --wait
```

Results are tagged in Bolt and can be listed with:

```bash
bolt task ls --with-tags my-sweep-v1
```

After `--wait`, a `sweep_<id>.json` manifest is saved locally with per-task metrics
for plotting.

---

## Notes

- **`--enforce-eager`** is set by default in `bolt/run.py` to avoid a dependency on
  `nvcc` (CUDA compiler) in the Bolt base container, which only ships the CUDA runtime.
  This disables `torch.compile` and CUDA graph capture. For a production latency
  comparison, use a Docker image with the full CUDA toolkit and remove this flag.

- The benchmark client and vLLM server run **on the same machine** in the Bolt task.
  The client is async/CPU-bound so GPU utilization is not affected, but for the most
  accurate network latency measurements run client and server on separate nodes.

- **HuggingFace auth**: `Qwen/Qwen2.5-7B-Instruct` is ungated. For gated models
  (Llama etc.), add your token as a Bolt secret and uncomment the `HF_TOKEN` lines
  in `bolt/config.yaml`.
