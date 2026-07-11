#!/usr/bin/env python3
"""
Bolt task entrypoint for vLLM benchmarking.

Flow:
  1. Read vLLM + bench parameters from Bolt task config.
  2. Install lightweight Python deps (aiohttp, pyyaml).
  3. Launch vLLM OpenAI-compatible server as a subprocess.
  4. Wait for the /health endpoint to respond.
  5. Write a bench config YAML from the active parameters.
  6. Run bench.py and collect per-org latency percentiles.
  7. Parse results.csv and send summary metrics to Bolt.
  8. Gracefully shut down the server.
"""

import atexit
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml  # installed by setup_command

CODE = Path("/mnt/task_runtime")
# Bolt exposes the real artifact dir via BOLT_ARTIFACT_DIR; fall back for local testing
ARTIFACTS = Path(os.environ.get("BOLT_ARTIFACT_DIR", "/tmp/bolt/artifacts"))
ARTIFACTS.mkdir(parents=True, exist_ok=True)

SERVER_URL = "http://localhost:8000"
SERVER_PORT = 8000

# ── Parameters ────────────────────────────────────────────────────────────────
# Read from apple_bolt SDK if available; otherwise fall back to the raw
# TW_PARAMETERS_FILE that Bolt injects into every task.

HAS_BOLT = False
try:
    import apple_bolt as bolt
    cfg = bolt.get_current_config()
    P = cfg.get("parameters", {})
    HAS_BOLT = True
except ImportError:
    params_file = os.environ.get("TW_PARAMETERS_FILE", "")
    if params_file and Path(params_file).exists():
        with open(params_file) as _f:
            P = json.load(_f).get("parameters", {})
    else:
        P = {}

MODEL               = P.get("model",                  "Qwen/Qwen2.5-7B-Instruct")
SERVED_MODEL_NAME   = P.get("served_model_name",      "vllm-bench")
MAX_NUM_SEQS        = int(P.get("max_num_seqs",        64))
GPU_MEM_UTIL        = float(P.get("gpu_memory_utilization", 0.90))
MAX_MODEL_LEN       = int(P.get("max_model_len",       4096))
CHUNKED_PREFILL     = str(P.get("enable_chunked_prefill", False)).lower() == "true"
SCHEDULING_POLICY   = P.get("scheduling_policy",       "fcfs")
BENCH_CONCURRENCY   = int(P.get("bench_concurrency",   32))
BENCH_SEED          = int(P.get("bench_seed",          42))

print(f"""
=== vLLM Benchmark Task ===
  model               : {MODEL}
  served_model_name   : {SERVED_MODEL_NAME}
  max_num_seqs        : {MAX_NUM_SEQS}
  gpu_memory_util     : {GPU_MEM_UTIL}
  max_model_len       : {MAX_MODEL_LEN}
  chunked_prefill     : {CHUNKED_PREFILL}
  scheduling_policy   : {SCHEDULING_POLICY}
  bench_concurrency   : {BENCH_CONCURRENCY}
""", flush=True)

# ── vLLM server ───────────────────────────────────────────────────────────────

server_log_path = ARTIFACTS / "vllm_server.log"
server_log = open(server_log_path, "w")

server_cmd = [
    sys.executable, "-m", "vllm.entrypoints.openai.api_server",
    "--model",                  MODEL,
    "--served-model-name",      SERVED_MODEL_NAME,
    "--max-num-seqs",           str(MAX_NUM_SEQS),
    "--gpu-memory-utilization", str(GPU_MEM_UTIL),
    "--max-model-len",          str(MAX_MODEL_LEN),
    "--scheduling-policy",      SCHEDULING_POLICY,
    "--port",                   str(SERVER_PORT),
    "--enforce-eager",          # skip torch.compile — avoids nvcc dependency in containers
]
if CHUNKED_PREFILL:
    server_cmd.append("--enable-chunked-prefill")

print(f"==> Starting vLLM server ...", flush=True)

# flashinfer's sampler JIT-compiles CUDA kernels and needs nvcc.
# In the Bolt base image the CUDA toolkit compiler isn't on PATH, but the
# conda env that ships with the image has the nvcc binary.  Point CUDA_HOME
# there so the JIT step succeeds.  If nvcc is genuinely absent we also
# disable the flashinfer sampler so vLLM falls back to its PyTorch sampler.
server_env = os.environ.copy()
_conda_env = Path(sys.executable).parent.parent   # e.g. /miniforge/envs/3.10.11
_nvcc = _conda_env / "bin" / "nvcc"
if _nvcc.exists():
    server_env["CUDA_HOME"] = str(_conda_env)
    server_env["PATH"] = str(_conda_env / "bin") + ":" + server_env.get("PATH", "")
    print(f"     nvcc found at {_nvcc}, CUDA_HOME={_conda_env}", flush=True)
else:
    print(f"     nvcc not found in conda env — disabling flashinfer sampler", flush=True)
    server_env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

server_proc = subprocess.Popen(
    server_cmd,
    stdout=server_log,
    stderr=subprocess.STDOUT,
    preexec_fn=os.setsid,   # process group for clean shutdown
    env=server_env,
)

def _cleanup():
    try:
        os.killpg(os.getpgid(server_proc.pid), signal.SIGTERM)
    except Exception:
        pass
    server_log.close()

atexit.register(_cleanup)

# ── Wait for server ───────────────────────────────────────────────────────────

wait_rc = subprocess.call(
    [sys.executable, str(CODE / "bolt" / "wait_server.py"),
     "--url", SERVER_URL, "--timeout", "360"],
)
if wait_rc != 0:
    print("ERROR: vLLM server failed to start. Check vllm_server.log.", flush=True)
    sys.exit(1)

print("==> Server ready.\n", flush=True)

# ── Generate bench config ─────────────────────────────────────────────────────
# Traffic profile: warmup → steady → spike → drain
# Phases are intentionally short enough that the whole bench run ≤ ~30 min.

bench_cfg = {
    "server_url":   SERVER_URL,
    "model":        SERVED_MODEL_NAME,
    "concurrency":  BENCH_CONCURRENCY,
    "timeout":      60.0,
    "seed":         BENCH_SEED,
    "phases": [
        {"duration": 60,  "busyness": 0.25},   # warmup
        {"duration": 120, "busyness": 1.0},    # steady state
        {"duration": 60,  "busyness": 2.5},    # traffic spike
        {"duration": 60,  "busyness": 0.5},    # drain
    ],
    "orgs": [
        # high-volume, short prompts  (latency-sensitive)
        {"org_id": "org-realtime",  "base_rps": 4.0, "prompt_len_mean": 128,  "prompt_len_std": 32,  "max_new_tokens": 64},
        # medium-volume, medium prompts
        {"org_id": "org-standard",  "base_rps": 2.0, "prompt_len_mean": 512,  "prompt_len_std": 128, "max_new_tokens": 256},
        # low-volume, long prompts (batch analytics)
        {"org_id": "org-batch",     "base_rps": 0.5, "prompt_len_mean": 1024, "prompt_len_std": 256, "max_new_tokens": 512},
        # low-latency SLA org, very short requests
        {"org_id": "org-sla",       "base_rps": 3.0, "prompt_len_mean": 80,   "prompt_len_std": 20,  "max_new_tokens": 32},
    ],
}

bench_cfg_path = "/tmp/bench_run_config.yaml"
with open(bench_cfg_path, "w") as f:
    yaml.dump(bench_cfg, f, default_flow_style=False)

# ── Run benchmark ─────────────────────────────────────────────────────────────

results_csv = str(ARTIFACTS / "results.csv")
bench_rc = subprocess.call([
    sys.executable, str(CODE / "bench.py"),
    "--config", bench_cfg_path,
    "--out",    results_csv,
])

if bench_rc != 0:
    print(f"WARNING: bench.py exited with code {bench_rc}", flush=True)

# ── Parse results and send Bolt metrics ──────────────────────────────────────

def _percentile(data, p):
    if not data:
        return float("nan")
    s = sorted(data)
    idx = (len(s) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)

if Path(results_csv).exists():
    rows = []
    with open(results_csv) as f:
        for row in csv.DictReader(f):
            if not row["error"]:
                rows.append(row)

    all_lats  = [float(r["total_latency_s"]) * 1000 for r in rows]
    all_ttfts = [float(r["ttft_s"]) * 1000 for r in rows if r["ttft_s"]]
    n_ok      = len(rows)
    n_err     = sum(1 for r in csv.DictReader(open(results_csv)) if r["error"])

    # Per-org p99 latency — one metric per org for easy comparison in Bolt UI
    from collections import defaultdict
    by_org = defaultdict(list)
    by_org_ttft = defaultdict(list)
    for r in rows:
        by_org[r["org_id"]].append(float(r["total_latency_s"]) * 1000)
        if r["ttft_s"]:
            by_org_ttft[r["org_id"]].append(float(r["ttft_s"]) * 1000)

    metrics = {
        "requests_ok":       n_ok,
        "requests_err":      n_err,
        "throughput_rps":    round(n_ok / 300, 3),  # 300s total bench duration
        "lat_p50_ms":        round(_percentile(all_lats, 50), 1),
        "lat_p99_ms":        round(_percentile(all_lats, 99), 1),
        "lat_p999_ms":       round(_percentile(all_lats, 99.9), 1),
        "ttft_p50_ms":       round(_percentile(all_ttfts, 50), 1),
        "ttft_p99_ms":       round(_percentile(all_ttfts, 99), 1),
        # vLLM config (for x-axis labelling when comparing runs)
        "max_num_seqs":      MAX_NUM_SEQS,
        "gpu_memory_util":   GPU_MEM_UTIL,
        "chunked_prefill":   int(CHUNKED_PREFILL),
    }

    for org_id, lats in by_org.items():
        safe = org_id.replace("-", "_")
        metrics[f"{safe}_lat_p99_ms"]  = round(_percentile(lats, 99), 1)
        metrics[f"{safe}_lat_p50_ms"]  = round(_percentile(lats, 50), 1)
        metrics[f"{safe}_ttft_p99_ms"] = round(_percentile(by_org_ttft[org_id], 99), 1)

    if HAS_BOLT:
        bolt.send_metrics(metrics)
    else:
        print("\n  (apple_bolt not available — metrics logged to stdout only)")

    print("\n=== Metrics Summary ===")
    for k, v in sorted(metrics.items()):
        print(f"  {k:<35} {v}")

# ── Save vLLM server config as a JSON artifact ────────────────────────────────

server_params = {
    "model": MODEL, "served_model_name": SERVED_MODEL_NAME,
    "max_num_seqs": MAX_NUM_SEQS, "gpu_memory_utilization": GPU_MEM_UTIL,
    "max_model_len": MAX_MODEL_LEN, "enable_chunked_prefill": CHUNKED_PREFILL,
    "scheduling_policy": SCHEDULING_POLICY,
}
with open(ARTIFACTS / "server_params.json", "w") as f:
    json.dump(server_params, f, indent=2)

print("\n==> Done. Artifacts:", flush=True)
for p in sorted(ARTIFACTS.iterdir()):
    print(f"     {p.name}  ({p.stat().st_size:,} bytes)")
