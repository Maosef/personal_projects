#!/usr/bin/env python3
"""
Parameter sweep: submit one Bolt task per configuration point and wait for all.

Run from the vllm_bench/ directory:
    python bolt/sweep.py

Options:
    --dry-run    Print configs without submitting.
    --wait       Block until all tasks finish and print a result table.
    --tag TAG    Extra tag to identify this sweep (default: sweep-YYYYMMDD).
"""

import argparse
import csv
import io
import json
import sys
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import apple_bolt as bolt

# ── Sweep definition ──────────────────────────────────────────────────────────
#
# Each axis is a list of values.  The sweep is the Cartesian product of all
# axes in a group.  Groups are swept independently to keep the total manageable.
#
# Change these lists to focus on the axes you care about.

# Group 1: max_num_seqs effect (chunked_prefill off)
SEQS_SWEEP = [
    {"max_num_seqs": s, "enable_chunked_prefill": False, "gpu_memory_utilization": 0.90}
    for s in [8, 16, 32, 64, 128, 256]
]

# Group 2: chunked_prefill on vs off at the "sweet spot" batch size
CHUNKED_SWEEP = [
    {"max_num_seqs": 64, "enable_chunked_prefill": cp, "gpu_memory_utilization": 0.90}
    for cp in [False, True]
]

# Group 3: KV-cache memory pressure
MEM_SWEEP = [
    {"max_num_seqs": 64, "enable_chunked_prefill": False, "gpu_memory_utilization": m}
    for m in [0.70, 0.80, 0.90, 0.95]
]

# Dedup so group overlaps don't double-submit
def _key(p):
    return (p["max_num_seqs"], p["enable_chunked_prefill"], p["gpu_memory_utilization"])

_seen = set()
ALL_POINTS = []
for sweep in [SEQS_SWEEP, CHUNKED_SWEEP, MEM_SWEEP]:
    for p in sweep:
        k = _key(p)
        if k not in _seen:
            _seen.add(k)
            ALL_POINTS.append(p)

# ── Base config (same for every point) ───────────────────────────────────────

BASE_PARAMS = {
    "model":            "Qwen/Qwen2.5-7B-Instruct",
    "served_model_name": "vllm-bench",
    "max_model_len":    4096,
    "scheduling_policy": "fcfs",
    "bench_concurrency": 32,
    "bench_seed":       42,
}

# ── Submit ────────────────────────────────────────────────────────────────────

def point_name(p: dict, sweep_tag: str) -> str:
    cp = "cp1" if p["enable_chunked_prefill"] else "cp0"
    return f"vllm-bench-{sweep_tag}-seq{p['max_num_seqs']}-mem{int(p['gpu_memory_utilization']*100)}-{cp}"


def submit_sweep(sweep_tag: str, dry_run: bool) -> list:
    code_source = str(Path(__file__).parent.parent)  # vllm_bench/
    config_path = str(Path(__file__).parent / "config.yaml")

    submitted = []
    print(f"\n{'─'*60}")
    print(f"  Sweep tag : {sweep_tag}")
    print(f"  Points    : {len(ALL_POINTS)}")
    print(f"  Code dir  : {code_source}")
    print(f"{'─'*60}\n")

    for i, point in enumerate(ALL_POINTS, 1):
        params = {**BASE_PARAMS, **point}
        name = point_name(point, sweep_tag)

        overrides = {
            "name": name,
            "tags": ["vllm-bench", sweep_tag],
            "parameters": params,
        }

        print(f"  [{i:2d}/{len(ALL_POINTS)}] {name}")
        for k, v in point.items():
            print(f"          {k} = {v}")

        if dry_run:
            submitted.append({"name": name, "task_id": "DRY-RUN", "params": params})
            continue

        task_id = bolt.submit(
            config=overrides,
            code_source=code_source,
            config_file=config_path,
        )
        print(f"          → task_id: {task_id}\n")
        submitted.append({"name": name, "task_id": task_id, "params": params})

    return submitted


# ── Wait & summarise ──────────────────────────────────────────────────────────

def wait_and_report(submitted: list):
    print("\nWaiting for all tasks to complete ...\n")
    results = []
    for entry in submitted:
        task_id = entry["task_id"]
        if task_id == "DRY-RUN":
            continue
        task = bolt.wait(task_id)
        m = bolt.get_metrics(task_id) or {}
        results.append({
            "name":        entry["name"],
            "task_id":     task_id,
            "state":       task.state,
            "params":      entry["params"],
            "metrics":     m,
        })

    if not results:
        return

    print(f"\n{'═'*100}")
    print(f"  Sweep Results")
    print(f"{'═'*100}")
    header = (f"  {'Name':<45} {'State':<12} {'Seq':>4} {'Mem':>5}"
              f" {'CP':>3} {'RPS':>6} {'Lat p50':>9} {'Lat p99':>9} {'TTFT p99':>9}")
    print(header)
    print(f"  {'─'*98}")

    for r in results:
        p = r["params"]
        m = r["metrics"]
        cp = "Y" if p.get("enable_chunked_prefill") else "N"
        rps     = m.get("throughput_rps", float("nan"))
        lat_p50 = m.get("lat_p50_ms", float("nan"))
        lat_p99 = m.get("lat_p99_ms", float("nan"))
        ttft_p99= m.get("ttft_p99_ms", float("nan"))
        print(
            f"  {r['name']:<45} {r['state']:<12} {p.get('max_num_seqs'):>4}"
            f" {p.get('gpu_memory_utilization'):>5.2f} {cp:>3}"
            f" {rps:>6.2f} {lat_p50:>8.0f}ms {lat_p99:>8.0f}ms {ttft_p99:>8.0f}ms"
        )

    print(f"{'═'*100}\n")

    # Dump manifest with metrics
    out_path = Path(f"sweep_{results[0]['task_id'][:8]}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Manifest saved to {out_path}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Submit vLLM parameter sweep to Bolt")
    parser.add_argument("--dry-run", action="store_true", help="Print configs, do not submit")
    parser.add_argument("--wait",    action="store_true", help="Block until all tasks finish")
    parser.add_argument("--tag",     default=None,        help="Sweep identifier tag")
    args = parser.parse_args()

    from datetime import datetime
    sweep_tag = args.tag or f"sweep-{datetime.now().strftime('%Y%m%d')}"

    submitted = submit_sweep(sweep_tag, dry_run=args.dry_run)

    if args.dry_run:
        print(f"\n  [dry-run] Would submit {len(submitted)} tasks.")
        return

    print(f"\n  Submitted {len(submitted)} tasks tagged '{sweep_tag}'.")
    print(f"  View in Bolt UI or: bolt task ls --with-tags {sweep_tag}\n")

    if args.wait:
        wait_and_report(submitted)
    else:
        print("  Re-run with --wait to block and print a summary table.")
        print("  Or tail logs for a single task:")
        if submitted:
            print(f"    bolt task logs {submitted[0]['task_id']} --live\n")


if __name__ == "__main__":
    main()
