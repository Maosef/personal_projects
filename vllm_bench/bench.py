#!/usr/bin/env python3
"""
vLLM multi-org benchmarking harness.

Simulates realistic request traffic across multiple orgs/users with:
  - Per-org Poisson arrival processes
  - Global busyness multiplier that varies over a phase schedule
  - Streaming request support with TTFT measurement
  - Per-org latency percentile reporting (p50 / p99 / p99.9)
  - Optional CSV dump of raw results

Usage:
    python bench.py --config config.yaml
    python bench.py --config config.yaml --server http://localhost:8000 --model llama3
    python bench.py --config config.yaml --out results.csv
"""

import asyncio
import argparse
import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import aiohttp
import yaml


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class OrgConfig:
    org_id: str
    base_rps: float           # requests/sec at busyness = 1.0
    prompt_len_mean: int = 256  # approximate mean prompt tokens
    prompt_len_std: int = 64
    max_new_tokens: int = 128


@dataclass
class BusynessPhase:
    duration: float   # seconds for this phase
    busyness: float   # multiplier on all org base_rps values


@dataclass
class BenchConfig:
    server_url: str
    orgs: list
    phases: list
    concurrency: int = 64
    model: str = "default"
    timeout: float = 120.0
    seed: int = 42


@dataclass
class RequestResult:
    org_id: str
    start_time: float
    ttft: Optional[float]      # seconds to first token (None on error)
    total_latency: float       # seconds end-to-end
    prompt_tokens: int
    completion_tokens: int
    busyness: float
    error: Optional[str] = None


# ── Prompt generation ─────────────────────────────────────────────────────────

_TOPICS = [
    "distributed consensus algorithms",
    "transformer attention mechanisms",
    "cloud cost optimization strategies",
    "data pipeline reliability",
    "REST API design patterns",
    "zero-trust security architecture",
    "database query optimization",
    "Kubernetes scheduling",
    "feature engineering for ML",
    "observability and tracing",
    "gradient descent variants",
    "vector database indexing",
]

_VERBS = [
    "explain", "describe", "analyze", "summarize", "compare",
    "outline", "discuss", "review", "evaluate", "elaborate on",
]

_WORD_POOL = (
    "please consider the following approach when designing systems that require "
    "high throughput and low latency including caching layers load balancers "
    "service meshes circuit breakers retry policies exponential backoff jitter "
    "canary deployments blue green rollouts feature flags observability metrics "
    "distributed tracing structured logging anomaly detection autoscaling "
    "horizontal partitioning consistent hashing replication quorum reads writes "
    "eventual consistency strong consistency linearizability causal ordering "
    "vector clocks merkle trees bloom filters lsm trees b trees skip lists "
).split()


def make_prompt(org: OrgConfig, rng: random.Random) -> tuple:
    """Return (system, user) targeting roughly org.prompt_len_mean tokens."""
    topic = rng.choice(_TOPICS)
    verb = rng.choice(_VERBS)
    # Each word ≈ 1.3 tokens on average; target ~75% of prompt budget for padding
    n_words = max(5, int(rng.gauss(org.prompt_len_mean, org.prompt_len_std) * 0.75))
    padding = " ".join(rng.choices(_WORD_POOL, k=n_words))
    user = f"{verb.capitalize()} {topic}. Context: {padding}."
    system = f"You are a concise technical assistant serving organization {org.org_id}."
    return system, user


# ── Metrics ───────────────────────────────────────────────────────────────────

class MetricsCollector:
    def __init__(self):
        self._results: list = []
        self._lock = asyncio.Lock()

    async def record(self, result: RequestResult):
        async with self._lock:
            self._results.append(result)

    def snapshot(self) -> list:
        return list(self._results)


def percentile(data: list, p: float) -> float:
    if not data:
        return float("nan")
    s = sorted(data)
    idx = (len(s) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def fmt_ms(val: float) -> str:
    return f"{val:.0f}ms" if not math.isnan(val) else "  N/A "


def print_report(metrics: MetricsCollector, total_duration: float):
    results = metrics.snapshot()
    by_org: dict = defaultdict(list)
    err_by_org: dict = defaultdict(int)

    for r in results:
        if r.error:
            err_by_org[r.org_id] += 1
        else:
            by_org[r.org_id].append(r)

    all_org_ids = sorted(set(list(by_org) + list(err_by_org)))

    col = 104
    print(f"\n{'═' * col}")
    print(f"  Benchmark Report  ·  {total_duration:.1f}s  ·  {len(results)} requests total")
    print(f"{'═' * col}")
    print(
        f"  {'Org':<18} {'Reqs':>5} {'Err':>4} {'RPS':>6}"
        f"  {'TTFT p50':>9} {'TTFT p99':>9}"
        f"  {'Lat p50':>9} {'Lat p99':>9} {'Lat p99.9':>10}"
    )
    print(f"  {'─' * (col - 2)}")

    for org_id in all_org_ids:
        ok = by_org[org_id]
        errs = err_by_org[org_id]
        n = len(ok)
        rps = n / total_duration if total_duration > 0 else 0.0
        ttfts = [r.ttft for r in ok if r.ttft is not None]
        lats = [r.total_latency for r in ok]

        p50t = percentile(ttfts, 50) * 1000
        p99t = percentile(ttfts, 99) * 1000
        p50l = percentile(lats, 50) * 1000
        p99l = percentile(lats, 99) * 1000
        p999l = percentile(lats, 99.9) * 1000

        print(
            f"  {org_id:<18} {n:>5} {errs:>4} {rps:>6.2f}"
            f"  {fmt_ms(p50t):>9} {fmt_ms(p99t):>9}"
            f"  {fmt_ms(p50l):>9} {fmt_ms(p99l):>9} {fmt_ms(p999l):>10}"
        )

    print(f"{'═' * col}")
    all_ok = [r for r in results if not r.error]
    if all_ok:
        all_lats = [r.total_latency for r in all_ok]
        all_ttfts = [r.ttft for r in all_ok if r.ttft is not None]
        total_errs = len(results) - len(all_ok)
        print(
            f"  OVERALL  {len(all_ok)} ok / {total_errs} err"
            f"  ·  TTFT p99 = {percentile(all_ttfts, 99)*1000:.0f}ms"
            f"  ·  Lat p50 = {percentile(all_lats, 50)*1000:.0f}ms"
            f"  ·  Lat p99 = {percentile(all_lats, 99)*1000:.0f}ms"
            f"  ·  Throughput = {len(all_ok)/total_duration:.2f} rps"
        )
    print()


def write_csv(metrics: MetricsCollector, path: str):
    results = metrics.snapshot()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "org_id", "start_time", "ttft_s", "total_latency_s",
            "prompt_tokens", "completion_tokens", "busyness", "error",
        ])
        for r in results:
            w.writerow([
                r.org_id, f"{r.start_time:.6f}",
                f"{r.ttft:.6f}" if r.ttft is not None else "",
                f"{r.total_latency:.6f}",
                r.prompt_tokens, r.completion_tokens,
                f"{r.busyness:.3f}", r.error or "",
            ])
    print(f"  Raw results written to {path}")


# ── Request sender ────────────────────────────────────────────────────────────

async def send_request(
    session: aiohttp.ClientSession,
    config: BenchConfig,
    org: OrgConfig,
    prompt: tuple,
    busyness: float,
) -> RequestResult:
    system, user = prompt
    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "max_tokens": org.max_new_tokens,
        "stream": True,
        "temperature": 0.7,
    }

    start = time.perf_counter()
    ttft: Optional[float] = None
    completion_tokens = 0

    try:
        async with session.post(
            f"{config.server_url}/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=config.timeout),
        ) as resp:
            resp.raise_for_status()
            async for raw_line in resp.content:
                line = raw_line.decode(errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    completion_tokens += 1  # word-level proxy; token counts require /usage

        total_latency = time.perf_counter() - start
        prompt_tokens = len(user.split())  # rough; replace with tiktoken if needed
        return RequestResult(
            org_id=org.org_id,
            start_time=start,
            ttft=ttft,
            total_latency=total_latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            busyness=busyness,
        )

    except Exception as e:
        return RequestResult(
            org_id=org.org_id,
            start_time=start,
            ttft=None,
            total_latency=time.perf_counter() - start,
            prompt_tokens=0,
            completion_tokens=0,
            busyness=busyness,
            error=str(e),
        )


# ── Busyness controller ───────────────────────────────────────────────────────

class BusynessController:
    """Tracks the current busyness multiplier from a phase schedule."""

    def __init__(self, phases: list):
        self.phases = phases
        self.total_duration = sum(p.duration for p in phases)
        self._start: Optional[float] = None

    def start(self):
        self._start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self._start if self._start is not None else 0.0

    def current(self) -> float:
        t = self.elapsed()
        acc = 0.0
        for phase in self.phases:
            if t < acc + phase.duration:
                return phase.busyness
            acc += phase.duration
        return self.phases[-1].busyness if self.phases else 1.0

    def is_done(self) -> bool:
        return self._start is not None and self.elapsed() >= self.total_duration


# ── Traffic generators ────────────────────────────────────────────────────────

async def org_traffic_generator(
    org: OrgConfig,
    ctrl: BusynessController,
    queue: asyncio.Queue,
    rng: random.Random,
):
    """Drives one org's Poisson arrival process until the benchmark ends."""
    while not ctrl.is_done():
        busyness = ctrl.current()
        effective_rps = org.base_rps * busyness
        if effective_rps <= 0:
            await asyncio.sleep(0.05)
            continue
        interval = rng.expovariate(effective_rps)
        await asyncio.sleep(interval)
        if ctrl.is_done():
            break
        prompt = make_prompt(org, rng)
        await queue.put((org, prompt, ctrl.current()))


# ── Worker pool ───────────────────────────────────────────────────────────────

async def worker(
    session: aiohttp.ClientSession,
    config: BenchConfig,
    queue: asyncio.Queue,
    metrics: MetricsCollector,
    rng: random.Random,
    live: dict,
):
    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue
        except asyncio.CancelledError:
            break

        org, prompt, busyness = item
        live["active"] += 1
        result = await send_request(session, config, org, prompt, busyness)
        live["active"] -= 1
        live["done"] += 1
        await metrics.record(result)
        queue.task_done()


# ── Progress line ─────────────────────────────────────────────────────────────

async def progress_loop(metrics: MetricsCollector, ctrl: BusynessController, live: dict):
    while not ctrl.is_done():
        await asyncio.sleep(5.0)
        snap = metrics.snapshot()
        ok = [r for r in snap if not r.error]
        errs = len(snap) - len(ok)
        lats = [r.total_latency for r in ok]
        p99 = percentile(lats, 99) * 1000 if lats else 0.0
        elapsed = ctrl.elapsed()
        print(
            f"  t={elapsed:5.0f}s  busyness={ctrl.current():.1f}x"
            f"  done={len(ok)}  err={errs}  in-flight={live['active']}"
            f"  p99_lat={p99:.0f}ms",
            flush=True,
        )


# ── Orchestrator ──────────────────────────────────────────────────────────────

async def run_benchmark(config: BenchConfig):
    rng = random.Random(config.seed)
    metrics = MetricsCollector()
    queue: asyncio.Queue = asyncio.Queue(maxsize=config.concurrency * 8)
    ctrl = BusynessController(config.phases)
    live = {"active": 0, "done": 0}

    connector = aiohttp.TCPConnector(limit=config.concurrency + 32)
    async with aiohttp.ClientSession(connector=connector) as session:
        ctrl.start()
        wall_start = time.perf_counter()

        workers = [
            asyncio.create_task(
                worker(
                    session, config, queue, metrics,
                    random.Random(rng.randint(0, 2**32)), live,
                )
            )
            for _ in range(config.concurrency)
        ]

        generators = [
            asyncio.create_task(
                org_traffic_generator(
                    org, ctrl, queue,
                    random.Random(rng.randint(0, 2**32)),
                )
            )
            for org in config.orgs
        ]

        printer = asyncio.create_task(progress_loop(metrics, ctrl, live))

        await asyncio.gather(*generators)
        await queue.join()          # drain in-flight requests
        printer.cancel()
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

        total_duration = time.perf_counter() - wall_start

    return metrics, total_duration


# ── Config loading ────────────────────────────────────────────────────────────

def load_config(path: str) -> BenchConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)

    orgs = [OrgConfig(**o) for o in raw["orgs"]]
    phases = [BusynessPhase(**p) for p in raw["phases"]]
    return BenchConfig(
        server_url=raw["server_url"],
        orgs=orgs,
        phases=phases,
        concurrency=raw.get("concurrency", 64),
        model=raw.get("model", "default"),
        timeout=raw.get("timeout", 120.0),
        seed=raw.get("seed", 42),
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="vLLM multi-org benchmarking harness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--server", help="Override server URL from config")
    parser.add_argument("--model",  help="Override model name from config")
    parser.add_argument("--concurrency", type=int, help="Override max concurrency")
    parser.add_argument("--out", metavar="FILE.csv", help="Write raw results to CSV")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.server:
        config.server_url = args.server
    if args.model:
        config.model = args.model
    if args.concurrency:
        config.concurrency = args.concurrency

    total_s = sum(p.duration for p in config.phases)
    phase_summary = " → ".join(f"{p.busyness:.1f}x/{p.duration:.0f}s" for p in config.phases)
    print(f"\nvLLM Benchmark Harness")
    print(f"  Server      : {config.server_url}")
    print(f"  Model       : {config.model}")
    print(f"  Orgs        : {len(config.orgs)}")
    print(f"  Duration    : {total_s:.0f}s  [{phase_summary}]")
    print(f"  Concurrency : {config.concurrency}")
    print()

    try:
        metrics, duration = asyncio.run(run_benchmark(config))
    except KeyboardInterrupt:
        print("\n  Interrupted — printing partial results.\n")
        sys.exit(0)

    print_report(metrics, duration)

    if args.out:
        write_csv(metrics, args.out)


if __name__ == "__main__":
    main()
