# vLLM Latency Model: How and Why Request Latency Changes

This document explains the mechanics behind request latency in vLLM, what
parameters control it, and how latency behaves as concurrency and batch size
increase.  All plots are **synthetic** — they are based on analytic models
with realistic parameter values for H100/A100 hardware and a 7B FP16 model.
The goal is to build intuition so you can predict latency from first
principles and design real experiments to validate it.

---

## The two phases of a request

Every request goes through two phases before the user sees the full response:

| Phase | What happens | Cost driver |
|---|---|---|
| **Prefill** | All prompt tokens processed in one forward pass to populate the KV cache | Compute-bound: O(L²) attention, scales with prompt length |
| **Decode** | One new token generated per forward pass until `max_new_tokens` reached | Memory-bandwidth bound at typical batch sizes |

The first token the user receives marks the end of prefill.  This latency is
called **TTFT (Time to First Token)** and is the primary SLA signal for
interactive applications.

---

## Fig 1: Decode roofline — when does batching stop being free?

![Fig 1](plots/fig1_decode_roofline.png)

### The roofline model

Each decode step needs to:
1. **Load the model weights** from GPU HBM into SM registers (memory-bandwidth cost)
2. **Run the matrix multiplications** (compute cost)

The step time is whichever takes longer:

```
t_step = max(model_size / memory_BW, 2 × batch_size × params / TFLOPS)
```

This defines a **balance point** — the batch size at which compute time equals
memory-bandwidth time.  Below the balance point the GPU is **memory-bandwidth
bound**: adding more sequences to the batch is essentially free because the
weights must be loaded anyway.  Above it the GPU is **compute bound**: each
additional sequence adds proportionally more time.

| GPU | 7B FP16 balance point |
|---|---|
| H100 SXM (1.5 PFLOPS, 3.35 TB/s) | ~448 tokens |
| A100 80GB (312 TFLOPS, 2.0 TB/s) | ~156 tokens |

**Practical implication**: up to the balance point you can pack many sequences
into the batch without increasing per-token latency.  This is the regime where
`max_num_seqs` primarily controls throughput rather than latency.  Once you
exceed the balance point, each extra sequence adds a proportional latency
penalty.

---

## What is `max_num_seqs`?

`max_num_seqs` is vLLM's hard cap on the number of sequences that can be
**in the batch at the same time**.  It is the effective maximum batch size.

vLLM uses **continuous batching**: as soon as one sequence finishes decode
(and leaves the batch), a waiting request can be admitted.  The batch is never
padded to a fixed size — but it is never allowed to grow beyond `max_num_seqs`.

When all `max_num_seqs` slots are occupied and a new request arrives, it must
**wait in a queue** until a slot opens.  This queue wait is included in TTFT.

### Why not set `max_num_seqs` as high as possible?

Larger batch → more KV cache memory per step:
- KV cache size scales as `2 × num_layers × num_heads × head_dim × seq_len`
- All `max_num_seqs` sequences compete for the fixed KV cache memory
  (`gpu_memory_utilization` controls how much VRAM is reserved for KV cache)
- If you exceed the KV cache, vLLM will evict or block sequences (OOM risk)

Larger batch → higher per-token latency above the balance point:
- Above ~448 tokens (H100, 7B), adding sequences increases step time
- p50 latency rises slowly; p99 rises much faster due to queuing effects

**The tradeoff**: small `max_num_seqs` keeps individual request latency low but
limits throughput; large `max_num_seqs` increases throughput but may push you
above the roofline balance point and increase latency under load.

---

## Fig 2: The queuing hockey stick

![Fig 2](plots/fig2_queuing_hockey_stick.png)

Once you understand that requests queue when the batch is full, the latency
curve follows directly from queuing theory.

### M/M/1 approximation

Modelling the vLLM server as an M/M/1 queue (Poisson arrivals, exponential
service times, single server) gives:

```
E[wait] = ρ / (μ(1 - ρ))     where ρ = λ/μ (utilization)
```

The p99 wait time scales as:

```
t_p99 ≈ (4.605 + ln ρ) × S / (1 - ρ)     (S = mean service time)
```

As ρ → 1 the `1/(1-ρ)` term diverges, producing the characteristic
**hockey stick** curve.  Key observations:

- **p50 latency** barely moves until ~70% utilization
- **p99 latency** starts rising noticeably above 70% utilization
- **p99.9 latency** blows up first and hardest
- At 90% utilization, p99/p50 ≈ 5–10×

### Why tail latency is disproportionately affected

The unlucky p99 request arrives just after a long request started service and
must wait for the entire batch to drain.  The more loaded the server, the
longer that wait.  p50 requests often find an empty slot; p99 requests do not.

**Practical rule**: keep utilization below 70% if p99 SLA is important.
Above 80% utilization, p99 latency will be multiple times the idle-server
baseline.

---

## Fig 3: Head-of-line blocking

![Fig 3](plots/fig3_head_of_line_blocking.png)

### The problem

In the default scheduler, a single request's prefill occupies the **entire
GPU** for the duration of the prefill pass.  For a 2K-token prompt on an H100
7B model, that is ~200–300 ms.  During that time:

- All other in-flight decode steps are **stalled** — no tokens are generated
- Any new short-prompt request that arrives must wait even if there are
  nominally free slots, because the GPU is busy

This is **head-of-line (HOL) blocking**: one long request at the front of the
queue delays every request behind it.

The effect on TTFT is multiplicative: a short-prompt request that would
normally see <50 ms TTFT might wait 300+ ms just because a long-prompt
request happened to be scheduled first.

### Chunked prefill as the fix

**Chunked prefill** (`--enable-chunked-prefill`) splits each prefill into small
chunks (configurable token budget, default ~512 tokens) and interleaves them
with decode steps.  In each scheduling step:

1. Decode all active sequences (one token each)
2. Prefill one chunk of the incoming request's prompt

This means:
- Decode latency is never stalled for more than one short step
- TTFT for new requests is bounded by `ceil(prompt_len / chunk_size) × step_time`
  rather than `whole_prompt_prefill_time`
- In Fig 3, Req D's TTFT drops from 350 ms (blocked by Req A's full prefill)
  to 75 ms (waits only one scheduling step)

**Cost**: chunked prefill reduces raw prefill throughput by ~5–10% because the
attention computation is less efficient when split across steps.

**When to enable it**: whenever your traffic mixes short and long prompts, or
whenever you have a latency-sensitive interactive workload sharing the server
with batch workloads.

---

## Fig 4: max_num_seqs controls the admission queue

![Fig 4](plots/fig4_max_num_seqs.png)

### Left panel: p99 TTFT vs arrival rate

Each curve shows how p99 TTFT increases with arrival rate for a different
`max_num_seqs` value.

- Smaller `max_num_seqs` (e.g. N=8): capacity is low (dotted line), so the
  queue fills faster as arrival rate increases; p99 rises steeply at low RPS
- Larger `max_num_seqs` (e.g. N=128): capacity is high, so the server can
  absorb more traffic before the queue fills; but each request may take longer
  because the batch is bigger

The **hockey stick** bends further right as N increases, but the tail latency
floor also rises.

### Does queuing happen with continuous batching?

**Yes.** Continuous batching means there is no fixed discrete "batch
boundary" — when one sequence finishes, a waiting request enters immediately.
However, `max_num_seqs` is still a hard cap.  When all slots are occupied,
new arrivals join an **external admission queue** outside the batch.  They are
not being processed — they are waiting for a slot.  This queue wait is the
dominant component of TTFT under load.

So the answer to "does queuing happen?" is:
- If arrival rate < max throughput (`max_num_seqs × tokens/step / mean_output`):
  the queue stays short; median TTFT ≈ prefill time
- If arrival rate ≥ max throughput: the queue grows without bound; all latency
  percentiles diverge

### Right panel: throughput vs p99 TTFT tradeoff

At a fixed utilization, higher `max_num_seqs` always gives more throughput but
not always lower latency (because a bigger batch means each step takes longer).
The optimal N is the one that keeps you in the memory-bandwidth-bound regime
while handling your target throughput.  For H100 7B, that is roughly N=32–128
depending on traffic.

---

## Fig 5: Noisy neighbour — mixing prompt lengths

![Fig 5](plots/fig5_noisy_neighbour.png)

When multiple orgs share a vLLM server and their prompt lengths differ
significantly, the org with long prompts becomes a **noisy neighbour** for the
org with short prompts.

### Without chunked prefill

Each long-prompt request holds the GPU for its entire prefill duration
(~200 ms for a 2K-token prompt).  As the fraction of long-prompt traffic
increases:
- The fraction of time the GPU is blocked in long prefills grows
- Short-prompt requests that would have seen 10 ms TTFT now wait 200+ ms

Fig 5(a) shows p99 TTFT of the short-prompt org growing rapidly as heavy
traffic increases.  At 40% heavy traffic, p99 is already 10–20× the ideal.

### With chunked prefill

Chunked prefill bounds the blocking time per scheduling step.  The
short-prompt org's p99 TTFT stays close to its prefill time regardless of how
many long-prompt requests are in flight.  The overhead is a few extra
scheduling steps (each ~5 ms for chunk processing).

Fig 5(b) shows the comparison at a fixed 30% heavy-traffic mix:
- No chunked prefill: short-prompt org p99 is heavily inflated
- Chunked prefill (N=64 or N=16): short-prompt org p99 stays near baseline

### Practical multi-tenant design

| Approach | Pros | Cons |
|---|---|---|
| Single shared vLLM server | Simple deployment | Noisy neighbour without chunked prefill |
| Enable chunked prefill | Eliminates HOL blocking | ~5–10% throughput overhead |
| Separate servers per org | Perfect isolation | Resource inefficiency |
| Priority scheduling | Real-time org gets low-latency slots | More complex config |

The cheapest reliable fix is almost always **chunked prefill**.

---

## Summary: what to tune for latency

| Goal | Lever | Direction |
|---|---|---|
| Lower p50 TTFT | Arrival rate / utilization | Keep ρ < 0.7 |
| Lower p99 TTFT | `max_num_seqs` | Smaller N → less queue wait under low-medium load |
| Eliminate HOL blocking | `--enable-chunked-prefill` | On |
| More throughput | `max_num_seqs`, `gpu_memory_utilization` | Larger values |
| Reduce OOM risk | `gpu_memory_utilization` | 0.85–0.90 is a safe range |
| Isolate latency-sensitive org | chunked prefill + priority scheduling | Priority per org |

---

## How to run real experiments

The `bench.py` harness is designed to measure these effects empirically.

### Reproduce the queuing hockey stick

```bash
# Vary the busyness multiplier from 0.5 to 2.0 in the phase schedule
# Plot p50/p99 TTFT per phase as a function of arrival rate
python bench.py --config config.yaml --out hockey_stick.csv
```

### Measure HOL blocking vs chunked prefill

Submit two Bolt tasks with identical configs except `enable_chunked_prefill`:

```bash
bolt task submit --tar . --config bolt/config.yaml \
  --update-config '{"parameters": {"enable_chunked_prefill": false}}' --watch

bolt task submit --tar . --config bolt/config.yaml \
  --update-config '{"parameters": {"enable_chunked_prefill": true}}' --watch
```

Compare p99 TTFT for `org-realtime` (short prompts) across both runs.

### Sweep max_num_seqs

```bash
python bolt/sweep.py --tag latency-model-v1 --wait
```

The sweep covers `max_num_seqs` in [8, 16, 32, 64, 128, 256] and both chunked
prefill settings, producing the data needed to validate Fig 4.

---

## Regenerating the plots

```bash
cd docs/
pip install matplotlib numpy
python generate_plots.py
# Plots saved to docs/plots/
```
