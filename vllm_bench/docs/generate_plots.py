#!/usr/bin/env python3
"""
Synthetic latency-model plots for latency_model.md.

All values are illustrative approximations of realistic hardware/model
parameters.  Run from the docs/ directory:

    pip install matplotlib numpy
    python generate_plots.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT = Path(__file__).parent / "plots"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "lines.linewidth": 2.2,
})

C = dict(
    h100="#2563eb", a100="#7c3aed",
    p50="#16a34a", p99="#dc2626", p999="#9f1239",
    prefill="#f59e0b", decode="#3b82f6",
    stalled="#cbd5e1", waiting="#94a3b8",
    cp_on="#0891b2", cp_off="#ea580c",
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def p99_queue_wait(rho, mean_service_ms):
    """M/M/1 p99 queue waiting time. rho may be an array."""
    rho = np.asarray(rho, dtype=float)
    rho_safe = np.clip(rho, 1e-6, 0.999)
    # P(W > t) = rho * exp(-t*(1-rho)/S)  =>  t_p99 = (4.605 + ln(rho)) * S/(1-rho)
    t = (4.605 + np.log(rho_safe)) * mean_service_ms / (1 - rho_safe)
    return np.where(rho < 0.01, 0.0, np.maximum(0.0, t))


def latency_percentile(rho, baseline_ms, pct_multiplier):
    """
    Simplified hockey-stick model:
        latency_p = baseline * (1 + pct_multiplier * rho / (1 - rho))
    multipliers: p50 ≈ 0.5, p99 ≈ 3, p999 ≈ 7
    """
    rho = np.clip(np.asarray(rho, dtype=float), 0, 0.999)
    return baseline_ms * (1 + pct_multiplier * rho / (1 - rho))


# ── Fig 1: Decode throughput roofline ─────────────────────────────────────────

def fig1_decode_roofline():
    params     = 7e9
    model_gb   = params * 2  # FP16: 14 GB

    hw = {
        "H100 SXM  (1.5 PF/s, 3.35 TB/s)": dict(bw=3.35e12, fl=1.5e15,  c=C["h100"], ls="-"),
        "A100 80GB (312 TF/s, 2.0 TB/s)":  dict(bw=2.00e12, fl=0.312e15, c=C["a100"], ls="--"),
    }

    batch = np.logspace(0, 3.4, 500)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for name, g in hw.items():
        t_bw   = model_gb / g["bw"]
        t_comp = 2 * batch * params / g["fl"]
        t_step = np.maximum(t_bw, t_comp)
        bal    = model_gb * g["fl"] / (g["bw"] * 2 * params)
        tput   = batch / t_step / 1e3   # K tokens/sec
        lat    = t_step * 1000          # ms / decode step

        ax1.plot(batch, tput, label=name, color=g["c"], ls=g["ls"])
        ax1.axvline(bal, color=g["c"], ls=":", alpha=0.5, lw=1.4)
        ax1.text(bal * 1.1, tput.max() * 0.15, f"  bal≈{bal:.0f}",
                 color=g["c"], fontsize=8.5)

        ax2.plot(batch, lat, label=name, color=g["c"], ls=g["ls"])
        ax2.axvline(bal, color=g["c"], ls=":", alpha=0.5, lw=1.4)

    ax1.set(xscale="log",
            xlabel="Concurrent decode tokens (batch size)",
            ylabel="Decode throughput (K tokens / sec)",
            title="(a) Throughput: linear rise → compute ceiling")
    ax1.legend(fontsize=8.5)

    ax2.set(xscale="log", yscale="log",
            xlabel="Concurrent decode tokens (batch size)",
            ylabel="Time per decode step (ms)",
            title="(b) Per-token latency: flat then linear rise")
    ax2.legend(fontsize=8.5)

    # Region annotations
    ax2.text(3,   50, "memory-BW bound\n(flat — batching is free)",
             fontsize=8, color="#555", ha="left")
    ax2.text(900, 3,  "compute bound\n(latency ∝ batch)",
             fontsize=8, color="#555", ha="left")

    fig.suptitle("Fig 1 · Decode Roofline — 7B model, FP16  [synthetic]",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_decode_roofline.png", bbox_inches="tight")
    plt.close()
    print("  fig1 saved")


# ── Fig 2: Queuing hockey stick ───────────────────────────────────────────────

def fig2_queuing_hockey_stick():
    rho = np.linspace(0.01, 0.97, 400)
    baseline_ms = 600  # mean service time (TTFT + decode for typical request)

    p50  = latency_percentile(rho, baseline_ms, 0.5)
    p99  = latency_percentile(rho, baseline_ms, 3.0)
    p999 = latency_percentile(rho, baseline_ms, 7.0)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    ax.plot(rho * 100, p999 / 1000, color=C["p999"], ls="--", label="p99.9")
    ax.plot(rho * 100, p99  / 1000, color=C["p99"],          label="p99")
    ax.plot(rho * 100, p50  / 1000, color=C["p50"],  ls="--", label="p50")
    ax.axhline(baseline_ms / 1000, color="#999", ls=":", lw=1.2,
               label=f"baseline service time ({baseline_ms}ms)")

    # Mark the "safe zone"
    ax.axvspan(0, 70, alpha=0.06, color="green")
    ax.axvspan(70, 85, alpha=0.06, color="orange")
    ax.axvspan(85, 100, alpha=0.06, color="red")
    ax.text(35,  0.2, "safe zone\n(p99 ≈ 2–3×\nbaseline)", ha="center",
            fontsize=8.5, color="#166534")
    ax.text(77,  4.5, "p99\nrising", ha="center", fontsize=8.5, color="#92400e")
    ax.text(92,  9.5, "danger\nzone", ha="center", fontsize=8.5, color="#991b1b")

    ax.set(xlabel="Server utilization ρ (%)",
           ylabel="Latency (seconds)",
           title="Fig 2 · Queuing hockey stick: latency vs server utilization  [synthetic]",
           xlim=(0, 98), ylim=(0, 12))
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT / "fig2_queuing_hockey_stick.png", bbox_inches="tight")
    plt.close()
    print("  fig2 saved")


# ── Fig 3: Head-of-line blocking timeline ─────────────────────────────────────

def fig3_head_of_line_blocking():
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12, 5.8), sharex=True)
    fig.subplots_adjust(hspace=0.45)

    COLORS = {
        "prefill": C["prefill"],
        "decode":  C["decode"],
        "stalled": C["stalled"],
        "waiting": C["waiting"],
    }

    req_labels = [
        "Req D\n(new, short\nprompt)",
        "Req C\n(in decode)",
        "Req B\n(in decode)",
        "Req A\n(long prompt\n~2K tokens)",
    ]
    # rows bottom to top: D=0, C=1, B=2, A=3

    def draw_timeline(ax, rows, title, ttft_mark=None):
        for y, segs in enumerate(rows):
            for start, dur, kind in segs:
                ax.broken_barh([(start, dur)], (y - 0.38, 0.76),
                               facecolors=COLORS[kind],
                               edgecolors="white", linewidth=0.8)
        ax.set(yticks=list(range(len(rows))),
               yticklabels=req_labels,
               xlim=(-10, 620),
               ylim=(-0.7, 3.7),
               title=title)
        ax.set_xlabel("")
        if ttft_mark:
            t_ttft, label = ttft_mark
            ax.axvline(t_ttft, color="#dc2626", ls="--", lw=1.5, alpha=0.7)
            ax.text(t_ttft + 8, -0.55, label, color="#dc2626", fontsize=8.5)

    # ── Without chunked prefill ──────────────────────────────────────────────
    without = [
        # Req D (y=0): waits 300ms, then 50ms prefill, then decode
        [(0, 300, "waiting"), (300, 50, "prefill"), (350, 240, "decode")],
        # Req C (y=1): stalled during A's prefill, then decode
        [(0, 300, "stalled"), (300, 290, "decode")],
        # Req B (y=2): stalled, then decode
        [(0, 300, "stalled"), (300, 290, "decode")],
        # Req A (y=3): big prefill then decode
        [(0, 300, "prefill"), (300, 290, "decode")],
    ]

    draw_timeline(
        ax_top, without,
        "WITHOUT chunked prefill: Req A's 300 ms prefill blocks the entire GPU",
        ttft_mark=(350, "Req D TTFT = 350 ms\n(waited 300 ms for a batch slot)"),
    )

    # Double-headed arrow showing the blocked region
    ax_top.annotate("", xy=(300, 2.62), xytext=(0, 2.62),
                    arrowprops=dict(arrowstyle="<->", color="#dc2626", lw=1.5))
    ax_top.text(150, 2.82, "GPU blocked — all decode stalled",
                ha="center", fontsize=8.5, color="#dc2626")

    # ── With chunked prefill ─────────────────────────────────────────────────
    # Each 25 ms scheduling step: prefill chunk for Req A + decode for B, C, D
    step = 25
    n_chunks = 12  # 12 × 25 ms = 300 ms total prefill work for A

    # Req A: one yellow chunk per step, then decode
    a_chunks = [(i * step, step, "prefill") for i in range(n_chunks)]
    a_chunks.append((n_chunks * step, 290, "decode"))

    chunked = [
        # Req D: waits one step, small prefill (50 ms), then decode
        [(0, 25, "waiting"), (25, 50, "prefill"), (75, 515, "decode")],
        # Req B, C: continuous decode — no stalls
        [(0, 590, "decode")],
        [(0, 590, "decode")],
        # Req A
        a_chunks,
    ]

    draw_timeline(
        ax_bot, chunked,
        "WITH chunked prefill: prefill interleaved with decode — no stalls",
        ttft_mark=(75, "Req D TTFT = 75 ms\n(4.7× faster)"),
    )

    ax_bot.set_xlabel("Time (ms)")

    # Legend
    patches = [
        mpatches.Patch(color=C["prefill"], label="Prefill"),
        mpatches.Patch(color=C["decode"],  label="Decode"),
        mpatches.Patch(color=C["stalled"], label="Stalled (blocked)"),
        mpatches.Patch(color=C["waiting"], label="Waiting in queue"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.01), fontsize=9)

    fig.suptitle("Fig 3 · Head-of-line Blocking  [illustrative timing]",
                 fontweight="bold", fontsize=11)
    fig.savefig(OUT / "fig3_head_of_line_blocking.png", bbox_inches="tight")
    plt.close()
    print("  fig3 saved")


# ── Fig 4: max_num_seqs controls the queue ────────────────────────────────────

def fig4_max_num_seqs():
    # Synthetic model: H100, 7B, FP16
    # mean service time S = prefill_time + output_tokens * t_per_token
    # t_per_token = 4.18 ms (BW-bound), mean_output = 128, mean_prompt = 256
    t_per_tok_ms  = 4.18
    mean_out      = 128
    prefill_ms    = 256 * 0.1     # 256 prompt tokens × 0.1 ms/token
    S_ms          = prefill_ms + mean_out * t_per_tok_ms  # ~560 ms

    max_num_seqs_vals = [8, 16, 32, 64, 128]
    colors = ["#dc2626", "#ea580c", "#ca8a04", "#16a34a", "#2563eb"]

    def max_rps(N):
        # throughput = min(N, balance_point) * steps_per_sec / mean_output
        balance_pt = 448   # H100 7B balance point in tokens
        eff_batch  = min(N, balance_pt)
        steps_per_sec = 1000 / t_per_tok_ms   # 239
        return eff_batch * steps_per_sec / mean_out

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: p99 TTFT vs arrival rate
    for N, col in zip(max_num_seqs_vals, colors):
        mu     = max_rps(N)          # max requests/sec
        lam    = np.linspace(0, mu * 0.97, 400)
        rho    = lam / mu
        # p99 TTFT = prefill_time + p99 queue wait
        # p99 queue wait from M/M/1: (4.605 + ln(rho)) * S/(1-rho)
        wait_p99 = p99_queue_wait(rho, S_ms)
        ttft_p99 = prefill_ms + wait_p99

        ax1.plot(lam, ttft_p99 / 1000, color=col, label=f"max_num_seqs={N}")
        ax1.axvline(mu, color=col, ls=":", alpha=0.35, lw=1)

    ax1.set(xlabel="Arrival rate (requests / sec)",
            ylabel="p99 TTFT (seconds)",
            ylim=(0, 12),
            title="(a) p99 TTFT vs arrival rate\nfor different max_num_seqs")
    ax1.legend(fontsize=8.5)
    ax1.text(0.97, 0.95, "dotted lines = max capacity\nfor each N",
             transform=ax1.transAxes, ha="right", va="top",
             fontsize=8, color="#555")

    # Right: throughput vs p99 latency tradeoff curve (sweep N at fixed utilisation)
    utilizations = [0.5, 0.7, 0.85]
    util_colors  = ["#16a34a", "#f59e0b", "#dc2626"]
    util_labels  = ["50% utilization", "70% utilization", "85% utilization"]

    N_range = np.array([4, 8, 16, 32, 64, 128, 256])

    for rho_fixed, uc, ul in zip(utilizations, util_colors, util_labels):
        tputs = []
        lats  = []
        for N in N_range:
            mu   = max_rps(N)
            lam  = rho_fixed * mu
            wait = p99_queue_wait(rho_fixed, S_ms)
            tputs.append(lam)
            lats.append((prefill_ms + wait) / 1000)
        ax2.plot(tputs, lats, color=uc, marker="o", ms=5, label=ul)
        for N, x, y in zip(N_range, tputs, lats):
            if N in [8, 32, 128]:
                ax2.annotate(f"N={N}", (x, y), textcoords="offset points",
                             xytext=(4, 4), fontsize=7.5, color=uc)

    ax2.set(xlabel="Sustained throughput (requests / sec)",
            ylabel="p99 TTFT (seconds)",
            title="(b) Throughput vs p99 TTFT tradeoff\n(each point = one value of max_num_seqs)")
    ax2.legend(fontsize=8.5)

    fig.suptitle("Fig 4 · max_num_seqs controls the admission queue  [synthetic, H100 7B]",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_max_num_seqs.png", bbox_inches="tight")
    plt.close()
    print("  fig4 saved")


# ── Fig 5: Noisy-neighbour effect ─────────────────────────────────────────────

def fig5_noisy_neighbour():
    frac_heavy = np.linspace(0, 0.6, 200)

    # Light org: short prompts (100 tokens → ~10ms prefill)
    # Heavy org: long prompts (2K tokens → ~200ms prefill)
    T_light_prefill = 10.0   # ms
    T_heavy_prefill = 200.0  # ms
    step_ms         = 5.0    # one scheduling step with chunked prefill
    arrival_rate    = 20.0   # total req/s

    def p99_ttft_no_chunked(fh):
        # Each heavy request holds the GPU for T_heavy ms
        # Effective blocking fraction of time = fh * arrival_rate * T_heavy / 1000
        blocking_rho = np.minimum(fh * arrival_rate * T_heavy_prefill / 1000, 0.95)
        extra = latency_percentile(blocking_rho, T_heavy_prefill, pct_multiplier=3.0)
        return T_light_prefill + extra

    def p99_ttft_chunked(fh):
        # With chunked prefill, max extra wait per light request = a few step_ms
        # grows very slowly with frac_heavy
        extra = step_ms * 2 * (1 + fh * 0.5)
        return T_light_prefill + extra

    def p99_ttft_chunked_low_N(fh):
        # Lower max_num_seqs = smaller batch = shorter steps, slightly better
        extra = step_ms * 1.2 * (1 + fh * 0.3)
        return T_light_prefill + extra

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: p99 TTFT of short-prompt org vs frac_heavy
    ax1.plot(frac_heavy * 100, p99_ttft_no_chunked(frac_heavy),
             color=C["cp_off"], label="no chunked prefill")
    ax1.plot(frac_heavy * 100, p99_ttft_chunked(frac_heavy),
             color=C["cp_on"],  label="chunked prefill (max_num_seqs=64)")
    ax1.plot(frac_heavy * 100, p99_ttft_chunked_low_N(frac_heavy),
             color=C["h100"], ls="--", label="chunked prefill (max_num_seqs=16)")
    ax1.axhline(T_light_prefill, color="#999", ls=":", lw=1.2,
                label="ideal (no interference)")

    ax1.set(xlabel="Fraction of traffic from long-prompt org (%)",
            ylabel="p99 TTFT of short-prompt org (ms)",
            title="(a) Noisy-neighbour: p99 TTFT of org-realtime\nas mix of long-prompt traffic increases")
    ax1.legend(fontsize=8.5)

    # Right: p99 TTFT per org at a fixed 30% heavy traffic share
    frac_fixed = 0.30
    configs = [
        ("no chunked prefill",     p99_ttft_no_chunked(frac_fixed), C["cp_off"]),
        ("chunked (N=64)",         p99_ttft_chunked(frac_fixed),    C["cp_on"]),
        ("chunked (N=16)",         p99_ttft_chunked_low_N(frac_fixed), C["h100"]),
    ]
    heavy_ttft = T_heavy_prefill * np.array([1.0, 1.0, 1.05])  # heavy org roughly same

    x      = np.arange(len(configs))
    width  = 0.35
    labels = [c[0] for c in configs]
    light  = [c[1] for c in configs]

    ax2.bar(x - width/2, light,      width, label="org-realtime (short)",
            color=[c[2] for c in configs], alpha=0.85)
    ax2.bar(x + width/2, heavy_ttft, width, label="org-batch (long)",
            color=[c[2] for c in configs], alpha=0.45, hatch="//")

    ax2.set(xticks=x, xticklabels=labels,
            ylabel="p99 TTFT (ms)",
            title=f"(b) Per-org p99 TTFT\nat {frac_fixed*100:.0f}% heavy traffic")
    ax2.legend(fontsize=8.5)

    fig.suptitle("Fig 5 · Noisy-neighbour Effect  [synthetic]",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_noisy_neighbour.png", bbox_inches="tight")
    plt.close()
    print("  fig5 saved")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating plots ...")
    fig1_decode_roofline()
    fig2_queuing_hockey_stick()
    fig3_head_of_line_blocking()
    fig4_max_num_seqs()
    fig5_noisy_neighbour()
    print(f"Done. Saved to {OUT}/")
