from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"

BG_FIG = "#0f172a"
BG_AX = "#1e293b"
GRID_COLOR = "#334155"
TEXT_COLOR = "#e2e8f0"
MUTED_TEXT = "#94a3b8"

COLOR_CYAN = "#38bdf8"
COLOR_GREEN = "#34d399"
COLOR_AMBER = "#fbbf24"
COLOR_ROSE = "#fb7185"
COLOR_VIOLET = "#a78bfa"


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TEXT_COLOR, labelsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#475569")
        ax.spines[spine].set_linewidth(1.0)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)


def generate_continuous_vs_static_chart() -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.6), facecolor=BG_FIG)
    fig.subplots_adjust(top=0.78, bottom=0.14, left=0.06, right=0.97, wspace=0.28)

    fig.suptitle(
        "Continuous vs. Static Batching — Qwen2.5-7B-Instruct (4-bit NF4, Tesla T4)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "16 Heterogeneous Requests  |  Peak VRAM: 5,786.83 MB (identical)  |  INT8 KV Pool: 384 blocks × 16 slots",
        ha="center",
        color=MUTED_TEXT,
        fontsize=10.5,
    )

    # Panel 1: Throughput (tok/s)
    ax1 = axes[0]
    _style_axis(ax1)
    labels = ["Static\nBatching", "Continuous\nBatching"]
    tps_vals = [34.05, 57.70]
    bars1 = ax1.bar(labels, tps_vals, width=0.52, color=[COLOR_CYAN, COLOR_GREEN], edgecolor="#0f172a", linewidth=1.2)
    ax1.set_title("Aggregate Throughput", color=TEXT_COLOR, fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_ylabel("Tokens / sec", color=TEXT_COLOR, fontsize=10.5)
    ax1.set_ylim(0, 72)
    for bar, val in zip(bars1, tps_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.2f}\ntok/s",
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontsize=10,
            fontweight="bold",
        )
    ax1.annotate(
        "1.69× speedup",
        xy=(1, 57.70),
        xytext=(0.35, 65.5),
        ha="center",
        color=COLOR_GREEN,
        fontsize=10.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#064e3b", edgecolor=COLOR_GREEN, linewidth=1.0),
    )

    # Panel 2: TTFT Percentiles (ms)
    ax2 = axes[1]
    _style_axis(ax2)
    x = np.arange(2)
    w = 0.34
    static_ttft = [11664.8, 19498.4]
    cb_ttft = [2121.3, 8172.9]
    b_s = ax2.bar(x - w / 2, static_ttft, width=w, label="Static", color=COLOR_CYAN, edgecolor="#0f172a")
    b_c = ax2.bar(x + w / 2, cb_ttft, width=w, label="Continuous", color=COLOR_GREEN, edgecolor="#0f172a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["p50 TTFT", "p95 TTFT"], color=TEXT_COLOR)
    ax2.set_title("Time to First Token (Lower is Better)", color=TEXT_COLOR, fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_ylabel("Latency (ms)", color=TEXT_COLOR, fontsize=10.5)
    ax2.set_ylim(0, 23500)
    for bar in list(b_s) + list(b_c):
        val = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 380,
            f"{val:,.1f}",
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontsize=9.2,
            fontweight="bold",
        )
    ax2.legend(loc="upper left", facecolor=BG_AX, edgecolor="#475569", labelcolor=TEXT_COLOR, fontsize=9.5)
    ax2.text(
        0.5,
        0.74,
        "5.50× lower p50 TTFT",
        transform=ax2.transAxes,
        ha="center",
        color=COLOR_GREEN,
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#064e3b", edgecolor=COLOR_GREEN, linewidth=1.0),
    )

    # Panel 3: Wasted Decode Slots
    ax3 = axes[2]
    _style_axis(ax3)
    wasted_vals = [1408, 0]
    bars3 = ax3.bar(labels, wasted_vals, width=0.52, color=[COLOR_ROSE, COLOR_GREEN], edgecolor="#0f172a", linewidth=1.2)
    ax3.set_title("Wasted Decode Slots (Padding)", color=TEXT_COLOR, fontsize=11.5, fontweight="bold", pad=12)
    ax3.set_ylabel("Padded Slot Count", color=TEXT_COLOR, fontsize=10.5)
    ax3.set_ylim(0, 1720)
    for idx, (bar, val) in enumerate(zip(bars3, wasted_vals)):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 40,
            f"{val:,}",
            ha="center",
            va="bottom",
            color=COLOR_ROSE if idx == 0 else COLOR_GREEN,
            fontsize=11,
            fontweight="bold",
        )
    ax3.text(
        0.69,
        0.54,
        "Immediate slot release\non EOS / max_new_tokens\n(0 padding bubbles)",
        transform=ax3.transAxes,
        ha="center",
        color=TEXT_COLOR,
        fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=COLOR_GREEN, linewidth=1.0),
    )

    out_path = ASSETS_DIR / "continuous_vs_static_t4.png"
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def generate_batch_scaling_knee_chart() -> Path:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, 5.8), facecolor=BG_FIG)
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.06, right=0.97, wspace=0.22)

    fig.suptitle(
        "Speculative Decoding Batch Scaling & Compute-Bound Crossover (K=5, ctx=256, Tesla T4)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "Target: Qwen2.5-7B-Instruct (4-bit NF4)  |  Draft: Qwen2.5-0.5B-Instruct (FP16)  |  INT8 Paged KV Cache",
        ha="center",
        color=MUTED_TEXT,
        fontsize=10.5,
    )

    batches = [1, 2, 4, 8, 16]
    x = np.arange(len(batches))

    t_tgt_1 = [52.18, 58.71, 83.83, 88.64, 95.60]
    t_tgt_k1 = [84.75, 89.98, 99.87, 128.73, 224.77]
    t_dft_1 = [29.81, 29.50, 43.11, 29.70, 30.07]

    # Left panel: Forward-step latencies
    _style_axis(ax_l)
    ax_l.plot(x, t_tgt_k1, marker="o", linewidth=2.4, markersize=7, color=COLOR_AMBER, label="T_tgt(K+1) — 6-token verify")
    ax_l.plot(x, t_tgt_1, marker="s", linewidth=2.4, markersize=7, color=COLOR_CYAN, label="T_tgt(1) — baseline decode")
    ax_l.plot(x, t_dft_1, marker="^", linewidth=2.4, markersize=7, color=COLOR_VIOLET, label="T_dft(1) — 0.5B eager draft")

    for xi, v1, vk, vd in zip(x, t_tgt_1, t_tgt_k1, t_dft_1):
        ax_l.text(xi, vk + 7.0, f"{vk:.1f}", ha="center", va="bottom", color=COLOR_AMBER, fontsize=8.8, fontweight="bold")
        ax_l.text(xi, v1 - 10.5 if xi < 4 else v1 + 6.5, f"{v1:.1f}", ha="center", va="bottom" if xi == 4 else "top", color=COLOR_CYAN, fontsize=8.8, fontweight="bold")
        ax_l.text(xi, vd - 8.5 if xi != 2 else vd + 6.0, f"{vd:.1f}", ha="center", va="bottom" if xi == 2 else "top", color=COLOR_VIOLET, fontsize=8.8, fontweight="bold")

    ax_l.annotate(
        "CPU launch-bound flat draft\n(~29.8 ms across B=1..16)",
        xy=(3, 29.70),
        xytext=(1.55, 148.0),
        ha="center",
        color=COLOR_VIOLET,
        fontsize=9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_VIOLET, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#1e1b4b", edgecolor=COLOR_VIOLET, lw=0.9),
    )
    ax_l.annotate(
        "T4 SM 7.5 compute-bound\nverification knee (96 tokens)",
        xy=(4, 224.77),
        xytext=(2.35, 205.0),
        ha="center",
        color=COLOR_AMBER,
        fontsize=9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_AMBER, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#451a03", edgecolor=COLOR_AMBER, lw=0.9),
    )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([str(b) for b in batches], color=TEXT_COLOR)
    ax_l.set_xlabel("Batch Size", color=TEXT_COLOR, fontsize=10.5)
    ax_l.set_ylabel("Forward-Step Latency (ms)", color=TEXT_COLOR, fontsize=10.5)
    ax_l.set_title("Per-Step Kernel Latency Scaling", color=TEXT_COLOR, fontsize=11.5, fontweight="bold", pad=10)
    ax_l.set_ylim(0, 260)
    ax_l.legend(loc="upper left", facecolor=BG_AX, edgecolor="#475569", labelcolor=TEXT_COLOR, fontsize=9)

    # Right panel: Empirical vs Modeled CUDA-Graph Speedup
    _style_axis(ax_r)
    hi_alpha = [0.59, 0.66, 0.71, 0.85, 0.68]
    lo_alpha = [0.28, 0.31, 0.34, 0.41, 0.32]

    # Modeled CUDA-Graph draft (T_dft = 5 ms, alpha=0.653, K=5)
    alpha = 0.653
    k = 5
    e_hi = (1.0 - alpha ** (k + 1)) / (1.0 - alpha)
    cuda_graph_proj = [round((e_hi * t1) / (k * 5.0 + tk), 2) for t1, tk in zip(t_tgt_1, t_tgt_k1)]

    ax_r.axhline(1.0, color="#cbd5e1", linestyle="--", linewidth=1.5, label="1.00× break-even threshold")
    ax_r.plot(x, cuda_graph_proj, marker="D", linestyle="--", linewidth=2.3, markersize=7, color=COLOR_GREEN, label="Modeled CUDA-Graph draft (T_dft=5 ms, α=0.653)")
    ax_r.plot(x, hi_alpha, marker="o", linewidth=2.4, markersize=7, color=COLOR_CYAN, label="Empirical Hi-α (0.653, eager draft)")
    ax_r.plot(x, lo_alpha, marker="s", linewidth=2.4, markersize=7, color=COLOR_ROSE, label="Empirical Lo-α (0.215, eager draft)")

    for xi, cg, hi, lo in zip(x, cuda_graph_proj, hi_alpha, lo_alpha):
        ax_r.text(xi, cg + 0.055, f"{cg:.2f}×", ha="center", va="bottom", color=COLOR_GREEN, fontsize=9, fontweight="bold")
        ax_r.text(xi, hi + 0.05, f"{hi:.2f}×", ha="center", va="bottom", color=COLOR_CYAN, fontsize=9, fontweight="bold")
        ax_r.text(xi, lo - 0.06, f"{lo:.2f}×", ha="center", va="top", color=COLOR_ROSE, fontsize=9, fontweight="bold")

    ax_r.annotate(
        "Compute-bound crossover\napproaches 1.0× at B=16",
        xy=(4, cuda_graph_proj[-1]),
        xytext=(2.35, 1.18),
        ha="center",
        color=COLOR_GREEN,
        fontsize=8.8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_GREEN, lw=1.1),
    )

    ax_r.set_xticks(x)
    ax_r.set_xticklabels([str(b) for b in batches], color=TEXT_COLOR)
    ax_r.set_xlabel("Batch Size", color=TEXT_COLOR, fontsize=10.5)
    ax_r.set_ylabel("Speedup vs. Target-Only (K=0)", color=TEXT_COLOR, fontsize=10.5)
    ax_r.set_title("Speculative Speedup vs. Break-Even", color=TEXT_COLOR, fontsize=11.5, fontweight="bold", pad=10)
    ax_r.set_ylim(0.0, 2.55)
    ax_r.legend(loc="upper left", facecolor=BG_AX, edgecolor="#475569", labelcolor=TEXT_COLOR, fontsize=8.5)

    out_path = ASSETS_DIR / "batch_scaling_knee_t4.png"
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def generate_speculative_regimes_chart() -> Path:
    fig, ax = plt.subplots(figsize=(12.2, 5.8), facecolor=BG_FIG)
    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.08, right=0.96)
    _style_axis(ax)

    fig.suptitle(
        "Speculative Decoding Regimes — Qwen2.5-7B (4-bit NF4) + 0.5B (FP16) on Tesla T4",
        color=TEXT_COLOR,
        fontsize=13.8,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.88,
        "Dual-Model Peak VRAM: 6,689–6,708 MB  |  INT8 KV Pools: 113.75 MB (target) + 24.75 MB (draft)",
        ha="center",
        color=MUTED_TEXT,
        fontsize=10.2,
    )

    regimes = [
        "Greedy Chat-Templated\nCode (α = 0.785)",
        "Sampled Code\nBench 2A (α = 0.653)",
        "High-Entropy Failure\nMode (α = 0.215)",
    ]
    baseline_tps = [15.13, 16.43, 18.08]
    spec_tps = [18.57, 14.78, 7.74]
    speedups = [1.23, 0.90, 0.43]
    spec_colors = [COLOR_GREEN, COLOR_AMBER, COLOR_ROSE]

    x = np.arange(len(regimes))
    w = 0.34
    b_base = ax.bar(x - w / 2, baseline_tps, width=w, label="Target Baseline (K=0)", color=COLOR_CYAN, edgecolor="#0f172a")
    b_spec = ax.bar(x + w / 2, spec_tps, width=w, label="Speculative Decode (K=5)", color=spec_colors, edgecolor="#0f172a")

    for bar, val in zip(b_base, baseline_tps):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.4,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            color=COLOR_CYAN,
            fontsize=10,
            fontweight="bold",
        )
    for bar, val, spd, col in zip(b_spec, spec_tps, speedups, spec_colors):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.4,
            f"{val:.2f}\n({spd:.2f}×)",
            ha="center",
            va="bottom",
            color=col,
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, color=TEXT_COLOR, fontsize=10.5)
    ax.set_ylabel("Generation Throughput (tok/s)", color=TEXT_COLOR, fontsize=11)
    ax.set_ylim(0, 28.5)
    ax.legend(loc="upper left", facecolor=BG_AX, edgecolor="#475569", labelcolor=TEXT_COLOR, fontsize=9.8)

    # Inset callout for INT8 PagedAttention Hook vs Raw HF DynamicCache
    ax.text(
        0.985,
        0.96,
        "Single-Step Decode Overhead (T4, Qwen2.5-7B NF4)\n"
        "• Custom Triton INT8 PagedAttention Hook:  30.81 ms\n"
        "• Raw HuggingFace DynamicCache (eager):  47.91 ms\n"
        "→ 1.56× faster eager decode via zero dynamic KV reallocation",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=TEXT_COLOR,
        fontsize=9.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor=COLOR_CYAN, linewidth=1.2),
    )

    out_path = ASSETS_DIR / "speculative_regimes_t4.png"
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def generate_cudagraph_speedup_chart() -> Path:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 6.0), facecolor=BG_FIG)
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.06, right=0.97, wspace=0.22)

    fig.suptitle(
        "Phase 5: CUDA Graph Draft Capture Eliminates CPU Launch Overhead (Tesla T4, SM 7.5)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "Target: Qwen2.5-7B-Instruct (4-bit NF4)  |  Draft: Qwen2.5-0.5B-Instruct (FP16)  |  VRAM Delta: +0.01 MB (6,839.06 → 6,839.07 MB)",
        ha="center",
        color=MUTED_TEXT,
        fontsize=10.2,
    )

    # Left Panel: Bench 5A — Draft Kernel Launch Latency T_dft(1)
    _style_axis(ax_l)
    batches = [1, 2, 4, 8, 16]
    x_l = np.arange(len(batches))
    w_l = 0.36
    eager_ms = [28.055, 27.836, 37.196, 28.290, 28.297]
    cg_ms = [8.017, 7.863, 7.990, 8.502, 9.368]
    speedups_5a = [3.50, 3.54, 4.66, 3.33, 3.02]

    b_e = ax_l.bar(x_l - w_l / 2, eager_ms, width=w_l, label="Eager T_dft(1)", color=COLOR_CYAN, edgecolor="#0f172a")
    b_c = ax_l.bar(x_l + w_l / 2, cg_ms, width=w_l, label="CUDA Graph T_dft(1)", color=COLOR_GREEN, edgecolor="#0f172a")

    for xi, be, bc, ve, vc, spd in zip(x_l, b_e, b_c, eager_ms, cg_ms, speedups_5a):
        ax_l.text(
            be.get_x() + be.get_width() / 2.0,
            ve + 0.7,
            f"{ve:.3f}",
            ha="center",
            va="bottom",
            color=COLOR_CYAN,
            fontsize=8.2,
            fontweight="bold",
        )
        ax_l.text(
            bc.get_x() + bc.get_width() / 2.0,
            vc + 0.7,
            f"{vc:.3f}",
            ha="center",
            va="bottom",
            color=COLOR_GREEN,
            fontsize=8.2,
            fontweight="bold",
        )
        ax_l.text(
            xi,
            ve + 3.6,
            f"{spd:.2f}×",
            ha="center",
            va="bottom",
            color=COLOR_GREEN,
            fontsize=8.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#064e3b", edgecolor=COLOR_GREEN, linewidth=0.8),
        )

    ax_l.set_xticks(x_l)
    ax_l.set_xticklabels([str(b) for b in batches], color=TEXT_COLOR)
    ax_l.set_xlabel("Batch Size", color=TEXT_COLOR, fontsize=10.5)
    ax_l.set_ylabel("Median T_dft(1) Latency (ms)", color=TEXT_COLOR, fontsize=10.5)
    ax_l.set_title("Bench 5A: Draft Launch Latency (ctx=256, 50 repeats)", color=TEXT_COLOR, fontsize=11.3, fontweight="bold", pad=10)
    ax_l.set_ylim(0, 49.5)
    ax_l.legend(loc="upper left", facecolor=BG_AX, edgecolor="#475569", labelcolor=TEXT_COLOR, fontsize=9.2)
    ax_l.text(
        0.98,
        0.96,
        "Bench 5A Peak VRAM: 1,008.63 MB\n3.02×–4.66× faster draft dispatch",
        transform=ax_l.transAxes,
        ha="right",
        va="top",
        color=TEXT_COLOR,
        fontsize=8.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=COLOR_GREEN, linewidth=1.0),
    )

    # Right Panel: Bench 5B — End-to-End Speculative Decoding (K=5, max_new_tokens=128)
    _style_axis(ax_r)
    regimes = ["Code\n(α = 0.653)", "High-Entropy\n(α = 0.215)"]
    x_r = np.arange(len(regimes))
    w_r = 0.24

    tps_base = [15.82, 16.46]
    tps_eager = [14.73, 8.17]
    tps_cg = [25.67, 14.59]
    spd_eager = [0.93, 0.50]
    spd_cg = [1.62, 0.89]

    r_b = ax_r.bar(x_r - w_r, tps_base, width=w_r, label="Baseline (K=0)", color=COLOR_CYAN, edgecolor="#0f172a")
    r_e = ax_r.bar(x_r, tps_eager, width=w_r, label="Eager Draft (K=5)", color=COLOR_AMBER, edgecolor="#0f172a")
    r_c = ax_r.bar(x_r + w_r, tps_cg, width=w_r, label="CUDA Graph Draft (K=5)", color=COLOR_GREEN, edgecolor="#0f172a")

    for bar, val in zip(r_b, tps_base):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.5,
            f"{val:.2f}\n(1.00×)",
            ha="center",
            va="bottom",
            color=COLOR_CYAN,
            fontsize=8.9,
            fontweight="bold",
        )
    for bar, val, spd in zip(r_e, tps_eager, spd_eager):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.5,
            f"{val:.2f}\n({spd:.2f}×)",
            ha="center",
            va="bottom",
            color=COLOR_AMBER,
            fontsize=8.9,
            fontweight="bold",
        )
    for idx, (bar, val, spd) in enumerate(zip(r_c, tps_cg, spd_cg)):
        label_str = f"{val:.2f}\n({spd:.2f}×)"
        ax_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.5,
            label_str,
            ha="center",
            va="bottom",
            color=COLOR_GREEN,
            fontsize=9.1 if idx == 0 else 8.9,
            fontweight="bold",
        )

    ax_r.set_xticks(x_r)
    ax_r.set_xticklabels(regimes, color=TEXT_COLOR, fontsize=10.5)
    ax_r.set_ylabel("Generation Throughput (tok/s)", color=TEXT_COLOR, fontsize=10.5)
    ax_r.set_title("Bench 5B: End-to-End Throughput (K=5, 128 tokens)", color=TEXT_COLOR, fontsize=11.3, fontweight="bold", pad=10)
    ax_r.set_ylim(0, 34.5)
    ax_r.legend(loc="upper left", facecolor=BG_AX, edgecolor="#475569", labelcolor=TEXT_COLOR, fontsize=9.0)
    ax_r.text(
        0.98,
        0.96,
        "Code CUDA Graph: 25.67 tok/s (38.96 ms TPOT)\n"
        "0.93× Eager → 1.62× CUDA Graph speedup\n"
        "Identical α preserved | +0.01 MB VRAM overhead",
        transform=ax_r.transAxes,
        ha="right",
        va="top",
        color=TEXT_COLOR,
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=COLOR_GREEN, linewidth=1.0),
    )

    out_path = ASSETS_DIR / "cudagraph_speedup_t4.png"
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        generate_continuous_vs_static_chart(),
        generate_batch_scaling_knee_chart(),
        generate_speculative_regimes_chart(),
        generate_cudagraph_speedup_chart(),
    ]
    for path in paths:
        size_kb = path.stat().st_size / 1024.0
        print(f"Generated {path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
