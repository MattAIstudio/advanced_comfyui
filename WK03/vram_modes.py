from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


BASE_DIR = Path(r"D:\ComfyUI")
OUT_DIR = BASE_DIR / "outputs" / "week03_autograd"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class DeepFeatureBlock(nn.Module):
    """Simulates a deep residual UNet/DiT activation stack for VRAM benchmarking."""

    def __init__(self, channels: int = 128, depth: int = 12) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers.extend(
                [
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                    nn.GroupNorm(8, channels),
                    nn.SiLU(),
                    nn.Dropout2d(p=0.1),
                ]
            )
        self.stack = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stack(x)


def measure_mode(
    mode_name: str,
    model: nn.Module,
    x: torch.Tensor,
    use_eval: bool,
    ctx_manager: Any,
    device: torch.device,
) -> dict[str, Any]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    if use_eval:
        model.eval()
    else:
        model.train()

    t0 = time.perf_counter()
    with ctx_manager():
        out = model(x)
        has_grad_fn = out.grad_fn is not None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    sample_mean = float(out.detach().cpu().float().numpy().mean())
    del out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "mode": mode_name,
        "has_grad_fn": has_grad_fn,
        "peak_vram_mb": round(peak_mb, 2),
        "elapsed_ms": round(elapsed_ms, 2),
        "sample_mean": round(sample_mean, 6),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    model = DeepFeatureBlock(channels=128, depth=12).to(device=device, dtype=dtype)
    x = torch.randn(8, 128, 256, 256, device=device, dtype=dtype)

    with torch.no_grad():
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    class NullCtx:
        def __enter__(self) -> None:
            return None
        def __exit__(self, *args: Any) -> None:
            return None

    results = [
        measure_mode("1. model.train() [Grad ON]", model, x, False, NullCtx, device),
        measure_mode("2. model.eval() ONLY [TRAP: Grad ON]", model, x, True, NullCtx, device),
        measure_mode("3. eval() + torch.no_grad()", model, x, True, torch.no_grad, device),
        measure_mode("4. eval() + torch.inference_mode()", model, x, True, torch.inference_mode, device),
    ]

    print("=" * 76)
    print(f"VRAM MODE BENCHMARK // Device: {device} | Dtype: {dtype}")
    print("=" * 76)
    for r in results:
        print(
            f"{r['mode']:<38} | grad_fn={str(r['has_grad_fn']):<5} | "
            f"Peak VRAM={r['peak_vram_mb']:>8.2f} MB | Time={r['elapsed_ms']:>7.2f} ms"
        )

    # Red-Black Hardcore Tech Bar Chart
    plt.rcParams.update(
        {
            "figure.facecolor": "#07080B",
            "axes.facecolor": "#0D0F14",
            "axes.edgecolor": "#7F1D1D",
            "axes.linewidth": 1.2,
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#F8FAFC",
            "xtick.color": "#E2E8F0",
            "ytick.color": "#94A3B8",
        }
    )
    labels = [
        "train()\n(GRAD ON)",
        "eval() ONLY\n(TRAP: GRAD ON)",
        "eval() +\nno_grad()",
        "eval() +\ninference_mode()",
    ]
    vrams = [r["peak_vram_mb"] for r in results]
    colors = ["#7F1D1D", "#EF4444", "#475569", "#22C55E"]
    edge_colors = ["#EF4444", "#FCA5A5", "#94A3B8", "#86EFAC"]

    fig, ax = plt.subplots(figsize=(10.8, 5.4), dpi=180)
    bars = ax.bar(
        labels, vrams, color=colors, width=0.52, edgecolor=edge_colors, linewidth=1.6
    )
    ax.set_ylabel("PEAK ALLOCATED CUDA VRAM (MB)", fontweight="bold")
    ax.set_title(
        "VRAM AUDIT // WHY model.eval() ALONE STILL HOARDS ACTIVATION MEMORY",
        fontsize=12.5,
        fontweight="bold",
        color="#F8FAFC",
        pad=14,
    )
    ax.grid(axis="y", color="#2A1215", linestyle="--", alpha=0.85)

    for bar, val in zip(bars, vrams):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(vrams) * 0.025,
            f"{val:.1f} MB",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#F8FAFC",
        )

    fig.tight_layout()
    chart_path = OUT_DIR / "week03_vram_modes.png"
    fig.savefig(chart_path, facecolor="#07080B")
    plt.close(fig)

    manifest_path = OUT_DIR / "week03_vram_manifest.json"
    manifest_path.write_text(
        json.dumps({"results": results, "chart": str(chart_path)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved VRAM chart -> {chart_path}")
    print(f"Saved VRAM manifest -> {manifest_path}")


if __name__ == "__main__":
    main()