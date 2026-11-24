from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Paths & Experiment Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(r"D:\Coding\advanced_comfyui\WK03")
OUT_DIR = BASE_DIR / "outputs" / "week03_autograd"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260916
GRID_RES = 64        # 64 x 64 = 4,096 samples
HIDDEN_DIM = 64
STEPS = 800
LR = 1e-2


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tensor_to_numpy_f32(t: torch.Tensor) -> np.ndarray:
    """Safe conversion for bfloat16/fp16 CUDA tensors -> CPU float32 numpy."""
    return t.detach().cpu().float().numpy()


# ---------------------------------------------------------------------------
# Target 2D Function: MattBook Pro 16 Thermal-CNC Surface Deformation
# ---------------------------------------------------------------------------
def build_surface_dataset(
    res: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    xs = torch.linspace(-1.0, 1.0, res, device=device, dtype=dtype)
    ys = torch.linspace(-1.0, 1.0, res, device=device, dtype=dtype)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")

    z = (
        torch.sin(torch.pi * grid_x) * torch.cos(torch.pi * grid_y)
        + 0.35 * (grid_x**2 - grid_y**2)
        + 0.25 * torch.tanh(6.0 * (grid_x + 0.4 * grid_y))
    )

    coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)
    targets = z.reshape(-1, 1)
    return (
        coords,
        targets,
        tensor_to_numpy_f32(grid_x),
        tensor_to_numpy_f32(grid_y),
    )


class SurfaceMLP(nn.Module):
    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Experiment A: Healthy Loop (Step 1 Probe: backward() vs optimizer.step())
# ---------------------------------------------------------------------------
def run_healthy_training(
    coords: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    set_seed(SEED)
    model = SurfaceMLP(HIDDEN_DIM).to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    losses: list[float] = []
    grad_norms: list[float] = []
    step_audit: dict[str, Any] = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync_cuda(device)
    t0 = time.perf_counter()

    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        preds = model(coords)
        loss = criterion(preds, targets)

        if step == 1:
            w_before = model.net[0].weight.detach().clone()
            loss_grad_fn = type(loss.grad_fn).__name__ if loss.grad_fn else "None"

        loss.backward()

        if step == 1:
            w_after_backward = model.net[0].weight.detach().clone()
            grad_sample = model.net[0].weight.grad
            diff_after_backward = float(
                (w_after_backward - w_before).abs().max().item()
            )
            grad_max_step1 = (
                float(grad_sample.abs().max().item())
                if grad_sample is not None
                else 0.0
            )

        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += float(p.grad.detach().float().norm(2).item() ** 2)
        grad_norms.append(total_norm**0.5)

        optimizer.step()

        if step == 1:
            w_after_step = model.net[0].weight.detach().clone()
            diff_after_step = float((w_after_step - w_before).abs().max().item())
            step_audit = {
                "loss_grad_fn": loss_grad_fn,
                "weight_delta_after_backward": diff_after_backward,
                "weight_grad_max_after_backward": grad_max_step1,
                "weight_delta_after_optimizer_step": diff_after_step,
            }

        losses.append(float(loss.detach().float().item()))

    sync_cuda(device)
    elapsed_sec = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    with torch.no_grad():
        final_preds = model(coords)

    return {
        "losses": losses,
        "grad_norms": grad_norms,
        "final_preds": final_preds,
        "elapsed_sec": elapsed_sec,
        "peak_vram_mb": peak_vram_mb,
        "step_audit": step_audit,
    }


# ---------------------------------------------------------------------------
# Experiment B: Intentionally Severed Computation Graphs (2 Modes)
# ---------------------------------------------------------------------------
def run_broken_graph_demos(
    coords: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    criterion = nn.MSELoss()

    # Mode A: Loud crash via .detach()
    set_seed(SEED)
    model_detach = SurfaceMLP(HIDDEN_DIM).to(device=device, dtype=dtype)
    preds_detached = model_detach(coords)
    loss_detached = criterion(preds_detached, targets)
    explicit_error = ""
    try:
        loss_detached.backward()
    except RuntimeError as exc:
        explicit_error = str(exc)

    # Mode B: Silent killer via .item() scalar leaf re-wrap
    set_seed(SEED)
    model_silent = SurfaceMLP(HIDDEN_DIM).to(device=device, dtype=dtype)
    optimizer_silent = torch.optim.AdamW(model_silent.parameters(), lr=LR)
    silent_losses: list[float] = []
    w_init = model_silent.net[0].weight.detach().clone()

    for _ in range(50):
        optimizer_silent.zero_grad(set_to_none=True)
        preds = model_silent(coords)
        raw_loss = criterion(preds, targets)
        broken_loss = torch.tensor(
            raw_loss.item(), device=device, dtype=dtype, requires_grad=True
        )
        broken_loss.backward()
        optimizer_silent.step()
        silent_losses.append(float(raw_loss.detach().float().item()))

    w_end = model_silent.net[0].weight.detach().clone()
    param_grad = model_silent.net[0].weight.grad
    silent_weight_delta = float((w_end - w_init).abs().max().item())

    return {
        "explicit_detach_grad_fn": str(loss_detached.grad_fn),
        "explicit_runtime_error": explicit_error,
        "silent_param_grad_is_none": param_grad is None,
        "silent_weight_delta_after_50_steps": silent_weight_delta,
        "silent_losses_first_last": [silent_losses[0], silent_losses[-1]],
        "silent_losses": silent_losses,
    }


# ---------------------------------------------------------------------------
# Red-Black Hardcore Tech Engineering Charts (#07080B + #DC2626)
# ---------------------------------------------------------------------------
def save_charts(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    targets: torch.Tensor,
    healthy: dict[str, Any],
    broken: dict[str, Any],
) -> list[str]:
    plt.rcParams.update(
        {
            "figure.facecolor": "#07080B",
            "axes.facecolor": "#0D0F14",
            "axes.edgecolor": "#7F1D1D",
            "axes.linewidth": 1.2,
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#F8FAFC",
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
            "grid.color": "#2A1215",
            "font.family": "DejaVu Sans",
        }
    )

    saved_files: list[str] = []

    # Chart 1: Thermal-CNC Contour Comparison (Inferno Darkroom Style)
    gt_2d = tensor_to_numpy_f32(targets).reshape(GRID_RES, GRID_RES)
    pred_2d = tensor_to_numpy_f32(healthy["final_preds"]).reshape(GRID_RES, GRID_RES)
    err_2d = np.abs(gt_2d - pred_2d)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=180)
    im0 = axes[0].contourf(grid_x, grid_y, gt_2d, levels=28, cmap="inferno")
    axes[0].set_title("GROUND TRUTH // THERMAL CONTOUR", fontsize=11, fontweight="bold", color="#F8FAFC")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].contourf(grid_x, grid_y, pred_2d, levels=28, cmap="inferno")
    axes[1].set_title("MLP RECONSTRUCTION // 800 STEPS", fontsize=11, fontweight="bold", color="#22C55E")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].contourf(grid_x, grid_y, err_2d, levels=28, cmap="hot")
    axes[2].set_title(
        f"RESIDUAL DELTA // MAX={err_2d.max():.4f}", fontsize=11, fontweight="bold", color="#EF4444"
    )
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_xlabel("CHASSIS X (NORM)")
        ax.set_ylabel("CHASSIS Y (NORM)")

    fig.tight_layout()
    p1 = OUT_DIR / "week03_surface_comparison.png"
    fig.savefig(p1, facecolor="#07080B")
    plt.close(fig)
    saved_files.append(str(p1))

    # Chart 2: Severed Flatline (Crimson #EF4444) vs Live Graph Convergence
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=180)
    steps_healthy = np.arange(1, len(healthy["losses"]) + 1)
    steps_silent = np.arange(1, len(broken["silent_losses"]) + 1)

    axes[0].plot(
        steps_silent,
        broken["silent_losses"],
        color="#EF4444",
        linewidth=2.8,
        linestyle="-",
        label="SEVERED GRAPH (.item() leaf, grad=None)",
    )
    axes[0].plot(
        steps_healthy[:50],
        healthy["losses"][:50],
        color="#22C55E",
        linewidth=2.4,
        linestyle="--",
        label="LIVE GRAPH (grad_fn active)",
    )
    axes[0].set_title("FIRST 50 STEPS // SILENT FAILURE VS LIVE GRAPH", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("TRAINING STEP")
    axes[0].set_ylabel("MSE LOSS")
    axes[0].grid(True, alpha=0.8)
    axes[0].legend(facecolor="#07080B", edgecolor="#DC2626", fontsize=9)

    axes[1].semilogy(
        steps_healthy, healthy["losses"], color="#F8FAFC", linewidth=2.2, label="MSE LOSS (LOG)"
    )
    ax2 = axes[1].twinx()
    ax2.plot(
        steps_healthy,
        healthy["grad_norms"],
        color="#EF4444",
        linewidth=1.6,
        alpha=0.85,
        label="L2 GRAD NORM",
    )
    ax2.set_ylabel("L2 GRADIENT NORM", color="#EF4444", fontweight="bold")
    ax2.tick_params(axis="y", colors="#EF4444")
    ax2.spines["top"].set_color("#7F1D1D")
    ax2.spines["right"].set_color("#EF4444")
    axes[1].set_title("800-STEP CONVERGENCE // LOSS & GRADIENT TELEMETRY", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("TRAINING STEP")
    axes[1].set_ylabel("MSE LOSS (LOG)", color="#F8FAFC", fontweight="bold")
    axes[1].grid(True, alpha=0.8)

    fig.tight_layout()
    p2 = OUT_DIR / "week03_loss_and_broken_graph.png"
    fig.savefig(p2, facecolor="#07080B")
    plt.close(fig)
    saved_files.append(str(p2))

    return saved_files


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print("=" * 72)
    print("PRODUCT VISUAL LAB // WEEK 03 AUTOGRAD DIAGNOSTICS")
    print(f"Device: {device} | Dtype: {dtype} | Torch: {torch.__version__}")
    print("=" * 72)

    coords, targets, grid_x, grid_y = build_surface_dataset(GRID_RES, device, dtype)

    healthy = run_healthy_training(coords, targets, device, dtype)
    broken = run_broken_graph_demos(coords, targets, device, dtype)
    chart_paths = save_charts(grid_x, grid_y, targets, healthy, broken)

    audit = healthy["step_audit"]
    print("\n[Audit 1] backward() vs optimizer.step() on Step 1:")
    print(f"  loss.grad_fn                        : {audit['loss_grad_fn']}")
    print(f"  max|w_after_backward - w_before|    : {audit['weight_delta_after_backward']:.6f}")
    print(f"  max|net[0].weight.grad|             : {audit['weight_grad_max_after_backward']:.6f}")
    print(f"  max|w_after_step - w_before|        : {audit['weight_delta_after_optimizer_step']:.6f}")

    print("\n[Audit 2] Intentionally Broken Computation Graphs:")
    print(f"  Mode A (.detach()) grad_fn          : {broken['explicit_detach_grad_fn']}")
    print(f"  Mode A RuntimeError                 : {broken['explicit_runtime_error']}")
    print(f"  Mode B (.item() leaf) .grad is None : {broken['silent_param_grad_is_none']}")
    print(f"  Mode B weight delta (50 steps)      : {broken['silent_weight_delta_after_50_steps']:.6f}")

    print("\n[Audit 3] Healthy Run Summary:")
    print(f"  Initial -> Final MSE                : {healthy['losses'][0]:.6f} -> {healthy['losses'][-1]:.6f}")
    print(f"  Elapsed (sec)                       : {healthy['elapsed_sec']:.4f}")
    print(f"  Peak CUDA VRAM (MB)                 : {healthy['peak_vram_mb']:.2f}")

    manifest = {
        "project": "Product Visual Lab - MattBook Pro 16",
        "week": "03",
        "topic": "Autograd & Minimal Training Loop",
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "dtype": str(dtype),
        },
        "hyperparameters": {
            "grid_res": GRID_RES,
            "num_samples": GRID_RES * GRID_RES,
            "hidden_dim": HIDDEN_DIM,
            "steps": STEPS,
            "lr": LR,
            "seed": SEED,
        },
        "step_audit": audit,
        "broken_graph_demos": {
            "explicit_detach_grad_fn": broken["explicit_detach_grad_fn"],
            "explicit_runtime_error": broken["explicit_runtime_error"],
            "silent_param_grad_is_none": broken["silent_param_grad_is_none"],
            "silent_weight_delta_after_50_steps": broken["silent_weight_delta_after_50_steps"],
            "silent_losses_first_last": broken["silent_losses_first_last"],
        },
        "healthy_metrics": {
            "initial_mse": healthy["losses"][0],
            "final_mse": healthy["losses"][-1],
            "elapsed_sec": healthy["elapsed_sec"],
            "peak_vram_mb": healthy["peak_vram_mb"],
        },
        "artifacts": chart_paths,
    }

    manifest_path = OUT_DIR / "week03_autograd_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()