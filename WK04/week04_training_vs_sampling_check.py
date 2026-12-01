import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

COMFY_ROOT = Path(r"D:\Coding\advanced_comfyui\WK04")
INPUT_IMAGE = COMFY_ROOT / "input" / "product_laptop.png"
OUTPUT_DIR = COMFY_ROOT / "outputs" / "week04"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REVERSE_MANIFEST = OUTPUT_DIR / "week04_reverse_manifest.json"
DIRECTION_PNG = OUTPUT_DIR / "week04_train_vs_sample.png"

BG_DARK, PANEL_DARK, RED_ACCENT, CYAN_ACCENT, TEXT_LIGHT, TEXT_MUTED = "#07080B", "#0D0F14", "#EF4444", "#38BDF8", "#F4F4F5", "#9CA3AF"


class TinyEpsPredictor(nn.Module):
    def __init__(self, channels: int = 3, hidden: int = 32) -> None:
        super().__init__()
        self.time_embed = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.net_in = nn.Conv2d(channels, hidden, kernel_size=3, padding=1)
        self.net_mid = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.net_out = nn.Conv2d(hidden, channels, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t_norm.view(-1, 1)).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(self.net_in(x_t) + t_emb)
        h = F.silu(self.net_mid(h) + t_emb)
        return self.net_out(h)


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if not INPUT_IMAGE.exists():
        raise FileNotFoundError(f"Run week04_ddpm_add_noise.py first to create {INPUT_IMAGE}")

    pil_img = Image.open(INPUT_IMAGE).convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    x0_np = np.asarray(pil_img, dtype=np.float32) / 127.5 - 1.0
    x0 = torch.from_numpy(x0_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)

    T = 100
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64, device=device), alphas_cumprod[:-1]])
    posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    model = TinyEpsPredictor().to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    batch_x0 = x0.repeat(16, 1, 1, 1)
    if device.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_rand = torch.randint(0, T, (16,), device=device)
    eps_true = torch.randn_like(batch_x0)
    sqrt_ab = torch.sqrt(alphas_cumprod[t_rand]).to(dtype).view(-1, 1, 1, 1)
    sqrt_omab = torch.sqrt(1.0 - alphas_cumprod[t_rand]).to(dtype).view(-1, 1, 1, 1)
    eps_pred = model(sqrt_ab * batch_x0 + sqrt_omab * eps_true, t_rand.to(dtype) / float(T))
    loss = F.mse_loss(eps_pred, eps_true)
    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    if device.type == "cuda": torch.cuda.synchronize()
    train_step_ms = (time.perf_counter() - t0) * 1000.0

    model.eval()
    if device.type == "cuda": torch.cuda.synchronize()
    t1 = time.perf_counter()
    x = torch.randn_like(x0)
    with torch.no_grad():
        for t in reversed(range(T)):
            t_tensor = torch.tensor([float(t) / float(T)], device=device, dtype=dtype)
            pred_eps = model(x, t_tensor)
            a_t, ab_t = alphas[t].to(dtype), alphas_cumprod[t].to(dtype)
            mean = (1.0 / torch.sqrt(a_t)) * (x - ((1.0 - a_t) / torch.sqrt(1.0 - ab_t)) * pred_eps)
            x = mean + torch.sqrt(posterior_var[t]).to(dtype) * torch.randn_like(x) if t > 0 else mean
    if device.type == "cuda": torch.cuda.synchronize()
    reverse_loop_ms = (time.perf_counter() - t1) * 1000.0

    plt.rcParams["font.family"] = "DejaVu Sans Mono"
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=BG_DARK)
    ax.set_facecolor(PANEL_DARK)
    ax.bar(["Training Step\n(Batch=16, Random t, 1 NFE)", f"Reverse Sampling\n(Batch=1, Sequential T={T} NFEs)"], [train_step_ms, reverse_loop_ms], color=[CYAN_ACCENT, RED_ACCENT], width=0.45, edgecolor=TEXT_LIGHT, linewidth=1.0)
    ax.set_title("DDPM DIRECTIONAL ASYMMETRY: PARALLEL TRAINING VS SEQUENTIAL SAMPLING", color=TEXT_LIGHT, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Execution Time (ms)", color=TEXT_MUTED); ax.tick_params(colors=TEXT_LIGHT)
    ax.grid(axis="y", color="#27272A", linestyle="--", linewidth=0.7)
    for sp in ax.spines.values(): sp.set_edgecolor("#3F3F46")
    fig.savefig(DIRECTION_PNG, dpi=180, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)

    out_data = {
        "week": "04", "experiment": "training_vs_sampling_asymmetry", "timesteps_T": T, "train_batch_size": 16,
        "train_loss_mse": round(float(loss.detach().cpu().float().item()), 6),
        "train_step_ms": round(train_step_ms, 3), "reverse_loop_ms": round(reverse_loop_ms, 3),
        "nfe_training": 1, "nfe_sampling": T, "artifact_png": str(DIRECTION_PNG),
    }
    REVERSE_MANIFEST.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[OK] Train 1 step: {train_step_ms:.2f} ms (Loss={out_data['train_loss_mse']}) | Sample {T} steps: {reverse_loop_ms:.2f} ms")


if __name__ == "__main__":
    main()