import json
import math
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

COMFY_ROOT = Path(r"D:\Coding\advanced_comfyui\WK04")
INPUT_DIR = COMFY_ROOT / "input"
OUTPUT_DIR = COMFY_ROOT / "outputs" / "week04"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_IMAGE_PATH = INPUT_DIR / "product_laptop.png"
MANIFEST_PATH = OUTPUT_DIR / "week04_ddpm_manifest.json"
STRIP_PNG_PATH = OUTPUT_DIR / "week04_noise_levels_strip.png"
VARIANCE_PNG_PATH = OUTPUT_DIR / "week04_variance_curve.png"

# 默认重新生成修正后的校准底图，避免读取旧缓存图；若后续改用自定义照片，请设为 False
REBUILD_TEST_IMAGE = True

BG_DARK, PANEL_DARK, RED_ACCENT, RED_BORDER = "#07080B", "#0D0F14", "#EF4444", "#DC2626"
CYAN_ACCENT, GREEN_ACCENT, TEXT_LIGHT, TEXT_MUTED = "#38BDF8", "#22C55E", "#F4F4F5", "#9CA3AF"


def build_product_calibration_card(save_path: Path, size: int = 512) -> Path:
    img = Image.new("RGB", (size, size), (14, 16, 22))
    draw = ImageDraw.Draw(img)

    # 1. 背景校准网格 & 1px 奈奎斯特条纹
    for x in range(0, size, 16):
        color = (38, 42, 54) if x % 64 != 0 else (75, 82, 98)
        draw.line([(x, 0), (x, size)], fill=color, width=1)
    for y in range(0, size, 16):
        color = (38, 42, 54) if y % 64 != 0 else (75, 82, 98)
        draw.line([(0, y), (size, y)], fill=color, width=1)
    for x in range(24, 152, 2):
        draw.line([(x, 24), (x, 88)], fill=(240, 244, 248), width=1)

    font = ImageFont.load_default()
    draw.text((24, 96), "CAL-GRID 1PX // NYQUIST", fill=(239, 68, 68), font=font)
    draw.text((344, 96), "PVL-NB14 REV.A", fill=(56, 189, 248), font=font)

    # 2. 上半部分：C 面俯视图 (Top-Down C-Deck, x=96..416)
    draw.rectangle([96, 122, 416, 368], fill=(42, 46, 56), outline=(210, 214, 222), width=2)
    # 转轴区域 (Hinge)
    draw.rectangle([126, 122, 386, 134], fill=(22, 25, 32), outline=(120, 128, 142), width=1)

    # 键盘区 & 4x10 键帽
    draw.rectangle([116, 144, 396, 248], fill=(24, 27, 34), outline=(120, 128, 142), width=1)
    for row in range(4):
        for col in range(10):
            kx, ky = 126 + col * 26, 154 + row * 22
            draw.rectangle([kx, ky, kx + 21, ky + 16], fill=(15, 17, 22), outline=(90, 96, 110), width=1)

    # 触控板 (居中且与其余元素留出安全间距)
    draw.rectangle([196, 264, 316, 352], fill=(32, 36, 44), outline=(170, 176, 186), width=1)

    # 俯视图左侧壁外沿标记：指明接口位于机身左侧壁
    draw.rectangle([93, 162, 96, 178], fill=(200, 160, 70))
    draw.rectangle([93, 192, 96, 208], fill=(200, 160, 70))
    draw.text((28, 179), "LEFT I/O", fill=(200, 160, 70), font=font)
    draw.line([(80, 185), (91, 185)], fill=(200, 160, 70), width=1)

    # 3. 下半部分：左侧面正视图 (Left Side Profile, 与机身同宽 x=96..416)
    draw.text((96, 380), "LEFT SIDE PROFILE (I/O EDGE)", fill=(156, 163, 175), font=font)
    draw.rectangle([96, 404, 416, 438], fill=(42, 46, 56), outline=(210, 214, 222), width=2)

    # 左侧壁厚度上的两个 USB-C 接口及不重叠丝印
    ports = [
        (132, "USB4-PD 100W", 114),
        (218, "DP-ALT", 218),
    ]
    for px, label, label_x in ports:
        draw.rounded_rectangle([px, 415, px + 34, 427], radius=5, fill=(6, 7, 10), outline=(230, 234, 240), width=2)
        draw.rectangle([px + 7, 420, px + 27, 422], fill=(200, 160, 70))
        draw.text((label_x, 446), label, fill=(244, 244, 245), font=font)

    img.save(save_path)
    return save_path


def make_linear_schedule(
    num_timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    device: torch.device = torch.device("cpu"),
        ) -> dict[str, torch.Tensor]:
    betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float64, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas.float(),
        "alphas": alphas.float(),
        "alphas_cumprod": alphas_cumprod.float(),
        "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod).float(),
        "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod).float(),
    }


def add_noise(
    x0: torch.Tensor,
    t_idx: int,
    noise: torch.Tensor,
    schedule: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, float]:
    alpha_bar_t = schedule["alphas_cumprod"][t_idx]
    sqrt_ab = schedule["sqrt_alphas_cumprod"][t_idx].to(dtype=x0.dtype, device=x0.device)
    sqrt_omab = schedule["sqrt_one_minus_alphas_cumprod"][t_idx].to(dtype=x0.dtype, device=x0.device)
    return sqrt_ab * x0 + sqrt_omab * noise, float(alpha_bar_t.item())


def tensor_to_uint8_hwc(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().float().squeeze(0).permute(1, 2, 0).numpy()
    arr = np.clip((arr + 1.0) * 0.5, 0.0, 1.0)
    return (arr * 255.0).round().astype(np.uint8)


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if REBUILD_TEST_IMAGE or not TEST_IMAGE_PATH.exists():
        build_product_calibration_card(TEST_IMAGE_PATH, size=512)

    pil_img = Image.open(TEST_IMAGE_PATH).convert("RGB").resize((512, 512), Image.Resampling.NEAREST)
    img_np = np.asarray(pil_img, dtype=np.float32) / 127.5 - 1.0
    x0 = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=compute_dtype)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    schedule = make_linear_schedule(num_timesteps=1000, device=device)
    noise = torch.randn(
        x0.shape,
        device=device,
        dtype=torch.float32,
        generator=torch.Generator(device=device).manual_seed(2026),
    ).to(compute_dtype)
    x0_var = float(x0.float().var(unbiased=False).item())

    selected_steps = [0, 50, 150, 350, 650, 999]
    step_records, panel_images = [], []
    for t in selected_steps:
        x_t, alpha_bar = add_noise(x0, t, noise, schedule)
        emp_var = float(x_t.float().var(unbiased=False).item())
        emp_mean = float(x_t.float().mean().item())
        theo_var = alpha_bar * x0_var + (1.0 - alpha_bar) * 1.0
        snr = alpha_bar / max(1.0 - alpha_bar, 1e-8)
        step_records.append({
            "t": t,
            "alpha_bar": round(alpha_bar, 6),
            "sqrt_alpha_bar": round(math.sqrt(alpha_bar), 6),
            "sqrt_one_minus_alpha_bar": round(math.sqrt(1.0 - alpha_bar), 6),
            "empirical_mean": round(emp_mean, 6),
            "empirical_var": round(emp_var, 6),
            "theoretical_var": round(theo_var, 6),
            "var_abs_error": round(abs(emp_var - theo_var), 6),
            "snr_db": round(10.0 * math.log10(max(snr, 1e-8)), 3),
        })
        panel_images.append((t, alpha_bar, emp_var, tensor_to_uint8_hwc(x_t)))

    curve_steps = list(range(0, 1000, 25)) + [999]
    curve_alpha_bar, curve_emp_var, curve_theo_var = [], [], []
    for t in curve_steps:
        x_t, alpha_bar = add_noise(x0, t, noise, schedule)
        curve_alpha_bar.append(round(alpha_bar, 6))
        curve_emp_var.append(round(float(x_t.float().var(unbiased=False).item()), 6))
        curve_theo_var.append(round(alpha_bar * x0_var + (1.0 - alpha_bar), 6))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    plt.rcParams["font.family"] = "DejaVu Sans Mono"
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.8), facecolor=BG_DARK)
    fig.subplots_adjust(hspace=0.28, wspace=0.12, left=0.03, right=0.98, top=0.84, bottom=0.06)
    fig.suptitle(
        "WEEK 04 // DDPM FORWARD ADD_NOISE: 6 TIMESTEPS & 400% MICRO-GRID COLLAPSE",
        color=TEXT_LIGHT,
        fontsize=15,
        fontweight="bold",
        y=0.95,
    )
    for idx, (t, ab, evar, img_u8) in enumerate(panel_images):
        ax_top = axes[0, idx]
        ax_top.imshow(img_u8, interpolation="nearest")
        ax_top.set_title(f"t={t} | alpha_bar={ab:.4f}\nVar={evar:.4f}", color=TEXT_LIGHT, fontsize=10, pad=6)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        for sp in ax_top.spines.values():
            sp.set_edgecolor(RED_ACCENT if t in (150, 650) else "#3F3F46")
            sp.set_linewidth(1.5)

        # 400% 局部放大裁剪框：对准左侧面正视图的第一个 USB-C 接口及 USB4-PD 100W 丝印
        ax_bot = axes[1, idx]
        ax_bot.imshow(img_u8[394:474, 110:190], interpolation="nearest")
        ax_bot.set_xlabel("400% PORT/SILKSCREEN CROP", color=TEXT_MUTED, fontsize=8, labelpad=4)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        for sp in ax_bot.spines.values():
            sp.set_edgecolor(RED_BORDER if t >= 150 else "#3F3F46")
            sp.set_linewidth(1.5)

    fig.savefig(STRIP_PNG_PATH, dpi=180, facecolor=BG_DARK)
    plt.close(fig)

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=BG_DARK)
    fig2.subplots_adjust(wspace=0.24, left=0.07, right=0.96, top=0.84, bottom=0.14)
    fig2.suptitle(
        "DDPM LINEAR SCHEDULE: ALPHA_BAR DECAY VS EMPIRICAL TENSOR VARIANCE",
        color=TEXT_LIGHT,
        fontsize=14,
        fontweight="bold",
        y=0.95,
    )
    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL_DARK)
        ax.tick_params(colors=TEXT_MUTED)
        ax.grid(True, color="#27272A", linestyle="--", linewidth=0.7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#3F3F46")

    ax1.plot(curve_steps, curve_alpha_bar, color=RED_ACCENT, linewidth=2.4, label="alpha_bar_t (Signal Retention)")
    ax1.plot(
        curve_steps,
        [1.0 - a for a in curve_alpha_bar],
        color=CYAN_ACCENT,
        linewidth=2.0,
        linestyle="--",
        label="1 - alpha_bar_t (Noise Weight)",
    )
    ax1.set_title("Signal vs Noise Schedule (T=1000)", color=TEXT_LIGHT, fontsize=11)
    ax1.set_xlabel("Timestep t", color=TEXT_MUTED)
    ax1.set_ylabel("Coefficient", color=TEXT_MUTED)
    ax1.legend(facecolor=BG_DARK, edgecolor="#3F3F46", labelcolor=TEXT_LIGHT, fontsize=9)

    ax2.plot(
        curve_steps,
        curve_theo_var,
        color=GREEN_ACCENT,
        linewidth=2.6,
        label="Theoretical Var: alpha_bar*Var(x0) + (1-alpha_bar)",
    )
    ax2.scatter(
        [r["t"] for r in step_records],
        [r["empirical_var"] for r in step_records],
        color=RED_ACCENT,
        s=55,
        zorder=5,
        label="Measured Empirical Var(x_t)",
    )
    ax2.set_title(f"Variance Verification (x0 Var = {x0_var:.4f})", color=TEXT_LIGHT, fontsize=11)
    ax2.set_xlabel("Timestep t", color=TEXT_MUTED)
    ax2.set_ylabel("Tensor Variance", color=TEXT_MUTED)
    ax2.legend(facecolor=BG_DARK, edgecolor="#3F3F46", labelcolor=TEXT_LIGHT, fontsize=9)

    fig2.savefig(VARIANCE_PNG_PATH, dpi=180, facecolor=BG_DARK)
    plt.close(fig2)

    manifest = {
        "week": "04",
        "experiment": "ddpm_forward_add_noise",
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "compute_dtype": str(compute_dtype),
        },
        "input_image": str(TEST_IMAGE_PATH),
        "x0_shape": list(x0.shape),
        "x0_variance": round(x0_var, 6),
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_vram_mb": round(peak_vram_mb, 3),
        "selected_steps": step_records,
        "curve": {
            "timesteps": curve_steps,
            "alpha_bar": curve_alpha_bar,
            "empirical_var": curve_emp_var,
            "theoretical_var": curve_theo_var,
        },
        "artifacts": {
            "strip_png": str(STRIP_PNG_PATH),
            "variance_png": str(VARIANCE_PNG_PATH),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Saved manifest -> {MANIFEST_PATH} | Elapsed: {elapsed_ms:.2f} ms | Peak VRAM: {peak_vram_mb:.2f} MB")


if __name__ == "__main__":
    main()