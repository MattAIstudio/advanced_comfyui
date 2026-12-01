import shutil
import subprocess
from pathlib import Path

OUT_DIR = Path(r"D:\Coding\advanced_comfyui\WK04\official_docs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_edge() -> Path:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return p
    found = shutil.which("msedge")
    if found:
        return Path(found)
    raise FileNotFoundError("Microsoft Edge not found. Capture official pages via AI Browser MCP instead.")


def capture_url(edge_exe: Path, url: str, out_png: Path, width: int = 1920, height: int = 1400) -> None:
    cmd = [
        str(edge_exe), "--headless", "--disable-gpu", "--hide-scrollbars",
        f"--window-size={width},{height}", "--virtual-time-budget=6000",
        f"--screenshot={out_png}", url,
    ]
    print(f"[CAPTURE] {url} -> {out_png.name}")
    subprocess.run(cmd, check=True, timeout=45)


def main() -> None:
    edge_exe = find_edge()
    targets = [
        ("https://arxiv.org/abs/2006.11239", OUT_DIR / "official_ddpm_arxiv_abs.png"),
        ("https://huggingface.co/learn/diffusion-course/en/unit1/3", OUT_DIR / "official_hf_unit1_3.png"),
        ("https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_sampling.py", OUT_DIR / "official_comfy_modelsampling.png"),
    ]
    for url, out_file in targets:
        try:
            capture_url(edge_exe, url, out_file)
        except Exception as exc:
            print(f"[WARN] Failed {url}: {exc}")

    print("\n[PDF PAGE CROPS]")
    print("Open https://arxiv.org/pdf/2006.11239 in Edge/AI Browser MCP and save crisp crops of:")
    print(f"  1) Equation (4) -> {OUT_DIR / 'official_ddpm_eq4.png'}")
    print(f"  2) Algorithm 1 & 2 -> {OUT_DIR / 'official_ddpm_alg1_2.png'}")


if __name__ == "__main__":
    main()