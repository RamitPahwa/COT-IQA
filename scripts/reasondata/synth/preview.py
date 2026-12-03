"""Preview and validation for the synth operators: per-leaf contact sheets and a PSNR / SSIM monotonicity check.

    python scripts/reasondata/synth/preview.py --refs-dir <kadis ref_imgs> --out-dir <dir> --n-refs 3 --seed 0

Writes <out-dir>/images/<leaf>[@<variant>]/<ref>_L<k>.png, one contact sheet <out-dir>/<leaf>[@<variant>].png (rows =
refs, columns = pristine + levels 1..5, about 2400 px wide, PSNR / SSIM printed under every tile), <out-dir>/metrics.json
and a monotonicity report on stdout. Variants are the structural modes / directions an operator draws from its rng
(e.g. saturation_change@decrease), so every sheet shows one coherent ladder. For one ref the same seed is used at every
level, so random structure (angle, pattern, region) coincides across the ladder.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synth.distort import LEVELS, OPERATORS, to_float  # noqa: E402
from taxonomy import PROPOSED_SEVERITY  # noqa: E402


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else 10 * np.log10(1.0 / mse)


def ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5) -> float:
    """Mean SSIM on luma with a Gaussian window (Wang et al. constants), inputs float [0,1] HxWx3."""
    ga = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    gb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    f = lambda z: ndi.gaussian_filter(z.astype(np.float64), sigma, truncate=3.5)  # noqa: E731
    mu_a, mu_b = f(ga), f(gb)
    va, vb, cov = f(ga * ga) - mu_a ** 2, f(gb * gb) - mu_b ** 2, f(ga * gb) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def load_ref(path: Path, max_side: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.Resampling.LANCZOS)
    return img


def variants(op):
    return [(f"{op.leaf}@{m}", {op.mode_kw: m}) for m in op.modes] or [(op.leaf, {})]


def contact_sheet(rows: list[list[Image.Image]], captions: list[list[str]], headers: list[str], width: int = 2400) -> Image.Image:
    ncol = len(headers)
    tw = width // ncol
    th = round(tw * rows[0][0].height / rows[0][0].width)
    cap_h, head_h = 22, 26
    font = ImageFont.load_default(size=14)
    sheet = Image.new("RGB", (tw * ncol, head_h + len(rows) * (th + cap_h)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for j, h in enumerate(headers):
        draw.text((j * tw + 6, 5), h, fill=(255, 255, 255), font=font)
    for i, (tiles, caps) in enumerate(zip(rows, captions)):
        y0 = head_h + i * (th + cap_h)
        for j, (tile, cap) in enumerate(zip(tiles, caps)):
            sheet.paste(tile.resize((tw, th), Image.Resampling.LANCZOS), (j * tw, y0))
            draw.text((j * tw + 6, y0 + th + 3), cap, fill=(230, 230, 230), font=font)
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-refs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--leaves", default="", help="comma list to restrict")
    ap.add_argument("--no-images", action="store_true", help="only sheets + metrics")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    refs = sorted(p for p in Path(args.refs_dir).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    refs = [refs[i] for i in rng.choice(len(refs), size=args.n_refs, replace=False)]
    imgs = [load_ref(p, args.max_side) for p in refs]
    flo = [to_float(im) for im in imgs]
    leaves = [l for l in args.leaves.split(",") if l] or list(OPERATORS)
    headers = ["pristine"] + [f"L{k} {PROPOSED_SEVERITY[k]}" for k in LEVELS]

    metrics: dict[str, dict] = {}
    violations = []
    for leaf in leaves:
        op = OPERATORS[leaf]
        for vname, kw in variants(op):
            rows, caps, per_ref = [], [], {}
            for ri, (ref, img, x) in enumerate(zip(refs, imgs, flo)):
                tiles, c, ps, ss = [img], [ref.stem[:28]], [], []
                for k in LEVELS:
                    r = np.random.default_rng([args.seed, ri, zlib.crc32(vname.encode())])
                    y, params = op.apply(img, k, r, **kw)
                    yf = to_float(y)
                    p, s = psnr(x, yf), ssim(x, yf)
                    ps.append(p)
                    ss.append(s)
                    tiles.append(y)
                    c.append(f"PSNR {p:5.2f}  SSIM {s:.3f}")
                    if not args.no_images:
                        d = out / "images" / vname
                        d.mkdir(parents=True, exist_ok=True)
                        y.save(d / f"{ref.stem}_L{k}.png", compress_level=3)
                per_ref[ref.name] = {"psnr": ps, "ssim": ss}
                for k in range(1, 5):
                    if ps[k] >= ps[k - 1] - 1e-9:
                        violations.append((vname, ref.name, f"PSNR L{k}->L{k + 1} {ps[k - 1]:.2f}->{ps[k]:.2f}"))
                    if ss[k] > ss[k - 1] + 1e-3:
                        violations.append((vname, ref.name, f"SSIM L{k}->L{k + 1} {ss[k - 1]:.3f}->{ss[k]:.3f}"))
                rows.append(tiles)
                caps.append(c)
            contact_sheet(rows, caps, headers).save(out / f"{vname}.png", compress_level=3)
            metrics[vname] = per_ref
            mp = np.mean([v["psnr"] for v in per_ref.values()], axis=0)
            ms = np.mean([v["ssim"] for v in per_ref.values()], axis=0)
            print(f"{vname:38s} PSNR " + " ".join(f"{v:5.1f}" for v in mp) + "   SSIM " + " ".join(f"{v:.3f}" for v in ms), flush=True)
    (out / "metrics.json").write_text(json.dumps({"refs": [r.name for r in refs], "metrics": metrics,
                                                  "violations": violations}, indent=1))
    print(f"\n{len(violations)} monotonicity violations")
    for v in violations:
        print("  ", *v)


if __name__ == "__main__":
    main()
