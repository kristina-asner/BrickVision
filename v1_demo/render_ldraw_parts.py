"""
Render the 10 LEGO classes from their real LDraw 3D models into transparent PNGs.

Every render = one class, a random LEGO colour and a random natural 3D pose
(mostly studs-up seen from above, sometimes from the side or from below), shaded as
glossy plastic. The PNG alpha is an exact outline of the part, and every render is made
at the same scale (PX_PER_LDU), so the generator can size parts physically to the hand.

Output: data/part_renders/<class>/<class>__<colour>__<nn>.png (+ contact_sheet.jpg)

    python notebooks/render_ldraw_parts.py --per-class 12

Needs the LDraw library in data/ldraw_download/ldraw (library.ldraw.org complete.zip).
Pure numpy z-buffer rasteriser: no OpenGL / Blender needed, runs on CPU.

Status: these renders were tried in v1 (generate_synthetic_lego.py --source renders). The v2
dataset uses the real photos / screenshots in data/cad_references instead.
"""
import argparse
import math
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LDRAW_DIR = DATA_DIR / "ldraw_download" / "ldraw"
CAD_DIR = DATA_DIR / "cad_references"
OUT_DIR = DATA_DIR / "part_renders"

PX_PER_LDU = 3.0   # output scale: 1 LDU = 0.4 mm, a stud pitch (20 LDU) = 60 px
SUPERSAMPLE = 2    # render 2x larger and downscale -> anti-aliased edges

# common LEGO colours -> LDraw colour codes (RGB values come from LDConfig.ldr)
COLOURS = {
    "red": 4, "blue": 1, "yellow": 14, "green": 2, "white": 15, "black": 0,
    "orange": 25, "lightgray": 71, "darkgray": 72, "tan": 19, "lime": 27, "mediumblue": 73,
}


# ----------------------------------------------------------------------------------------
# LDraw loading
# ----------------------------------------------------------------------------------------
def parse_code(tok):
    """LDraw colour code (decimal or 0x hex); unknown -> 16 ("main colour of the part")."""
    try:
        return int(tok, 0)
    except ValueError:
        return 16


def load_palette(root):
    """LDraw colour code -> (r, g, b), read from LDConfig.ldr."""
    pal = {}
    with open(root / "LDConfig.ldr", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"!COLOUR\s+\S+\s+CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})", line)
            if m:
                h = m.group(2)
                pal[int(m.group(1))] = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return pal


class LDrawLibrary:
    """Resolves sub-file references and flattens a part into triangles (+ colour codes)."""

    def __init__(self, root):
        self.index = {}
        for sub in ("parts", "p"):
            base = root / sub
            for dirpath, _, files in os.walk(base):
                for fn in files:
                    if fn.lower().endswith(".dat"):
                        full = Path(dirpath) / fn
                        self.index.setdefault(full.relative_to(base).as_posix().lower(), full)
        self.cache = {}

    def geometry(self, name):
        """(tris float32 [N,3,3], colour codes int32 [N]) in the file's own coordinates."""
        key = name.replace("\\", "/").strip().lower()
        if key in self.cache:
            return self.cache[key]
        tris, cols = [], []
        path = self.index.get(key)
        if path is None:
            print(f"[ldraw] missing sub-file: {name}")
        else:
            with open(path, encoding="utf-8", errors="ignore") as f:
                for raw in f:
                    t = raw.split()
                    if not t:
                        continue
                    if t[0] == "1" and len(t) >= 15:
                        c = parse_code(t[1])
                        x, y, z, a, b, cc, d, e, ff, g, h, i = map(float, t[2:14])
                        st, sc = self.geometry(" ".join(t[14:]))
                        if len(st) == 0:
                            continue
                        M = np.array([[a, b, cc], [d, e, ff], [g, h, i]], np.float32)
                        tris.append(st @ M.T + np.array([x, y, z], np.float32))
                        sc = sc.copy()
                        if c != 16:
                            sc[sc == 16] = c  # colour 16 = "inherit from parent"
                        cols.append(sc)
                    elif t[0] == "3" and len(t) >= 11:
                        tris.append(np.array(t[2:11], np.float32).reshape(1, 3, 3))
                        cols.append(np.array([parse_code(t[1])], np.int32))
                    elif t[0] == "4" and len(t) >= 14:
                        q = np.array(t[2:14], np.float32).reshape(4, 3)
                        tris.append(np.stack([q[[0, 1, 2]], q[[0, 2, 3]]]))
                        cols.append(np.full(2, parse_code(t[1]), np.int32))
                    # line types 0 (meta), 2 and 5 (edge lines) are ignored
        if tris:
            out = (np.concatenate(tris).astype(np.float32), np.concatenate(cols).astype(np.int32))
        else:
            out = (np.zeros((0, 3, 3), np.float32), np.zeros(0, np.int32))
        self.cache[key] = out
        return out


# ----------------------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------------------
# 3x3 rotation matrices around the x / y / z axis (angle in radians)
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def random_pose(rng):
    """
    Camera looks along +z, image x = right, image y = down (LDraw's -y is 'up', studs point -y).
    tilt > 0 shows the top (studs), ~90 = side view, < 0 shows the hollow underside.
    """
    r = rng.random()
    if r < 0.70:
        tilt = rng.uniform(15, 60)     # seen from above, studs visible
    elif r < 0.88:
        tilt = rng.uniform(60, 95)     # side-on
    else:
        tilt = rng.uniform(-60, -20)   # from below
    yaw = rng.uniform(0, 360)
    roll = rng.uniform(-30, 30)
    R = rot_z(math.radians(roll)) @ rot_x(math.radians(tilt)) @ rot_y(math.radians(yaw))
    return R, dict(tilt=round(tilt, 1), yaw=round(yaw, 1), roll=round(roll, 1))


def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def render(tris, cols, palette, main_rgb, R, rng):
    """Orthographic z-buffer render -> RGBA uint8, cropped to the part."""
    v = (tris.reshape(-1, 3) @ R.T).reshape(-1, 3, 3)
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    keep = np.linalg.norm(n, axis=1) > 1e-6
    v, n, cols = v[keep], normalize(n[keep]), cols[keep]
    n[n[:, 2] > 0] *= -1  # double-sided: every face looks at the camera (camera is at -z)

    base = np.array([main_rgb if c == 16 else palette.get(int(c), main_rgb) for c in cols], np.float32) / 255.0

    # glossy plastic: key light (top, random side) + weak fill + Blinn specular
    key = normalize(np.array([rng.uniform(-0.7, 0.4), -1.0, -rng.uniform(0.4, 1.0)], np.float32))
    fill = normalize(np.array([0.8, -0.1, -0.6], np.float32))
    view = np.array([0, 0, -1], np.float32)
    half = normalize(key + view)
    diff = np.clip(n @ key, 0, None)[:, None]
    fdiff = np.clip(n @ fill, 0, None)[:, None]
    spec = (np.clip(n @ half, 0, None) ** 40)[:, None]
    shade = np.clip(base * (0.32 + 0.62 * diff + 0.18 * fdiff) + 0.30 * spec, 0, 1)

    scale = PX_PER_LDU * SUPERSAMPLE
    pts = v[..., :2] * scale
    margin = 4 * SUPERSAMPLE
    pts -= pts.reshape(-1, 2).min(0) - margin
    W = int(math.ceil(pts[..., 0].max())) + margin
    H = int(math.ceil(pts[..., 1].max())) + margin
    z = v[..., 2]

    zbuf = np.full((H, W), np.inf, np.float32)
    img = np.zeros((H, W, 3), np.float32)
    for k in range(len(v)):
        p = pts[k]
        x0, x1 = max(int(p[:, 0].min()), 0), min(int(math.ceil(p[:, 0].max())), W - 1)
        y0, y1 = max(int(p[:, 1].min()), 0), min(int(math.ceil(p[:, 1].max())), H - 1)
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-9:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        zz = w0 * z[k, 0] + w1 * z[k, 1] + w2 * z[k, 2]
        zsub = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (zz < zsub)
        zsub[upd] = zz[upd]
        img[y0:y1 + 1, x0:x1 + 1][upd] = shade[k]

    alpha = np.isfinite(zbuf).astype(np.float32)
    # downscale premultiplied colour -> anti-aliased edges
    out_wh = (max(1, W // SUPERSAMPLE), max(1, H // SUPERSAMPLE))
    prem = cv2.resize(img * alpha[..., None], out_wh, interpolation=cv2.INTER_AREA)
    a = cv2.resize(alpha, out_wh, interpolation=cv2.INTER_AREA)
    rgb = prem / np.maximum(a[..., None], 1e-6)
    rgba = np.dstack([np.clip(rgb * 255, 0, 255), np.clip(a * 255, 0, 255)]).astype(np.uint8)

    ys, xs = np.nonzero(rgba[..., 3] > 0)
    if len(xs) == 0:
        return None
    return rgba[max(0, ys.min() - 2):ys.max() + 3, max(0, xs.min() - 2):xs.max() + 3]


# ----------------------------------------------------------------------------------------
def main():
    """Render --per-class PNGs for every class folder in data/cad_references, plus a contact sheet."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=12, help="renders per class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not LDRAW_DIR.exists():
        raise SystemExit(f"LDraw library not found at {LDRAW_DIR}")
    palette = load_palette(LDRAW_DIR)
    lib = LDrawLibrary(LDRAW_DIR)
    rng = random.Random(args.seed)

    classes = sorted(d for d in os.listdir(CAD_DIR) if (CAD_DIR / d).is_dir())
    sheet = []
    for cls in classes:
        part_id = cls.split("_")[0]
        tris, cols = lib.geometry(f"{part_id}.dat")
        if len(tris) == 0:
            print(f"[skip] {cls}: no LDraw geometry for {part_id}.dat")
            continue
        out_dir = OUT_DIR / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        colour_names = list(COLOURS)
        rng.shuffle(colour_names)
        print(f"{cls}: {len(tris)} triangles")
        for k in range(args.per_class):
            # cycle through the colours so every class gets a mix; the PNG text fields carry the
            # scale (px_per_ldu) the generator needs for physical sizing
            cname = colour_names[k % len(colour_names)]
            R, pose = random_pose(rng)
            rgba = render(tris, cols, palette, palette[COLOURS[cname]], R, rng)
            if rgba is None:
                continue
            info = PngImagePlugin.PngInfo()
            info.add_text("px_per_ldu", str(PX_PER_LDU))
            info.add_text("colour", cname)
            info.add_text("pose", str(pose))
            out = out_dir / f"{cls}__{cname}__{k:02d}.png"
            Image.fromarray(rgba, "RGBA").save(out, pnginfo=info)
            sheet.append(rgba)

    # contact sheet for a quick visual check
    if sheet:
        cell = 160
        cols_n = 12
        rows_n = math.ceil(len(sheet) / cols_n)
        canvas = Image.new("RGB", (cols_n * cell, rows_n * cell), (235, 235, 235))
        for i, rgba in enumerate(sheet):
            im = Image.fromarray(rgba, "RGBA")
            im.thumbnail((cell - 8, cell - 8))
            x, y = (i % cols_n) * cell + (cell - im.width) // 2, (i // cols_n) * cell + (cell - im.height) // 2
            canvas.paste(im, (x, y), im)
        canvas.save(OUT_DIR / "contact_sheet.jpg", quality=90)
        print(f"Saved {len(sheet)} renders + {OUT_DIR / 'contact_sheet.jpg'}")


if __name__ == "__main__":
    main()
