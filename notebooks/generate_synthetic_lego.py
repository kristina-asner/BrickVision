"""
Synthetic "hand holding a LEGO part" generator (FLUX.1-Fill-dev on Modal).

Makes a YOLO dataset: each output image is a real photo of a hand, with a LEGO part pasted
between the fingers and blended in by FLUX. The label is the box of the pasted part.

Inputs
  <rgb dir>/<name>.jpg                    hand photo
  <masks dir>/<name>.png                  grip mask: where the part goes (white blob)
  <masks dir>/objects/<name>.png          optional: the real small object the hand holds
                                          (v2 photos); it is erased and covered by the part
  <masks dir>/masks_exclude.txt           photo names to skip (bad masks / bad results)
  data/cad_references/<class>/*.jpg|png   part pictures (Rebrickable photos + CAD screenshots)
  data/cad_exclude.txt                    reference pictures to skip (they give artefacts)
  notebooks/hand_landmarker.task          MediaPipe hand model (21 landmarks per hand)

Steps for each (photo, reference picture) pair
  1. cut the part out of its white background (pictures where this fails are skipped)
  2. size it to the hand: palm length (MediaPipe) -> mm per pixel -> real part size x a boost;
     on v2 photos it is also made big enough to cover the held object
  3. v2 only: erase the held object with cv2.inpaint, so it can't show around the part
  4. paste the part with a small tilt, put the front fingers back on top, add a contact shadow
  5. FLUX-Fill passes on the GPU (zoomed in on small parts):
       pass 0  low strength (LEFTOVER_STRENGTH) on bits of the erased object that still show
       pass 1  full strength on a thin ring around the part outline + the finger contacts
  6. paste the FLUX result back into the original photo only around the part, write
     <dataset>/images/<stem>.png, <dataset>/labels/<stem>.txt (YOLO) and a row in quality.csv
     Stem = "<photo name>__<class folder>__<reference id>", e.g.
            "WhatsApp Image 2026-12-02 at 16.00.11__3005_Brick_1_x_1__shot193232"

Datasets
  v1  rgb/ + data/masks/       -> data/synthetic_dataset/     old 224 px frames, demo only
  v2  rgb_v2/ + data/masks_v2/ -> data/synthetic_dataset_v2/  the real dataset (sharp photos)

Run (from the project root, with the .venv python / modal)
  # free local preview of the paste step (no GPU), writes data/debug_overlays/paste_preview/
  python notebooks/generate_synthetic_lego.py --preview 6 --rgb-dir rgb_v2 --masks-dir data/masks_v2
  # 3 pilot images on Modal
  modal run notebooks/generate_synthetic_lego.py --rgb-dir rgb_v2 --masks-dir data/masks_v2 \
      --dataset-dir data/synthetic_dataset_v2
  # full v2 run: 10 parts per photo (about $0.009 per image on an A100)
  modal run notebooks/generate_synthetic_lego.py --pilot-limit 0 --per-mask 10 \
      --rgb-dir rgb_v2 --masks-dir data/masks_v2 --dataset-dir data/synthetic_dataset_v2
  Useful options (see main()): --frames "<photo name prefix>" (only a new batch of photos),
  --classes 3039,3005 (only some classes), --only <folder or stems> (exactly these images),
  --target N (about N images in total), --per-mask 0 (every reference on every photo).

Images that already exist, or that were moved to <dataset>/rejected/images, are never made
again. So bad images can be moved to rejected/ by hand, and the next run makes only new ones.
--source renders uses 3D LDraw renders (render_ldraw_parts.py) instead of the CAD pictures
(tried in v1, not used for v2).
"""
import os
import glob
import random
from pathlib import Path
import modal

# project root (BrickVision/) = the folder above notebooks/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ---- tuning constants (dates = when a value was changed after looking at results) ----
PROC_SIZE = 768           # min FLUX working resolution (long side); v1 frames (224 px) are upscaled to it
PART_SCALE = (0.9, 1.1)   # random jitter on the part size
# physical sizing: palm length (wrist -> middle knuckle) ~ 95 mm, 1 LDU = 0.4 mm
PALM_LDU = 95.0 / 0.4
SIZE_BOOST = 1.8          # >1 makes parts bigger than real life: frames are only 224px, a real
                          # 2x2 plate would be ~6px there (pilot 2026-11-28: invisible)
MIN_PART_PX = 12          # minimum part long side in the ORIGINAL frame (px)
LOWRES_MAX = 320          # SIZE_BOOST only for frames up to this long side; sharper frames -> HIRES_BOOST
HIRES_BOOST = 1.4         # sharp photos: parts 1.4x real size (real size looked too small, 2026-11-29)
PROC_MAX = 1024           # bigger frames are processed at up to this long side (not just 768)
# fallback (no landmarks / CAD photos): part long side relative to the mask ellipse long axis
STUD_SIZE = {1: 0.6, 2: 0.85, 3: 1.0, 4: 1.15, 6: 1.4, 8: 1.6}
MAX_TILT = 15             # max extra in-plane rotation (deg); renders already have a random 3D pose
# inpaint ring around the outline, relative to the part size (a fixed ring covered small parts
# completely and FLUX redrew them), clamped to [min, max] px at PROC_SIZE
RING_OUT = (0.12, 4, 14)  # outside the part
RING_IN = (0.05, 2, 5)    # inside the part (re-renders the edges)
SHADOW_STRENGTH = 0.45    # darkness of the part's contact shadow on the hand
HARMONIZE_STRENGTH = 0.0  # 2nd low-strength FLUX pass; off: it painted blobs on big plates
# zoom-in inpainting: FLUX works on an 8x smaller latent grid, so a small part covers only a few
# latent cells and gets smeared. Crop a square around the part, upscale it to ZOOM_SIZE, inpaint
# there, then shrink it back and paste it in (2026-11-29: tiny 1x1 bricks were painted over).
ZOOM = True
ZOOM_SIZE = 768           # FLUX resolution for the crop (multiple of 16)
ZOOM_CONTEXT = 3.0        # crop side = this x the part+ring long side (context for FLUX)
ZOOM_MIN_CROP = 128       # min crop side at PROC_SIZE (px)
ZOOM_MAX_FRAC = 0.75      # no zoom if the crop would cover more than this of the image side
# photos where the hand pinches a small object (coin, ...): <masks>/objects/<name>.png
# -> the part is pasted ON the object, big enough to hide most of it; FLUX repaints only the
#    leftover slivers in the same pass (2026-11-29: a separate removal pass invented extra fingers)
COVER_FRAC = 1.0          # part long side >= this x the object's long side
COVER_MAX = 2.0           # ... capped at this x the part's normal (hand-based) size
MAX_OBJ_RATIO_1X1 = 0.45  # 1x1 only on photos whose held object is <= this x the palm length
                          # (0.45: 85% passed; 0.45-0.7 objects: only ~40% passed, blur halos, 2026-12-02)
OBJ_GROW = 0.04           # erase the object grown by this x its size (edges); more erased fingertips
LEFTOVER_STRENGTH = 0.35  # FLUX strength on the pre-filled leftover (1.0 = invent from scratch);
                          # 0.6 still let FLUX paint a "second object" there (stage 1, 2026-11-30)
MAX_GPUS = 4              # parallel Modal containers for big runs

app = modal.App("brickvision-synthetic-gen")

# Modal volume that already holds the FLUX.1-Fill-dev weights (downloaded once, so containers
# start without a 30 GB download)
weights_volume = modal.Volume.from_name("brickvision-hf-cache", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "diffusers>=0.33.0",  # FluxFillPipeline `strength` (harmonize pass)
        "transformers",
        "accelerate",
        "sentencepiece",
        "protobuf",
        "pillow",
        "opencv-python-headless",
        "numpy",
    )
    .env({"HF_HOME": "/weights"})
)
# Container image for the GPU worker. Only the FLUX code runs there; MediaPipe and the task
# planning run on the local machine.


# ----------------------------------------------------------------------------------------
# Geometry / compositing (pure CPU, used both remotely and by the local --preview mode)
# ----------------------------------------------------------------------------------------
def cutout_part(ref_rgb, ref_alpha=None):
    """Return (rgb, alpha) of the LEGO part: from the PNG alpha (3D renders) or by
    removing the white background (CAD photos)."""
    import cv2
    import numpy as np

    img = np.ascontiguousarray(ref_rgb)
    if ref_alpha is not None:
        x, y, bw, bh = cv2.boundingRect((ref_alpha > 0).astype(np.uint8))
        if bw == 0 or bh == 0:
            return None
        return img[y:y + bh, x:x + bw], ref_alpha[y:y + bh, x:x + bw]

    h, w = img.shape[:2]
    # flood-fill the background from the border (works for white parts too, unlike a threshold).
    # Tolerance adapts to how noisy the border is: ~6 for clean white renders, more for
    # screenshots/photos with grey or dark, slightly uneven backgrounds.
    border = np.concatenate([img[:3].reshape(-1, 3), img[-3:].reshape(-1, 3),
                             img[:, :3].reshape(-1, 3), img[:, -3:].reshape(-1, 3)]).astype(np.float32)
    tol = int(np.clip(3 * border.std(0).max() + 6, 6, 28))
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1),
             (0, h // 2), (w - 1, h // 2)]
    for seed in seeds:
        if ff_mask[seed[1] + 1, seed[0] + 1] == 0:
            cv2.floodFill(img.copy(), ff_mask, seed, 0, (tol,) * 3, (tol,) * 3, flags)
    alpha = 255 - ff_mask[1:-1, 1:-1]

    # keep the biggest blob, fill holes, clean edges
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    big = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(big)
    if area < 0.03 * h * w or area > 0.85 * h * w:  # nothing found / background not removed
        return None
    bx, by, bbw, bbh = cv2.boundingRect(big)
    if bbw > 0.97 * w and bbh > 0.97 * h:            # blob touches all borders -> failed cut-out
        return None
    alpha = np.zeros_like(alpha)
    cv2.drawContours(alpha, [big], -1, 255, -1)
    alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8))

    x, y, bw, bh = cv2.boundingRect(alpha)
    return img[y:y + bh, x:x + bw], alpha[y:y + bh, x:x + bw]


def mask_ellipse(mask):
    """(cx, cy, long_axis_len, angle_deg_of_long_axis) of the white blob in a mask."""
    import cv2
    import numpy as np

    contours, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if len(c) >= 5:
        (cx, cy), (a, b), ang = cv2.fitEllipse(c)
        # fitEllipse: axis `a` is along `ang`, `b` is perpendicular
        if a >= b:
            return cx, cy, a, ang
        return cx, cy, b, ang + 90
    x, y, bw, bh = cv2.boundingRect(c)
    return x + bw / 2, y + bh / 2, max(bw, bh), 0.0


def part_long_axis_angle(alpha):
    """Angle (deg) of the part's long axis, from a PCA (SVD) of its alpha pixels."""
    import cv2
    import numpy as np

    ys, xs = np.nonzero(alpha)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    pts -= pts.mean(0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    vx, vy = vt[0]
    return float(np.degrees(np.arctan2(vy, vx)))


def stud_length(cls_name: str) -> int:
    """Long side of the part in studs, from the class folder name (used for physical sizing)."""
    # "3795_Plate_2_x_6" -> 6 ; "3039_Slope_45_2_x_2" -> 2 (only the "A_x_B" size, not the 45 degrees)
    import re

    m = re.search(r"(\d+)_x_(\d+)", cls_name)
    return max(int(m.group(1)), int(m.group(2))) if m else 2


# MediaPipe hand landmark ids: 0 wrist, 4 thumb tip, 8 index tip, 9 middle-finger knuckle, ...
THUMB = [2, 3, 4]
FINGERS = [[6, 7, 8], [10, 11, 12]]  # index, middle (PIP -> DIP -> TIP)


def front_finger_mask(landmarks, W, H):
    """
    Mask of the finger segments that are in FRONT of a held part.
    MediaPipe z: smaller = closer to the camera. If the thumb tip is closer than the index tip,
    the thumb is in front of the part, otherwise the index+middle fingers are.
    Returns (mask uint8 HxW, (tip_x, tip_y) of the front fingertip(s), finger width px).
    """
    import cv2
    import numpy as np

    if not landmarks:
        return np.zeros((H, W), np.uint8), None, 0.0
    pts = np.array([[p[0] * W, p[1] * H] for p in landmarks], np.float32)
    z = [p[2] for p in landmarks]
    # finger width ~ distance between neighbouring knuckles (index MCP -> middle MCP)
    finger_w = max(6.0, 0.75 * float(np.linalg.norm(pts[5] - pts[9])))
    chains = [THUMB] if z[4] < z[8] else FINGERS
    m = np.zeros((H, W), np.uint8)
    for ch in chains:
        poly = pts[ch].astype(np.int32)
        cv2.polylines(m, [poly], False, 255, int(finger_w), lineType=cv2.LINE_AA)
        cv2.circle(m, tuple(int(v) for v in poly[-1]), int(finger_w / 2), 255, -1, lineType=cv2.LINE_AA)
    tips = np.mean([pts[ch[-1]] for ch in chains], 0)
    return m, (float(tips[0]), float(tips[1])), finger_w


def palm_px(landmarks, W, H):
    """Palm length in pixels (wrist -> middle knuckle), corrected for foreshortening with the
    knuckle width (index -> pinky knuckle ~ 0.75 of the palm length)."""
    import numpy as np

    pts = np.array([[p[0] * W, p[1] * H] for p in landmarks], np.float32)
    return max(float(np.linalg.norm(pts[0] - pts[9])), float(np.linalg.norm(pts[5] - pts[17])) / 0.75)


LEGO_COLOUR_NAMES = {
    "red": (180, 0, 0), "blue": (0, 85, 191), "yellow": (250, 200, 10), "green": (35, 120, 65),
    "bright green": (75, 159, 74), "lime": (187, 233, 11), "white": (240, 240, 240),
    "black": (27, 42, 52), "light gray": (160, 165, 169), "dark gray": (99, 95, 98),
    "orange": (254, 138, 24), "tan": (228, 205, 158), "brown": (88, 42, 18),
    "light blue": (90, 147, 219), "dark blue": (10, 52, 99), "pink": (228, 173, 200),
    "purple": (129, 0, 123), "lavender": (205, 164, 222), "dark red": (114, 14, 15),
    "olive": (155, 154, 90), "gold": (170, 127, 46),
}


def colour_name(part_rgb, alpha):
    """Closest LEGO colour name to the part's median colour (used in the FLUX prompt)."""
    import numpy as np

    px = part_rgb[alpha > 200].reshape(-1, 3).astype(np.float32)
    if len(px) == 0:
        return ""
    med = np.median(px, 0)
    return min(LEGO_COLOUR_NAMES, key=lambda n: float(((np.array(LEGO_COLOUR_NAMES[n]) - med) ** 2).sum()))


def compose_part(scene_rgb, mask, ref_rgb, rng, size_factor=1.0, landmarks=None,
                 ref_alpha=None, px_per_ldu=None, studs=None, min_px=0, size_boost=SIZE_BOOST,
                 obj_mask=None):
    """
    Paste the LEGO part into the scene at the mask location (scene already at PROC_SIZE),
    with the front fingers occluding it and a contact shadow.
    obj_mask: the real held object (v2); it is erased first and the part is made to cover it.
    Returns (pasted_rgb, part_alpha, inpaint_mask, harmonize_mask, colour_name, leftover_mask)
    with uint8 arrays (leftover_mask may be None), or None if the part can't be placed.
    """
    import cv2
    import numpy as np

    cut = cutout_part(ref_rgb, ref_alpha)
    ell = mask_ellipse(mask)
    if cut is None or ell is None:
        return None
    part, alpha = cut
    cx, cy, long_len, mask_ang = ell
    H, W = scene_rgb.shape[:2]
    is_render = ref_alpha is not None

    if rng.random() < 0.5:
        part, alpha = part[:, ::-1].copy(), alpha[:, ::-1].copy()

    # Only a small in-plane rotation: spinning a 2D picture of a 3D object far looks "twisted"
    # (light from below, impossible perspective). Renders already carry a random 3D pose.
    if is_render:
        rot = rng.uniform(-MAX_TILT, MAX_TILT)
    else:
        # CAD photo: turn towards the mask axis, but by at most MAX_TILT
        rot = (mask_ang - part_long_axis_angle(alpha) + 90) % 180 - 90
        rot = float(np.clip(rot, -MAX_TILT, MAX_TILT)) + rng.uniform(-5, 5)
    ph, pw = alpha.shape
    diag = int(np.ceil(np.hypot(ph, pw))) + 4
    pad_y, pad_x = (diag - ph) // 2, (diag - pw) // 2
    part_p = cv2.copyMakeBorder(part, pad_y, diag - ph - pad_y, pad_x, diag - pw - pad_x, cv2.BORDER_REPLICATE)
    alpha_p = cv2.copyMakeBorder(alpha, pad_y, diag - ph - pad_y, pad_x, diag - pw - pad_x, cv2.BORDER_CONSTANT, value=0)
    M = cv2.getRotationMatrix2D((diag / 2, diag / 2), -rot, 1.0)
    part_r = cv2.warpAffine(part_p, M, (diag, diag), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    alpha_r = cv2.warpAffine(alpha_p, M, (diag, diag), flags=cv2.INTER_LINEAR)
    x, y, bw, bh = cv2.boundingRect((alpha_r > 127).astype(np.uint8))
    part_r, alpha_r = part_r[y:y + bh, x:x + bw], alpha_r[y:y + bh, x:x + bw]

    if is_render and px_per_ldu and landmarks:
        # physical size: the render is at px_per_ldu, the hand gives scene px per LDU
        scene_px_per_ldu = palm_px(landmarks, W, H) / PALM_LDU
        s = scene_px_per_ldu / px_per_ldu * size_boost * rng.uniform(*PART_SCALE)
    elif landmarks and studs:
        # photo: its longest on-screen extent ~ the part's long side (studs x 8 mm, a bit more
        # because photos show the part at an angle) -> physical size from the palm length
        scene_px_per_ldu = palm_px(landmarks, W, H) / PALM_LDU
        target = studs * 20 * 1.15 * scene_px_per_ldu * size_boost * rng.uniform(*PART_SCALE)
        s = target / max(bw, bh)
    else:
        # fallback: rotated part's extent ~= mask long axis x per-class factor
        s = long_len * size_factor * rng.uniform(*PART_SCALE) / max(bw, bh)
    if max(bw, bh) * s < min_px:
        s = min_px / max(bw, bh)
    if obj_mask is not None and obj_mask.any():
        # the hand holds a small real object: the part must hide most of it
        oys, oxs = np.where(obj_mask > 0)
        obj_long = max(oxs.max() - oxs.min(), oys.max() - oys.min()) + 1
        # ... but never more than COVER_MAX x its normal size (long objects like lighters/pens
        # would give giant parts; what still peeks out is filled + refined by FLUX instead)
        s = min(max(s, COVER_FRAC * obj_long / max(bw, bh)), COVER_MAX * s)
    nw, nh = max(4, int(bw * s)), max(4, int(bh * s))
    part_r = cv2.resize(part_r, (nw, nh), interpolation=cv2.INTER_AREA)
    alpha_r = cv2.resize(alpha_r, (nw, nh), interpolation=cv2.INTER_LINEAR)

    def place(pcx, pcy):
        """Part image + alpha on a full-size canvas, centred at (pcx, pcy), clipped to the frame."""
        x0, y0 = int(round(pcx - nw / 2)), int(round(pcy - nh / 2))
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(W, x0 + nw), min(H, y0 + nh)
        if dx1 <= dx0 or dy1 <= dy0:
            return None, None
        fp = np.zeros_like(scene_rgb)
        fa = np.zeros((H, W), np.uint8)
        fp[dy0:dy1, dx0:dx1] = part_r[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0]
        fa[dy0:dy1, dx0:dx1] = alpha_r[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0]
        return fp, fa

    # fingers that are in front of the part (closer to the camera than the opposite finger)
    front, front_tips, finger_w = front_finger_mask(landmarks, W, H)

    obj_d = None
    if obj_mask is not None:
        # erase the real held object from the scene first (fill from the surrounding skin and
        # background), BEFORE the part is pasted, so the fill can't pick up the part's colour
        # (2026-11-30: a convex hull + big growth also erased the fingertips holding the object,
        #  so only a small growth with the object's size)
        obj_b = (obj_mask > 0).astype(np.uint8) * 255
        oys, oxs = np.where(obj_b > 0)
        obj_long = max(np.ptp(oxs), np.ptp(oys)) + 1
        k = max(3, int(0.08 * max(nw, nh)), int(OBJ_GROW * obj_long))
        obj_d = cv2.dilate(obj_b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
        scene_rgb = cv2.inpaint(scene_rgb, obj_d, 7, cv2.INPAINT_TELEA)

    full_part, full_alpha = place(cx, cy)
    if full_alpha is None:
        return None
    # no fingertip touches the part -> it would look floating: slide it under the front fingertips
    # (not with obj_mask: the mask is a real held object, already exactly between the fingers)
    if front_tips is not None and obj_mask is None:
        for _ in range(4):
            overlap = np.count_nonzero((front > 0) & (full_alpha > 127))
            if overlap > 0.08 * max(1, np.count_nonzero(full_alpha > 127)):
                break
            cx += 0.3 * (front_tips[0] - cx)
            cy += 0.3 * (front_tips[1] - cy)
            full_part, full_alpha = place(cx, cy)
            if full_alpha is None:
                return None

    scene_f = scene_rgb.astype(np.float32)
    size = float(max(nw, nh))

    # contact shadow of the part on the hand (light from above -> shadow slightly down)
    shift = np.float32([[1, 0, 0.04 * size], [0, 1, 0.07 * size]])
    sh = cv2.warpAffine(full_alpha, shift, (W, H)).astype(np.float32)
    sh = cv2.GaussianBlur(sh, (0, 0), 0.06 * size + 2) / 255.0
    scene_f = scene_f * (1 - SHADOW_STRENGTH * sh[..., None])

    # gentle light/colour match to the area around the hand (strong matching turned yellow olive)
    around = cv2.dilate(full_alpha, np.ones((61, 61), np.uint8)) > 0
    env = scene_rgb.astype(np.float32)[around].mean(0)
    gain = np.clip(env.mean() / 140.0, 0.72, 1.0)
    tint = (env / max(env.mean(), 1.0)) ** 0.25
    part_f = full_part.astype(np.float32) * gain * tint
    # ambient occlusion: the part is darker where fingers press on it
    if front_tips is not None:
        ao = cv2.GaussianBlur(front.astype(np.float32), (0, 0), finger_w * 0.6 + 1) / 255.0
        part_f *= (1 - 0.35 * ao[..., None])
    # an upscaled 224px frame is soft -> soften the crisp part a lot; sharp photos only a little
    part_f = cv2.GaussianBlur(part_f, (0, 0), 1.6 if size_boost >= SIZE_BOOST else 0.7)

    a = cv2.GaussianBlur(full_alpha, (0, 0), 1.2).astype(np.float32) / 255.0
    if front_tips is not None:
        # occlusion: original finger pixels go back on top of the part
        a = a * (1 - cv2.GaussianBlur(front, (0, 0), 2.0).astype(np.float32) / 255.0)
    pasted = (part_f * a[..., None] + scene_f * (1 - a[..., None])).clip(0, 255).astype(np.uint8)

    # pass 1 (full strength): ring around the outline + where fingers meet the part
    ell_k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    ring = lambda spec: int(np.clip(spec[0] * size, spec[1], spec[2]))
    r_out, r_in = ring(RING_OUT), ring(RING_IN)
    outer = cv2.dilate(full_alpha, ell_k(r_out))
    inner = cv2.erode(full_alpha, ell_k(r_in))
    inpaint = cv2.subtract(outer, inner)
    if front_tips is not None:
        contact = cv2.subtract(cv2.dilate(front, ell_k(r_out)), cv2.erode(front, ell_k(r_in)))
        inpaint = cv2.max(inpaint, cv2.bitwise_and(contact, outer))
    leftover = None
    if obj_mask is not None:
        # bits of the real object that still peek out next to the part: pre-fill them from the
        # surrounding pixels (skin / background), FLUX then only refines them at low strength.
        # (a full-strength repaint of the empty gap invented extra fingers, 2026-11-29)
        # (the object itself was already filled in the scene before the paste, see above)
        leftover = cv2.bitwise_and(obj_d, (full_alpha <= 127).astype(np.uint8) * 255)
        if not leftover.any():
            leftover = None
    # pass 2 (low strength): whole part + fingers around it, to unify lighting and texture
    harmonize = cv2.dilate(full_alpha, ell_k(r_out + 16))
    return pasted, full_alpha, inpaint, harmonize, colour_name(part, alpha), leftover


def alpha_to_yolo_bbox(alpha):
    """YOLO box (x_center, y_center, width, height), normalised to 0..1, of the part alpha."""
    import numpy as np

    h, w = alpha.shape
    ys, xs = np.where(alpha > 127)
    if len(xs) == 0:
        return None
    x_min, x_max, y_min, y_max = xs.min(), xs.max(), ys.min(), ys.max()
    return ((x_min + x_max) / 2 / w, (y_min + y_max) / 2 / h, (x_max - x_min) / w, (y_max - y_min) / h)


def zoom_box(part_alpha, inpaint):
    """Square crop (x0, y0, side) around part + inpaint ring for zoom-in inpainting, or None."""
    import numpy as np

    if not ZOOM:
        return None
    h, w = part_alpha.shape
    ys, xs = np.where((part_alpha > 0) | (inpaint > 0))
    if len(xs) == 0:
        return None
    x_min, x_max, y_min, y_max = xs.min(), xs.max(), ys.min(), ys.max()
    long_side = max(x_max - x_min, y_max - y_min) + 1
    side = int(max(long_side * ZOOM_CONTEXT, ZOOM_MIN_CROP, long_side + 32))
    if side > ZOOM_MAX_FRAC * min(h, w):
        return None  # part already big enough for FLUX
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    x0 = int(np.clip(round(cx - side / 2), 0, w - side))
    y0 = int(np.clip(round(cy - side / 2), 0, h - side))
    return x0, y0, side


def prepare_inputs(rgb_bytes, mask_bytes, ref_bytes, seed, size_factor=1.0, landmarks=None, studs=None,
                   obj_mask_bytes=None):
    """Decode, upscale to PROC_SIZE and paste the part. Shared by remote + local preview."""
    import io
    import numpy as np
    from PIL import Image

    rgb_img = Image.open(io.BytesIO(rgb_bytes)).convert("RGB")
    mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
    ref_raw = Image.open(io.BytesIO(ref_bytes))
    px_per_ldu = float(ref_raw.info["px_per_ldu"]) if "px_per_ldu" in ref_raw.info else None
    ref_alpha = None
    if ref_raw.mode in ("RGBA", "LA", "P"):
        rgba = np.array(ref_raw.convert("RGBA"))
        if (rgba[..., 3] < 255).any():  # real transparency -> 3D render
            ref_alpha = rgba[..., 3]
    ref_img = ref_raw.convert("RGB")
    orig_w, orig_h = rgb_img.size

    long_side = max(orig_w, orig_h)
    # small frames are upscaled to PROC_SIZE; sharp frames keep their detail up to PROC_MAX
    scale = min(max(PROC_SIZE, long_side), PROC_MAX) / long_side
    size_boost = SIZE_BOOST if long_side <= LOWRES_MAX else HIRES_BOOST
    proc_w = max(16, int(round(orig_w * scale / 16)) * 16)
    proc_h = max(16, int(round(orig_h * scale / 16)) * 16)
    scene = np.array(rgb_img.resize((proc_w, proc_h), Image.LANCZOS))
    mask = np.array(mask_img.resize((proc_w, proc_h), Image.NEAREST))
    obj_mask = None
    if obj_mask_bytes:
        obj_mask = np.array(Image.open(io.BytesIO(obj_mask_bytes)).convert("L").resize(
            (proc_w, proc_h), Image.NEAREST))

    out = compose_part(scene, mask, np.array(ref_img), random.Random(seed), size_factor, landmarks,
                       ref_alpha=ref_alpha, px_per_ldu=px_per_ldu, studs=studs,
                       min_px=MIN_PART_PX * scale, size_boost=size_boost, obj_mask=obj_mask)
    if out is None:
        return None
    return (rgb_img, *out)


def finalize(rgb_img, generated, part_alpha, region_mask):
    """Downscale to the original size and keep generated pixels only around the part."""
    import cv2
    import io
    import numpy as np
    from PIL import Image

    orig_w, orig_h = rgb_img.size
    region = cv2.max(part_alpha, region_mask)
    region = cv2.dilate(region, np.ones((9, 9), np.uint8))
    region = cv2.GaussianBlur(region, (0, 0), 4)
    region_img = Image.fromarray(region).resize((orig_w, orig_h), Image.LANCZOS)
    gen_small = generated.resize((orig_w, orig_h), Image.LANCZOS)
    final = Image.composite(gen_small, rgb_img, region_img)

    buf = io.BytesIO()
    final.save(buf, format="PNG")
    return buf.getvalue(), alpha_to_yolo_bbox(part_alpha)


# ----------------------------------------------------------------------------------------
# Modal GPU worker
# ----------------------------------------------------------------------------------------
@app.cls(
    gpu="A100",
    image=image,
    volumes={"/weights": weights_volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=3600,
    max_containers=MAX_GPUS,
)
class LegoInpainter:
    """GPU worker: one container loads FLUX once, then makes many images (Modal starmap)."""

    @modal.enter()
    def load_model(self):
        """Runs once per container start: load FLUX.1-Fill-dev in bfloat16 from the volume."""
        import torch
        from diffusers import FluxFillPipeline

        direct_dir = "/weights/FLUX.1-Fill-dev"
        if os.path.exists(direct_dir):
            model_source = direct_dir
            cache_dir = "/weights"
        else:
            model_source = "black-forest-labs/FLUX.1-Fill-dev"
            cache_dir = "/weights/hub" if os.path.exists("/weights/hub") else "/weights"

        print(f"Loading model from: {model_source} (cache_dir={cache_dir})")
        self.pipe = FluxFillPipeline.from_pretrained(
            model_source,
            torch_dtype=torch.bfloat16,
            cache_dir=cache_dir,
        ).to("cuda")

    @modal.method()
    def generate_single(self, rgb_bytes: bytes, mask_bytes: bytes, ref_bytes: bytes,
                        part_desc: str, seed: int, size_factor: float = 1.0, landmarks=None,
                        studs=None, obj_mask_bytes=None):
        """
        Make one image. Inputs are raw file bytes (local files are not visible on Modal).
        Returns (png_bytes, yolo_bbox, change) or (None, None, None) if the part can't be placed.
        change = mean pixel change FLUX made inside the part (high = it redrew the part).
        """
        import cv2
        import torch
        from PIL import Image

        prep = prepare_inputs(rgb_bytes, mask_bytes, ref_bytes, seed, size_factor, landmarks, studs,
                              obj_mask_bytes=obj_mask_bytes)
        if prep is None:
            return None, None, None
        rgb_img, pasted, part_alpha, inpaint, harmonize, colour, leftover = prep
        h, w = pasted.shape[:2]
        if colour and colour not in part_desc:
            part_desc = f"{colour} {part_desc}"

        prompt = (
            f"A photo of a human hand firmly gripping a small {part_desc} LEGO piece between the thumb "
            f"and index finger, fingertips pressing on and partly covering the plastic brick, "
            f"realistic contact shadows, glossy ABS plastic, natural indoor lighting, photorealistic"
        )
        common = dict(prompt=prompt, height=h, width=w, guidance_scale=30.0,
                      num_inference_steps=28, max_sequence_length=512)

        import numpy as np

        def fill(img_np, mask, gen_seed, strength=1.0):
            """FLUX-Fill `mask` of img_np (zoomed in on the part when it is small)."""
            extra = {} if strength >= 1.0 else {"strength": strength}
            box = zoom_box(part_alpha, mask)
            if box is not None:
                # zoom-in: inpaint an upscaled crop around the part, then paste it back
                x0, y0, side = box
                crop_img = Image.fromarray(img_np[y0:y0 + side, x0:x0 + side]).resize(
                    (ZOOM_SIZE, ZOOM_SIZE), Image.LANCZOS)
                crop_mask = Image.fromarray(mask[y0:y0 + side, x0:x0 + side]).resize(
                    (ZOOM_SIZE, ZOOM_SIZE), Image.NEAREST)
                zcommon = dict(common, height=ZOOM_SIZE, width=ZOOM_SIZE,
                               prompt="Close-up " + prompt[0].lower() + prompt[1:])
                crop_out = self.pipe(
                    image=crop_img, mask_image=crop_mask,
                    generator=torch.Generator("cuda").manual_seed(gen_seed), **zcommon, **extra,
                ).images[0].resize((side, side), Image.LANCZOS)
                full = img_np.copy()
                full[y0:y0 + side, x0:x0 + side] = np.asarray(crop_out.convert("RGB"))
                return full
            return np.asarray(self.pipe(
                image=Image.fromarray(img_np), mask_image=Image.fromarray(mask),
                generator=torch.Generator("cuda").manual_seed(gen_seed), **common, **extra,
            ).images[0].convert("RGB"))

        base = pasted
        if leftover is not None:
            # pass 0: refine the pre-filled leftover of the real object (low strength keeps layout)
            base = fill(pasted, leftover, seed + 3, strength=LEFTOVER_STRENGTH)
        # pass 1: repaint the outline ring + finger contacts from scratch
        result = Image.fromarray(fill(base, inpaint, seed))

        # pass 2: low-strength re-render of the whole part area -> one coherent photo
        if HARMONIZE_STRENGTH > 0:
            try:
                result = self.pipe(
                    image=result, mask_image=Image.fromarray(harmonize), strength=HARMONIZE_STRENGTH,
                    generator=torch.Generator("cuda").manual_seed(seed + 1), **common,
                ).images[0]
            except TypeError as e:  # diffusers without `strength` for FluxFill
                print(f"[harmonize skipped] {e}")

        # quality score: how much FLUX changed the inside of the pasted part (high = shape redrawn)
        import numpy as np
        core = cv2.erode(part_alpha, np.ones((9, 9), np.uint8)) > 127
        diff = np.abs(np.asarray(result, np.float32) - pasted.astype(np.float32)).mean(2)
        change = float(diff[core].mean()) if core.any() else 999.0

        region = cv2.max(inpaint, harmonize)
        if leftover is not None:  # the repainted real object must replace the original pixels
            region = cv2.max(region, leftover)
        png, bbox = finalize(rgb_img, result, part_alpha, region)
        return png, bbox, change


# ----------------------------------------------------------------------------------------
# Task building
# ----------------------------------------------------------------------------------------
def describe_part(cls_name: str) -> str:
    """Class folder name -> short text for the FLUX prompt."""
    # "2456_Brick_2_x_6" -> "Brick 2x6"
    return " ".join(cls_name.split("_")[1:]).replace(" x ", "x")


def resolve_dir(p, default):
    """Folder argument -> absolute path (relative paths are relative to the project root)."""
    if not p:
        return Path(default)
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def build_tasks(pilot_limit: int, per_mask: int, source: str = "cad", target: int = 0,
                rgb_dir="", masks_dir="", dataset_dir="", classes="", frames=""):
    """
    Plan the run locally: one task dict per image to make (paths, class id, seed, landmarks).
    The plan is deterministic (fixed seeds), so the same options always give the same stems;
    --only and the "skip existing / rejected" filter in main() rely on that.

    per_mask >= 1 : that many references per mask, spread evenly over the classes
    per_mask == 0 : EVERY reference of EVERY class on every mask (all combinations)
    target > 0    : about `target` images in total (overrides per_mask)
    source        : "cad" (every image in data/cad_references/<class>/) or
                    "renders" (3D LDraw renders in data/part_renders)
    """
    default_masks = not masks_dir
    rgb_dir = str(resolve_dir(rgb_dir, PROJECT_ROOT / "rgb"))
    masks_dir = str(resolve_dir(masks_dir, DATA_DIR / "masks"))
    dataset_dir = resolve_dir(dataset_dir, DATA_DIR / "synthetic_dataset")
    cad_dir = str(DATA_DIR / "cad_references")
    out_images_dir = str(dataset_dir / "images")
    out_labels_dir = str(dataset_dir / "labels")
    os.makedirs(out_images_dir, exist_ok=True)
    os.makedirs(out_labels_dir, exist_ok=True)
    print(f"Frames: {rgb_dir}\nMasks:  {masks_dir}\nOutput: {dataset_dir}")

    # 1. classes = the sub-folders of data/cad_references (sorted -> fixed YOLO class ids)
    class_names = sorted(d for d in os.listdir(cad_dir) if os.path.isdir(os.path.join(cad_dir, d)))
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    with open(dataset_dir / "classes.txt", "w") as f:
        f.writelines(f"{name}\n" for name in class_names)
    print(f"Found {len(class_names)} classes: {class_to_id}")

    if source == "renders":
        render_dir = DATA_DIR / "part_renders"
        refs = {c: sorted(glob.glob(str(render_dir / c / "*.png"))) for c in class_names}
    else:
        # every image in the class folder: white-background photos + screenshots
        refs = {
            c: sorted(p for p in glob.glob(os.path.join(cad_dir, c, "*.*"))
                      if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
            for c in class_names
        }
    if source == "cad":
        # drop references listed in data/cad_exclude.txt and any whose background can't be removed
        import numpy as np
        from PIL import Image

        cad_exclude_file = DATA_DIR / "cad_exclude.txt"
        cad_excluded = set()
        if cad_exclude_file.exists():
            cad_excluded = {ln.strip() for ln in cad_exclude_file.read_text().splitlines()
                            if ln.strip() and not ln.startswith("#")}
        for c in refs:
            good = []
            for p in refs[c]:
                if os.path.basename(p) in cad_excluded:
                    continue
                if cutout_part(np.array(Image.open(p).convert("RGB"))) is None:
                    print(f"[skip ref] background not removable: {os.path.relpath(p, cad_dir)}")
                    continue
                good.append(p)
            refs[c] = good
    if classes:
        # only these classes (part numbers or folder-name prefixes), e.g. "3039,3005" to top up
        # the weakest classes; class ids stay the same as in the full dataset
        want = [w.strip() for w in classes.split(",") if w.strip()]
        refs = {c: r for c, r in refs.items() if any(c.startswith(w) for w in want)}
        print(f"--classes: generating only {sorted(refs)}")
    missing = [c for c, r in refs.items() if not r]
    if missing:
        print(f"[warn] no {source} references for: {missing}")
    refs = {c: r for c, r in refs.items() if r}
    if not refs:
        raise SystemExit(f"No references found for source={source!r}. "
                         f"Run: python notebooks/render_ldraw_parts.py")

    # frames to skip (hand already holds something, bad mask, ...)
    # default masks: data/masks_exclude.txt; another masks folder: <masks folder>/masks_exclude.txt
    exclude_file = (DATA_DIR if default_masks else Path(masks_dir)) / "masks_exclude.txt"
    excluded = set()
    if exclude_file.exists():
        excluded = {ln.strip() for ln in exclude_file.read_text().splitlines()
                    if ln.strip() and not ln.startswith("#")}

    # 2. the masks decide which photos are used: for each mask, find the photo with the same name
    hand_pairs = []
    for m_path in sorted(glob.glob(os.path.join(masks_dir, "*.png"))):
        base = os.path.splitext(os.path.basename(m_path))[0]
        if base in excluded:
            continue
        rgb_candidates = [
            p for p in glob.glob(os.path.join(rgb_dir, "**", f"{base}.*"), recursive=True)
            if p.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if rgb_candidates:
            hand_pairs.append((base, rgb_candidates[0], m_path))
        else:
            print(f"[skip] no RGB image for mask {base}")

    if frames:
        # only photos whose name starts with one of these prefixes (e.g. a new batch of photos)
        prefixes = [f.strip() for f in frames.split(",") if f.strip()]
        hand_pairs = [hp for hp in hand_pairs if any(hp[0].startswith(p) for p in prefixes)]
        print(f"--frames: {len(hand_pairs)} photos match {prefixes}")
    if pilot_limit > 0:
        hand_pairs = hand_pairs[:pilot_limit]
        per_mask = 1
    n_refs = sum(len(r) for r in refs.values())
    print(f"Using {len(hand_pairs)} masks from {masks_dir} ({len(excluded)} excluded), "
          f"{n_refs} reference images")
    if target > 0 and hand_pairs:
        per_mask = -(-target // len(hand_pairs))  # ceil
        print(f"target={target} -> {per_mask} references per mask")

    # 3. combinations: mask x reference picture
    rnd = random.Random(42)
    all_refs = [(c, p) for c in sorted(refs) for p in refs[c]]
    usage = {p: 0 for _, p in all_refs}  # spread references evenly over the masks
    tasks = []
    for hand_id, r_path, m_path in hand_pairs:
        if per_mask <= 0 or per_mask >= len(all_refs):
            combos = list(all_refs)
        else:
            # round-robin over the classes (balanced), least-used reference of each class first
            classes = sorted(refs)
            rnd.shuffle(classes)
            combos, picked = [], set()
            i = 0
            while len(combos) < per_mask:
                c = classes[i % len(classes)]
                i += 1
                avail = [p for p in refs[c] if p not in picked]
                if not avail:
                    continue
                low = min(usage[p] for p in avail)
                p = rnd.choice([p for p in avail if usage[p] == low])
                usage[p] += 1
                picked.add(p)
                combos.append((c, p))
        for cls_name, ref_p in combos:
            ref_base = os.path.splitext(os.path.basename(ref_p))[0]
            if source == "renders":
                # "<class>__<colour>__<nn>"
                _, colour, idx = ref_base.split("__")
                out_stem = f"{hand_id}__{cls_name}__{colour}{idx}"
                desc = f"{colour} {describe_part(cls_name)}"
            else:
                # "3003_elem_300321" -> "300321", "Screenshot 2026-11-27 193316" -> "shot193316"
                tag = ref_base.split("_")[-1] if "_elem_" in ref_base else "shot" + ref_base.split()[-1]
                out_stem = f"{hand_id}__{cls_name}__{''.join(ch for ch in tag if ch.isalnum())}"
                desc = describe_part(cls_name)
            tasks.append({
                "out_stem": out_stem,
                "out_img_path": os.path.join(out_images_dir, f"{out_stem}.png"),
                "out_lbl_path": os.path.join(out_labels_dir, f"{out_stem}.txt"),
                "cls_id": class_to_id[cls_name],
                "part_desc": desc,
                "rgb_path": r_path,
                "mask_path": m_path,
                # optional: small object the hand holds, painted away by FLUX before the paste
                "obj_mask_path": (lambda p: p if os.path.exists(p) else None)(
                    os.path.join(masks_dir, "objects", f"{hand_id}.png")),
                "ref_path": ref_p,
                "size_factor": STUD_SIZE.get(stud_length(cls_name), 1.0),
                "studs": stud_length(cls_name),
                "seed": 1000 + len(tasks),
            })
    if target > 0 and len(tasks) > target:
        keep = set(rnd.sample(range(len(tasks)), target))
        tasks = [t for i, t in enumerate(tasks) if i in keep]
    print(f"{len(tasks)} images planned")

    # 4. hand landmarks (computed locally once per frame; the GPU worker does not need mediapipe)
    lm_cache = {}
    for t in tasks:
        if t["rgb_path"] not in lm_cache:
            lm_cache[t["rgb_path"]] = detect_hand_landmarks(t["rgb_path"])
        t["landmarks"] = lm_cache[t["rgb_path"]]
        if t["landmarks"] is None:
            print(f"[warn] no hand landmarks for {t['out_stem']} -> no finger occlusion")

    # 5. 1x1 bricks only where the held object is small next to the palm (and a hand was found):
    #    covering a big coin / hair clip blew the 1x1 up to an unreal size (2026-12-02)
    ratio_cache, kept = {}, []
    for t in tasks:
        if t["studs"] == 1 and t.get("obj_mask_path"):
            if t["rgb_path"] not in ratio_cache:
                ratio_cache[t["rgb_path"]] = object_palm_ratio(t["obj_mask_path"], t["landmarks"])
            r = ratio_cache[t["rgb_path"]]
            if r is None or r > MAX_OBJ_RATIO_1X1:
                continue
        kept.append(t)
    if len(kept) < len(tasks):
        print(f"1x1: skipped {len(tasks) - len(kept)} images on photos with a big object / no hand")
    return kept


def object_palm_ratio(obj_mask_path, landmarks):
    """Held object's long side / palm length (wrist -> middle-finger knuckle), or None."""
    if landmarks is None:
        return None
    import cv2
    import numpy as np
    o = cv2.imdecode(np.fromfile(obj_mask_path, np.uint8), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(o)
    if len(xs) == 0:
        return None
    h, w = o.shape
    palm = np.hypot((landmarks[0][0] - landmarks[9][0]) * w, (landmarks[0][1] - landmarks[9][1]) * h)
    return (max(np.ptp(xs), np.ptp(ys)) + 1) / max(palm, 1.0)


_HAND_DETECTOR = None


def detect_hand_landmarks(rgb_path):
    """21 MediaPipe hand landmarks as [(x, y, z)] normalised, or None."""
    global _HAND_DETECTOR
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if _HAND_DETECTOR is None:
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(PROJECT_ROOT / "notebooks" / "hand_landmarker.task")),
            num_hands=1,
            min_hand_detection_confidence=0.1,
        )
        _HAND_DETECTOR = vision.HandLandmarker.create_from_options(opts)
    res = _HAND_DETECTOR.detect(mp.Image.create_from_file(rgb_path))
    if not res.hand_landmarks:
        return None
    return [(p.x, p.y, p.z) for p in res.hand_landmarks[0]]


def read_bytes(path):
    """File contents as bytes (sent to the Modal worker)."""
    with open(path, "rb") as f:
        return f.read()


def select_tasks(pilot_limit, per_mask, source, target, only="", out_dir="",
                 rgb_dir="", masks_dir="", dataset_dir="", classes="", frames=""):
    """build_tasks + optional filter to some stems (`only`) + optional other output folder."""
    dirs = dict(rgb_dir=rgb_dir, masks_dir=masks_dir, dataset_dir=dataset_dir, classes=classes,
                frames=frames)
    if only:
        # same plan (same seeds) as the full run, then keep only the asked images
        # pass the same --per-mask / --target as the original run (v1 used --target 3000)
        tasks = build_tasks(0, per_mask, source, target, **dirs)
        p = Path(only) if os.path.isabs(only) else PROJECT_ROOT / only
        if p.is_dir():
            names = {os.path.splitext(f)[0] for f in os.listdir(p)}
        else:
            names = {s.strip() for s in only.split(",") if s.strip()}
        tasks = [t for t in tasks if t["out_stem"] in names]
        print(f"--only: {len(tasks)} of {len(names)} requested images found in the plan")
    else:
        tasks = build_tasks(pilot_limit, per_mask, source, target if pilot_limit == 0 else 0, **dirs)
    if out_dir:
        base = resolve_dir(dataset_dir, DATA_DIR / "synthetic_dataset") / out_dir
        os.makedirs(base / "images", exist_ok=True)
        os.makedirs(base / "labels", exist_ok=True)
        for t in tasks:
            t["out_img_path"] = str(base / "images" / f"{t['out_stem']}.png")
            t["out_lbl_path"] = str(base / "labels" / f"{t['out_stem']}.txt")
    return tasks


@app.local_entrypoint()
def main(pilot_limit: int = 3, per_mask: int = 1, overwrite: bool = False, source: str = "cad",
         target: int = 0, only: str = "", out_dir: str = "",
         rgb_dir: str = "", masks_dir: str = "", dataset_dir: str = "", classes: str = "",
         frames: str = ""):
    """
    `modal run` entry point: plan locally, send the tasks to the GPU workers, save the results.
    Options (Modal turns pilot_limit into --pilot-limit etc.):
      pilot_limit > 0 : only the first N masks (one reference each)
      pilot_limit = 0 : all masks; `--target 3000` for ~3000 images, or `per_mask` refs per mask
                        (0 = every combination)
      only            : regenerate just these images of the --target 3000 plan: a folder (its
                        image names are used) or comma-separated stems, e.g.
                        --only data/synthetic_dataset/rejected/images --out-dir zoom_test
      out_dir         : write into <dataset>/<out_dir>/ instead of the dataset itself
      rgb_dir         : hand photos folder   (default rgb/)
      masks_dir       : grip masks folder    (default data/masks/), same file names as the photos
      dataset_dir     : output dataset folder (default data/synthetic_dataset/)
      classes         : only these classes, e.g. --classes 3039,3005 (top up weak classes)
      frames          : only photos whose name starts with these prefixes (a new batch), e.g.
                        --frames "WhatsApp Image 2026-12-02"
    """
    tasks = select_tasks(pilot_limit, per_mask, source, target, only, out_dir,
                         rgb_dir, masks_dir, dataset_dir, classes, frames)
    out_root = resolve_dir(dataset_dir, DATA_DIR / "synthetic_dataset")
    if not overwrite:
        tasks = [t for t in tasks if not (os.path.exists(t["out_img_path"]) and os.path.exists(t["out_lbl_path"]))]
        # images already judged bad (moved to <dataset>/rejected/images) are not made again
        rej = out_root / "rejected" / "images"
        tasks = [t for t in tasks if not (rej / f"{t['out_stem']}.png").exists()]
    print(f"Running generation for {len(tasks)} images on Modal...")
    # cost check: about $0.009 per image (A100); stop a run with `modal app stop <app id>`

    model = LegoInpainter()
    args = [
        (read_bytes(t["rgb_path"]), read_bytes(t["mask_path"]), read_bytes(t["ref_path"]),
         t["part_desc"], t["seed"], t["size_factor"], t["landmarks"], t["studs"],
         read_bytes(t["obj_mask_path"]) if t.get("obj_mask_path") else None)
        for t in tasks
    ]
    n_remove = sum(1 for t in tasks if t.get("obj_mask_path"))
    if n_remove:
        print(f"{n_remove} images have a held object: the part covers it, FLUX repaints what peeks out")
    quality_csv = (out_root / out_dir if out_dir else out_root) / "quality.csv"
    new_file = not quality_csv.exists()
    with open(quality_csv, "a") as qf:
        if new_file:
            qf.write("out_stem,class,change\n")
        # starmap runs the tasks on up to MAX_GPUS containers and yields results in task order;
        # every image is saved right away, so a stopped run keeps what it already made
        for t, (png, bbox, change) in zip(tasks, model.generate_single.starmap(args)):
            if png is None or bbox is None:
                print(f"[fail] {t['out_stem']}")
                continue
            with open(t["out_img_path"], "wb") as f:
                f.write(png)
            xc, yc, bw, bh = bbox
            with open(t["out_lbl_path"], "w") as f:
                f.write(f"{t['cls_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            qf.write(f"{t['out_stem']},{t['part_desc']},{change:.1f}\n")
            qf.flush()
            print(f"Saved: {t['out_stem']}  (change={change:.1f})")


if __name__ == "__main__":
    # Local, GPU-free preview of the paste step: python notebooks/generate_synthetic_lego.py --preview 3
    # Each preview image = [pasted part | the same with the FLUX areas coloured]:
    #   magenta = ring FLUX repaints, orange = leftover of the real object, cyan = harmonize area,
    #   yellow square = zoom-in crop FLUX will see
    import argparse
    import numpy as np
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=int, default=3)
    ap.add_argument("--source", default="cad", choices=["cad", "renders"])
    ap.add_argument("--only", default="", help="folder or comma-separated stems (see main)")
    ap.add_argument("--rgb-dir", default="", help="hand photos folder (default rgb/)")
    ap.add_argument("--masks-dir", default="", help="masks folder (default data/masks/)")
    ap.add_argument("--out", default=str(DATA_DIR / "debug_overlays" / "paste_preview"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # preview never writes into a dataset: point build_tasks' output folders at the preview dir
    for t in select_tasks(a.preview, 1, a.source, 3000, a.only, rgb_dir=a.rgb_dir,
                          masks_dir=a.masks_dir, dataset_dir=os.path.join(a.out, "_unused"))[:a.preview]:
        prep = prepare_inputs(read_bytes(t["rgb_path"]), read_bytes(t["mask_path"]),
                              read_bytes(t["ref_path"]), t["seed"], t["size_factor"], t["landmarks"],
                              t["studs"], obj_mask_bytes=read_bytes(t["obj_mask_path"])
                              if t.get("obj_mask_path") else None)
        if prep is None:
            print(f"[fail] {t['out_stem']}")
            continue
        _, pasted, _, inpaint, harmonize, colour, leftover = prep
        vis = pasted.copy()
        vis[harmonize > 0] = (0.75 * vis[harmonize > 0] + 0.25 * np.array([0, 255, 255])).astype(np.uint8)
        if leftover is not None:  # orange = pre-filled leftover of the real object (low-strength FLUX)
            vis[leftover > 0] = (0.6 * vis[leftover > 0] + 0.4 * np.array([255, 140, 0])).astype(np.uint8)
        vis[inpaint > 0] = (0.6 * vis[inpaint > 0] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
        box = zoom_box(prep[2], inpaint)
        if box is not None:  # yellow square = zoom-in crop FLUX will see
            import cv2
            x0, y0, side = box
            cv2.rectangle(vis, (x0, y0), (x0 + side - 1, y0 + side - 1), (255, 255, 0), 2)
        Image.fromarray(np.concatenate([pasted, vis], 1)).save(os.path.join(a.out, f"{t['out_stem']}.jpg"))
        print("preview:", t["out_stem"])
