# BrickVision

BrickVision detects which LEGO part a person is holding. It is trained on synthetic images: real photos of a hand, with a LEGO part painted between the fingers by a generative model (FLUX.1-Fill-dev).

## Classes

| id | Class folder | Part |
|---|---|---|
| 0 | `2456_Brick_2_x_6` | Brick 2×6 |
| 1 | `3003_Brick_2_x_2` | Brick 2×2 |
| 2 | `3004_Brick_1_x_2` | Brick 1×2 |
| 3 | `3005_Brick_1_x_1` | Brick 1×1 |
| 4 | `3010_Brick_1_x_4` | Brick 1×4 |
| 5 | `3022_Plate_2_x_2` | Plate 2×2 |
| 6 | `3039_Slope_45_2_x_2` | Slope 45° 2×2 |
| 7 | `3710_Plate_1_x_4` | Plate 1×4 |
| 8 | `3795_Plate_2_x_6` | Plate 2×6 |
| 9 | `51739_Wedge_Plate_2_x_4` | Wedge Plate 2×4 |

The ids come from the sorted folder names in `data/cad_references/`. The same list is in each dataset's `classes.txt`.

## Folder layout

```
rgb_v2/                      v2 hand photos: a hand pinching a small object (145 photos)
notebooks/
  _segmentation.ipynb        reference download + grip / object masks (Grounding DINO + SAM + MediaPipe)
  generate_synthetic_lego.py the generator (Modal + FLUX.1-Fill-dev)
  03_baseline_and_eda.ipynb  EDA + ConvNeXt-Tiny baseline (synthetic train, real test)
  hand_landmarker.task       MediaPipe hand model
data/
  cad_references/<class>/    part pictures (127): Rebrickable photos + CAD screenshots
  cad_exclude.txt            part pictures not to use (artefacts)
  masks_v2/                  v2 grip masks, objects/ = held-object masks, masks_exclude.txt
  debug_overlays_v2/         check pictures for the v2 masks
  synthetic_dataset_v2/      THE dataset (see below)
  real_test/<class>/         real photos of the parts (+ a box .txt per photo), for testing on real images
reports/real_test_boxes/     check pictures of the real-test boxes
runs/                        trained model weights (not in git)
presentations/               project slides; midterm_results/ = figures + tables from the baseline notebook
v1_demo/                     v1, kept only as a demo of the problems (not for training)
  rgb/                       old 224 px hand frames
  masks/                     v1 grip masks + masks_exclude.txt
  debug_overlays/            check pictures for the v1 masks
  synthetic_dataset/         the v1 images (2,876)
  render_ldraw_parts.py      3D renders of the parts from LDraw (tried in v1; needs the LDraw
                             library from library.ldraw.org in data/ldraw_download/ldraw)
```

## Getting the large files

The repo holds the code, the hand photos, the masks, the part pictures and the real test photos. The files that are too big for git are attached as zips to the **[GitHub Release `midterm`](https://github.com/kristina-asner/BrickVision/releases)**. Unzip each one into the project root (the zips already contain their folder paths):

| Zip | Unzips to | What it is |
|---|---|---|
| `synthetic_dataset_v2.zip` (1.6 GB) | `data/synthetic_dataset_v2/` | the training dataset: 1,149 images + labels, `classes.txt`, `quality.csv` |
| `convnext_tiny_baseline.zip` (106 MB) | `runs/convnext_tiny_baseline/` | trained baseline weights (`best.pt`) + `history.csv` |
| `v1_demo_generated.zip` (232 MB) | `v1_demo/synthetic_dataset/`, `v1_demo/debug_overlays/` | v1 demo images (not used for training) |

The 4,492 images rejected in the hand review (3.1 GB) are not uploaded.

## Pipeline

1. **Photos.** Take photos of a hand pinching a small object (a coin, a pushpin, …) between the thumb and index finger, and put them in `rgb_v2/`.
2. **Masks** (last cell of `_segmentation.ipynb`, CPU):
   - Grounding DINO finds the small object and SAM makes its pixel mask (`masks_v2/objects/`).
   - The mask grown by 25 % is the grip mask (`masks_v2/<name>.png`).
   - Check `debug_overlays_v2/` and put bad photos in `masks_v2/masks_exclude.txt`.
3. **Generation** (`generate_synthetic_lego.py`; planning runs locally, FLUX runs on a Modal A100):
   - The part picture is cut out of its background.
   - MediaPipe finds the hand. The part is sized from the palm length (×1.4) and made big enough to cover the held object.
   - The held object is erased with `cv2.inpaint`, then the part is pasted on top. The front fingers are put back over it and a contact shadow is added.
   - FLUX-Fill repaints only a thin ring around the part, the finger contacts, and any bits of the old object that still show (at low strength). Small parts are zoomed in first, so FLUX works on them at full resolution.
   - The YOLO label is the box of the pasted part.
4. **Review.** Look through the images by eye and move bad ones (with their labels) to `rejected/`. The generator never makes a rejected image again.

## Dataset: `data/synthetic_dataset_v2/`

The dataset is too big for GitHub (1.6 GB), so it is **not in this repo**. Get it from the release (see "Getting the large files" above). It is also on Hugging Face as a private dataset: [kristinasner/brickvision-synthetic-v2](https://huggingface.co/datasets/kristinasner/brickvision-synthetic-v2) (images, labels, classes.txt; the rejected images are not uploaded). To download it into `data/synthetic_dataset_v2/`, log in first with `hf auth login`, then run:

```bash
.venv\Scripts\hf.exe download kristinasner/brickvision-synthetic-v2 --repo-type dataset --local-dir data/synthetic_dataset_v2
```

The repo holds everything needed to make the dataset again: photos, masks, part pictures and code.

```
images/      PNG images
labels/      YOLO labels: "<class id> <x_center> <y_center> <width> <height>" (0..1)
rejected/    images + labels judged bad by hand review (kept, not deleted)
classes.txt  class names in id order
quality.csv  per image: how much FLUX changed the inside of the part (high = part redrawn)
```

File names are `<photo name>__<class folder>__<reference picture id>.png`, so you can see which photo and which part picture each image came from.

State on 2026-12-03, after the final hand review:

| Class | Images |
|---|---|
| 3003 Brick 2×2 | 150 |
| 3022 Plate 2×2 | 140 |
| 3004 Brick 1×2 | 137 |
| 3005 Brick 1×1 | 130 |
| 2456 Brick 2×6 | 115 |
| 3795 Plate 2×6 | 111 |
| 51739 Wedge Plate 2×4 | 99 |
| 3039 Slope 2×2 | 98 |
| 3010 Brick 1×4 | 90 |
| 3710 Plate 1×4 | 79 |
| **Total** | **1,149** |

About 3,400 images were generated. Two thirds were rejected in review, mostly for:
- blurry "ghost" halos around the part;
- see-through parts;
- a white strip under the part (from some screenshots);
- fake text;
- doubled parts;
- parts floating away from the fingers.

### Train / test note
Many images share the same hand photo. When you split into train and validation, **split by photo** (the part of the file name before `__`), not by image. Otherwise the validation set contains near-copies of training images. Use `data/real_test/` (real photos) to check how the model does on real images.

## How to run

Use the project venv (`.venv\Scripts\python.exe`, `.venv\Scripts\modal.exe`). Modal needs:
- the secret `huggingface`, with a token that can download FLUX.1-Fill-dev;
- the volume `brickvision-hf-cache`, which holds the weights.

```bash
# free local preview of the paste step (no GPU) -> data/debug_overlays_v2/paste_preview/
.venv\Scripts\python.exe notebooks/generate_synthetic_lego.py --preview 6 --rgb-dir rgb_v2 --masks-dir data/masks_v2

# 3 pilot images on Modal
.venv\Scripts\modal.exe run notebooks/generate_synthetic_lego.py --rgb-dir rgb_v2 --masks-dir data/masks_v2 --dataset-dir data/synthetic_dataset_v2

# a new batch of photos, 10 parts per photo
.venv\Scripts\modal.exe run notebooks/generate_synthetic_lego.py --pilot-limit 0 --per-mask 10 \
    --rgb-dir rgb_v2 --masks-dir data/masks_v2 --dataset-dir data/synthetic_dataset_v2 \
    --frames "WhatsApp Image 2026-12-03"
```

Other options:
- `--classes 3039,3710`: only these classes (to top up weak classes).
- `--only <folder>`: exactly the images named in that folder.
- `--target N`: about N images in total.

Cost: about **$0.009 per generated image** (A100, up to 4 containers in parallel). Since about two thirds were rejected, each kept image cost about $0.03. To stop a run: `modal app stop <app id>`.

## Lessons learned (tuning history)

The dated comments next to the constants at the top of `generate_synthetic_lego.py` explain each value. In short:

- **Low-resolution frames (v1, 224 px) do not work.** Parts come out tiny and blurry, which is why v2 uses sharp photos.
- **FLUX should repaint as little as possible.** It should only touch the ring around the part. A full repaint redraws the part's shape or invents extra fingers.
- **Erasing the held object.** `cv2.inpaint` followed by a low-strength FLUX pass (0.35) works. At 0.6, FLUX paints the object back.
- **Brick 1×1 only goes on photos where the held object is small** (object ≤ 0.45 × palm length). Otherwise, covering the object makes a giant 1×1.
- **Some part pictures always give artefacts.** These are transparent colours and some underside screenshots; they are listed in `data/cad_exclude.txt`.
