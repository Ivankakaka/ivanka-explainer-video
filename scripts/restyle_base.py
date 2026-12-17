"""Apply 统一绘图规范 V1.3 §3 to the cleaned base maps.

- keep only 太行山 mountains; delete all other mountain motifs
- 太行山: low-saturation grey-green, ~65% visual opacity
- paper: less yellow (米白)
usage: restyle_base.py <build_dir>
"""
import sys

import cv2
import numpy as np
from PIL import Image

build = sys.argv[1]

TAIHANG = np.array([(870, 108), (1112, 108), (1102, 300), (1002, 352), (996, 470), (962, 520),
                    (902, 600), (680, 600), (680, 482), (760, 382), (800, 250)], np.int32)
PROTECT = [  # city icons + labels + map text (map coords)
    (1158, 116, 1340, 274), (995, 352, 1097, 450), (890, 510, 994, 612), (814, 626, 910, 714),
    (654, 628, 752, 722), (495, 628, 604, 754), (346, 643, 450, 754), (216, 622, 304, 722),
    (36, 603, 160, 740),
    (465, 400, 578, 497),      # 唐
    (885, 195, 995, 370),      # 太行山
    (692, 572, 795, 618),      # 黄河
    (1480, 340, 1620, 400),    # 渤海
]


def restyle(src, dst):
    img = np.array(Image.open(src).convert("RGB"))
    H, W, _ = img.shape
    f = img.astype(np.float32)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL)

    protect = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in PROTECT:
        protect[y0:y1, x0:x1] = 1
    m = 28
    protect[:m, :] = protect[-m:, :] = 1
    protect[:, :m] = protect[:, -m:] = 1

    water = (hsv[..., 0] > 130) & (hsv[..., 0] < 175) & (hsv[..., 1] > 50)
    ref = np.median(lab[(protect == 0) & ~water].reshape(-1, 3), axis=0)
    dist = np.linalg.norm(lab - ref, axis=2)
    paper = dist < 9
    mountain = (dist >= 9) & ~water & (protect == 0)
    mountain = cv2.dilate(mountain.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    mountain &= (protect == 0) & ~water

    inside = np.zeros((H, W), np.uint8)
    cv2.fillPoly(inside, [TAIHANG], 1)
    inside = inside.astype(bool)

    # paper fill (smooth colour from paper pixels + grain from the source paper)
    valid = (paper & ~mountain).astype(np.float32)
    num = cv2.GaussianBlur(f * valid[..., None], (0, 0), 30)
    den = cv2.GaussianBlur(valid, (0, 0), 30)[..., None]
    fill = num / np.maximum(den, 1e-4)
    num2 = cv2.GaussianBlur(f * valid[..., None], (0, 0), 120)
    den2 = cv2.GaussianBlur(valid, (0, 0), 120)[..., None]
    fill = np.where(den > 0.03, fill, num2 / np.maximum(den2, 1e-4))
    grain = (f - cv2.GaussianBlur(f, (0, 0), 3)) * valid[..., None]
    grain_fill = cv2.GaussianBlur(grain, (0, 0), 0.8)
    paper_fill = np.clip(fill + 0.6 * grain_fill.mean(axis=2, keepdims=True), 0, 255)

    out = f.copy()
    # delete non-太行 mountains
    kill = (mountain & ~inside).astype(np.float32)
    kill = np.maximum(kill, cv2.GaussianBlur(kill, (0, 0), 1.5))[..., None]
    out = out * (1 - kill) + paper_fill * kill

    # 太行山: desaturate toward grey-green, then 65% over paper
    keep = (mountain & inside).astype(np.float32)
    keep = cv2.GaussianBlur(keep, (0, 0), 1.2)[..., None]
    hsv_f = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    hsv_f[..., 1] *= 0.55
    hsv_f[..., 0] = np.where(keep[..., 0] > 0, 0.7 * hsv_f[..., 0] + 0.3 * 75, hsv_f[..., 0])  # pull hue to grey-green
    toned = cv2.cvtColor(np.clip(hsv_f, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB_FULL).astype(np.float32)
    toned = 0.65 * toned + 0.35 * paper_fill
    out = out * (1 - keep) + toned * keep

    # paper: reduce yellow (chroma) by ~35% on paper-like pixels
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    lab2 = cv2.cvtColor(out_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    pmask = (np.linalg.norm(lab2 - ref, axis=2) < 16) & (protect[..., None].squeeze() == 0) | \
            ((np.linalg.norm(lab2 - ref, axis=2) < 16) & (protect == 1))
    pm = cv2.GaussianBlur(pmask.astype(np.float32), (0, 0), 2)[..., None]
    lab3 = lab2.copy()
    lab3[..., 1:] = 128 + (lab2[..., 1:] - 128) * 0.62
    lab3[..., 0] = np.minimum(255, lab2[..., 0] * 1.015)
    lab_mix = lab2 * (1 - pm) + lab3 * pm
    final = cv2.cvtColor(np.clip(lab_mix, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    Image.fromarray(final).save(dst)


restyle(f"{build}/base_clean.png", f"{build}/base_v13.png")
restyle(f"{build}/base_clean_red.png", f"{build}/base_v13_red.png")
print("ok")
