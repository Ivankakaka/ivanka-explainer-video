"""Build clean base map layers for shot 04 from the user's map (images/3.webp).

Outputs (in map coordinates, 1671x941):
  base_clean.png      panels/banners/callouts/太原/土门关/平原 removed, 常山 original (blue)
  base_clean_red.png  same, with 常山 recoloured to rebel red
"""
import sys
import numpy as np
import cv2
from PIL import Image

src, outdir = sys.argv[1], sys.argv[2]
img = np.array(Image.open(src).convert("RGB")).astype(np.float32)
H, W, _ = img.shape

# Boxes to remove (x0, y0, x1, y1)
REMOVE = {
    "anshi_card": (45, 22, 372, 168),
    "top_banner": (412, 22, 1278, 114),
    "timeline": (32, 178, 458, 502),
    "tumen_callout": (572, 192, 854, 312),
    "fanyang_callout": (1342, 128, 1582, 212),
    "changshan_callout": (1110, 316, 1360, 412),
    "luoyang_callout": (350, 526, 642, 612),
    "tongguan_callout": (124, 768, 320, 824),
    "bottom_banner": (386, 764, 1214, 915),
    "legend": (1226, 512, 1648, 893),
    "taiyuan": (630, 315, 762, 458),
    "tumen": (822, 368, 928, 475),
    "pingyuan": (1095, 425, 1225, 551),
}

mask = np.zeros((H, W), np.uint8)
for x0, y0, x1, y1 in REMOVE.values():
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
# pointer lines of callouts (潼关 pointer, 常山 pointer)
cv2.fillPoly(mask, [np.array([(249, 723), (204, 780), (240, 780)], np.int32)], 255)
cv2.polylines(mask, [np.array([(249, 723), (204, 780), (240, 780)], np.int32)], True, 255, 7)
cv2.line(mask, (1097, 408), (1195, 368), 255, 9)
cv2.line(mask, (1296, 204), (1356, 186), 255, 11)

CITY = {"taiyuan", "tumen", "pingyuan"}
panel = np.zeros((H, W), np.uint8)
for k, (x0, y0, x1, y1) in REMOVE.items():
    if k not in CITY:
        cv2.rectangle(panel, (x0, y0), (x1, y1), 255, -1)
mask = np.maximum(mask, cv2.dilate(panel, np.ones((11, 11), np.uint8)))  # panel drop shadows
mask_orig_boxes = mask.copy()

# paper-only pixels: close to the dominant paper colour
lab = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
ref = np.median(lab[mask == 0].reshape(-1, 3), axis=0)
paperlike = (np.linalg.norm(lab - ref, axis=2) < 14).astype(np.float32)
valid = ((mask == 0).astype(np.float32)) * paperlike

def norm_blur(sig):
    num = cv2.GaussianBlur(img * valid[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(valid, (0, 0), sig)[..., None]
    return num / np.maximum(den, 1e-4), den

low, den = norm_blur(45)
low_wide, _ = norm_blur(160)
low = np.where(den > 0.03, low, low_wide)

# 2) paper grain: high-pass texture from the calmest paper patch, tiled with mirroring
gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
best, bxy = 1e9, None
P = 64
for y in range(30, H - P - 30, 16):
    for x in range(30, W - P - 30, 16):
        if mask[y:y + P, x:x + P].any() or paperlike[y:y + P, x:x + P].mean() < 0.97:
            continue
        s = gray[y:y + P, x:x + P].std()
        if s < best:
            best, bxy = s, (x, y)
x, y = bxy
patch = img[y:y + P, x:x + P]
hp = patch - cv2.GaussianBlur(patch, (0, 0), 6)
tile = np.concatenate([hp, hp[:, ::-1]], 1)
tile = np.concatenate([tile, tile[::-1]], 0)
reps = (H // tile.shape[0] + 1, W // tile.shape[1] + 1, 1)
grain = np.tile(tile, reps)[:H, :W]

fill = np.clip(low + 0.7 * grain, 0, 255)

# feathered blend
soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 4)
soft = np.maximum(soft, mask / 255.0)[..., None]
clean = img * (1 - soft) + fill * soft
clean_u8 = np.clip(clean, 0, 255).astype(np.uint8)

# clone a mountain patch into the 土门关 hole
tx0, ty0, tx1, ty1 = 816, 364, 934, 480
sx0, sy0 = 700, 446
src_patch = img[sy0:sy0 + (ty1 - ty0), sx0:sx0 + (tx1 - tx0)]
fm = np.zeros((ty1 - ty0, tx1 - tx0), np.float32)
cv2.rectangle(fm, (10, 10), (tx1 - tx0 - 10, ty1 - ty0 - 10), 1, -1)
fm = cv2.GaussianBlur(fm, (0, 0), 6)[..., None]
region = clean_u8[ty0:ty1, tx0:tx1].astype(np.float32)
clean_u8[ty0:ty1, tx0:tx1] = np.clip(region * (1 - fm) + src_patch * fm, 0, 255).astype(np.uint8)

# redraw the river segment that ran through 平原
t = np.linspace(0, 1, 40)
xs = 1086 + t * 168
ys = 526 - t * 92 + 6 * np.sin(t * np.pi * 3)
pts = np.stack([xs, ys], 1).astype(np.int32)
cv2.polylines(clean_u8, [pts], False, (92, 176, 226), 4, cv2.LINE_AA)
cv2.polylines(clean_u8, [pts], False, (190, 228, 245), 1, cv2.LINE_AA)
Image.fromarray(clean_u8).save(f"{outdir}/base_clean.png")

# 3) recolour 常山 (icon + label frame) from Tang blue to rebel red
x0, y0, x1, y1 = 992, 350, 1100, 452
reg = clean_u8[y0:y1, x0:x1]
hsv = cv2.cvtColor(reg, cv2.COLOR_RGB2HSV_FULL).astype(np.int32)
h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
blue = (h > 120) & (h < 190) & (s > 60)          # HSV_FULL hue 0-255; blue ~150-170
hsv[..., 0] = np.where(blue, (h + 103) % 256, h)  # ~215deg -> ~360deg (red)
hsv[..., 1] = np.where(blue, np.minimum(255, s * 1.05), s)
hsv[..., 2] = np.where(blue, np.minimum(255, v * 1.08), v)
red = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL)
clean_red = clean_u8.copy()
clean_red[y0:y1, x0:x1] = red
Image.fromarray(clean_red).save(f"{outdir}/base_clean_red.png")
print("grain patch", bxy, "std", round(best, 2))
