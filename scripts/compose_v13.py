"""Shot 04 key frames, following 历史战役地图分镜_统一绘图规范_V1.3.

usage: compose_v13.py <build_dir> <images_dir> <out_dir> [--guides]
"""
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

build, images, out = sys.argv[1:4]
GUIDES = "--guides" in sys.argv

# ------------------------------------------------------------------ spec constants
OUT_W, OUT_H = 1920, 1080
SAFE_X0, SAFE_X1 = 96, 1824              # 横版 5%
SAFE_Y0, SAFE_Y1 = 54, 1026
SUB_BOTTOM = 972                          # 字幕底板最低点 ≤ 90% 高度
SUB_RGBA = (101, 69, 47, 191)             # #65452F, 75%
RED = (195, 39, 27)                       # 叛军 #C3271B
BLUE = (28, 80, 153)                      # 唐军 #1C5099
RED_DARK = (120, 22, 14)
LABEL_BG = (248, 238, 214, 245)           # 米黄底板
WHITE = (255, 255, 255)

SS = int(os.environ.get("SS", "2"))
W, H = OUT_W * SS, OUT_H * SS
# 霞鹜文楷 (LXGW WenKai, OFL): Bold for calligraphic accents, Regular for bottom subtitles (规范 §11).
# Bold was last published in release v1.330; Regular from the latest release.
_KAI_DIRS = [os.environ.get("KAI_DIR", ""),
             os.path.expanduser("~/Projects/fonts"),          # shared font folder for all projects
             "/usr/share/fonts/truetype/lxgw-wenkai"]


def _find_kai(name):
    for d in _KAI_DIRS:
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise SystemExit(f"{name} not found: put it in ~/Projects/fonts/ or set KAI_DIR "
                     "(download: https://github.com/lxgw/LxgwWenKai/releases)")


KAI = _find_kai("LXGWWenKai-Bold.ttf")
KAI_REG = _find_kai("LXGWWenKai-Regular.ttf")   # 底部字幕 (规范 §11)

# 思源黑体 Bold: 压暗屏幕大字、地点名称/备注、重要行动说明 (规范 §11). Never Droid Sans Fallback.
_HEI_CANDIDATES = [
    (os.environ.get("HEI_FONT", ""), 0),
    (os.path.expanduser("~/Projects/fonts/SourceHanSansCN-Bold.otf"), 0),   # shared font folder
    ("/usr/share/fonts/opentype/source-han-sans/SourceHanSansCN-Bold.otf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),   # index 2 = Simplified Chinese
]


def _find_hei():
    for path, idx in _HEI_CANDIDATES:
        if path and os.path.exists(path):
            return path, idx
    raise SystemExit("思源黑体 Bold not found: install fonts-noto-cjk or set HEI_FONT=/path/SourceHanSansCN-Bold.otf")


HEI, HEI_IDX = _find_hei()

# map (1671x941) -> screen transform: crop the old frame, pan right so text clears the safe area
C = 30
K1 = OUT_W / 1671
OX, OY = 87, 34


def font(size, bold=True):
    """楷体 (霞鹜文楷): bold=False -> Regular (subtitles)."""
    return ImageFont.truetype(KAI if bold else KAI_REG, int(size * SS))


def hei(size):
    """思源黑体 Bold for screen titles, place names/notes and action plates."""
    return ImageFont.truetype(HEI, int(size * SS), index=HEI_IDX)


def S(x, y):
    """map coords -> canvas (supersampled) coords"""
    return (((x - C) * K1 + OX) * SS, ((y - C) * K1 + OY) * SS)


def Sbox(x0, y0, x1, y1):
    a, b = S(x0, y0), S(x1, y1)
    return tuple(int(round(v)) for v in (*a, *b))


# ------------------------------------------------------------------ base canvas
def move_bohai(arr):
    """Move the 渤海 label 82px left so it sits inside the text safe area."""
    x0, y0, x1, y1 = 1484, 338, 1618, 402
    reg = arr[y0:y1, x0:x1].copy()
    lab = cv2.cvtColor(reg, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    sea = np.median(lab.reshape(-1, 3), axis=0)
    dev = np.linalg.norm(lab - sea, axis=2)
    text = (dev > 14).astype(np.uint8)                       # strokes + white halo
    text = cv2.morphologyEx(text, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    text = cv2.dilate(text, np.ones((5, 5), np.uint8))
    inp = cv2.inpaint(reg, text * 255, 5, cv2.INPAINT_TELEA)
    arr[y0:y1, x0:x1] = inp
    dx = -82
    tgt = arr[y0:y1, x0 + dx:x1 + dx]
    soft = cv2.GaussianBlur(text.astype(np.float32), (0, 0), 0.8)[..., None]
    arr[y0:y1, x0 + dx:x1 + dx] = (tgt * (1 - soft) + reg * soft).astype(np.uint8)
    return arr


def build_canvas(name):
    arr = np.array(Image.open(f"{build}/{name}").convert("RGB"))
    arr = move_bohai(arr)
    inner = arr[C:-C, C:-C].copy()
    # clear leftover corner ornament bits of the old frame
    h, w, _ = inner.shape
    cs = 40
    for (ys, xs, sy, sx) in [(slice(0, cs), slice(0, cs), slice(cs, 2 * cs), slice(cs, 2 * cs)),
                             (slice(0, cs), slice(w - cs, w), slice(cs, 2 * cs), slice(w - 2 * cs, w - cs)),
                             (slice(h - cs, h), slice(0, cs), slice(h - 2 * cs, h - cs), slice(cs, 2 * cs)),
                             (slice(h - cs, h), slice(w - cs, w), slice(h - 2 * cs, h - cs), slice(w - 2 * cs, w - cs))]:
        patch = inner[sy, sx]
        if inner[ys, xs].mean(axis=(0, 1))[2] < 200 and patch.mean(axis=(0, 1))[2] < 200:
            continue                       # water in this corner: leave it
        inner[ys, xs] = cv2.GaussianBlur(patch, (0, 0), 2)
    sw, sh = round(inner.shape[1] * K1 * SS), round(inner.shape[0] * K1 * SS)
    big = cv2.resize(inner, (sw, sh), interpolation=cv2.INTER_LANCZOS4)
    pl, pt = OX * SS, OY * SS
    pr = max(0, W - pl - sw)
    pb = max(0, H - pt - sh)
    big = cv2.copyMakeBorder(big, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    big = big[:H, :W]
    canvas = Image.fromarray(big).convert("RGBA")
    draw_frame(canvas)
    return canvas


ORNAMENT = Image.open(f"{images}/3.webp").convert("RGBA").crop((1671 - 66, 0, 1671, 66))  # top-right corner


def draw_frame(canvas):
    d = ImageDraw.Draw(canvas)
    o, i = 11 * SS, 27 * SS
    d.rectangle((o, o, W - o, H - o), outline=(140, 62, 22), width=int(3 * SS))
    d.rectangle((i, i, W - i, H - i), outline=(176, 110, 64), width=int(1.4 * SS))
    orn = ORNAMENT.resize((int(66 * K1 * SS), int(66 * K1 * SS)), Image.LANCZOS)
    ow = orn.width
    canvas.alpha_composite(orn, (W - ow, 0))
    canvas.alpha_composite(orn.transpose(Image.FLIP_LEFT_RIGHT), (0, 0))
    canvas.alpha_composite(orn.transpose(Image.FLIP_TOP_BOTTOM), (W - ow, H - ow))
    canvas.alpha_composite(orn.transpose(Image.ROTATE_180), (0, H - ow))


# ------------------------------------------------------------------ title card (expanded)
def build_title_card(year_note=False):
    src = Image.open(f"{images}/1.webp").convert("RGBA")
    if not year_note:                      # title + red underline only
        return src
    a = np.array(src)
    top = a[:700]
    band = a[700:740]
    tiles = [band if k % 2 == 0 else band[::-1] for k in range(10)]   # even count -> seamless
    bottom = a[700:]
    card = np.concatenate([top] + tiles + [bottom], 0)
    img = Image.fromarray(card)
    d = ImageDraw.Draw(img)
    # 年份备注: 黑色细横线 + 小端点 + 两行楷体
    y = 772
    x0, x1 = 330, 1450
    d.line((x0, y, x1, y), fill=(34, 26, 20, 255), width=5)
    for x in (x0, x1):
        d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=(34, 26, 20, 255))
    f1 = ImageFont.truetype(KAI, 112)
    f2 = ImageFont.truetype(KAI, 100)
    for text, f, cy in (("天宝十四载（755年）", f1, 900), ("安禄山范阳起兵 · 叛军南下", f2, 1040)):
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        d.text(((x0 + x1) / 2 - (r - l) / 2 - l, cy - (b - t) / 2 - t), text, font=f, fill=(58, 36, 22, 255))
    return img


TITLE_CARD = build_title_card()
LEGEND = Image.open(f"{images}/2.webp").convert("RGBA")
TITLE_W = 470
LEGEND_W = 250


def paste_card(canvas, card, width, xy, shadow=True):
    c = card.resize((int(width * SS), int(card.height * width * SS / card.width)), Image.LANCZOS)
    if shadow:
        sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        blk = Image.new("RGBA", c.size, (30, 15, 5, 255))
        blk.putalpha(c.split()[3].point(lambda v: v * 0.35))
        sh.alpha_composite(blk, (int(xy[0] * SS + 4 * SS), int(xy[1] * SS + 6 * SS)))
        canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(5 * SS)))
    canvas.alpha_composite(c, (int(xy[0] * SS), int(xy[1] * SS)))
    return c.size[0] / SS, c.size[1] / SS


def title(canvas):
    # placed so the visible torn paper (not the transparent margin) starts at the safe line
    a = np.array(TITLE_CARD)[..., 3]
    cols = np.where(a.max(0) > 30)[0]
    rows = np.where(a.max(1) > 30)[0]
    card = TITLE_CARD.crop((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1))
    paste_card(canvas, card, TITLE_W, (SAFE_X0, SAFE_Y0))


LEGEND_H = LEGEND.height * LEGEND_W / LEGEND.width
LEGEND_XY = (SAFE_X1 - LEGEND_W, 900 - LEGEND_H)   # above the subtitle (top ≈ 908) with a gap


def legend(canvas):
    a = np.array(LEGEND)[..., 3]
    cols = np.where(a.max(0) > 30)[0]
    rows = np.where(a.max(1) > 30)[0]
    card = LEGEND.crop((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1))
    h = card.height * LEGEND_W / card.width
    paste_card(canvas, card, LEGEND_W, (SAFE_X1 - LEGEND_W, 846 - h))


SUB_SIZE = 64          # 规范 §2: 横版标准 64 px
SUB_MIN = 60           # 规范 §2: 横版最低 60 px (手机可读)
SUB_TRACK = 0.05       # 字间距 ≈ 0.05 em (规范 §2/§11: 0.14 em 过宽)


SUB_END_PUNCT = '。，.,'   # 规范 §2: a subtitle segment never ends with a period or comma

def subtitle(canvas, text, size=SUB_SIZE):
    text = text.rstrip().rstrip(SUB_END_PUNCT).rstrip()
    assert size >= SUB_MIN, f"subtitle {size}px is below the {SUB_MIN}px minimum"
    f = font(size, bold=False)          # 霞鹜文楷 Regular
    d = ImageDraw.Draw(canvas)
    track = SUB_TRACK * size * SS
    adv = [d.textlength(ch, font=f) for ch in text]
    tw = sum(adv) + track * (len(text) - 1)
    # fixed bar height from a full-height CJK glyph, so every bar matches
    _, gt, _, gb = d.textbbox((0, 0), "国", font=f)
    gh = gb - gt
    padx, pady = 28 * SS, 19 * SS
    bw, bh = tw + 2 * padx, gh + 2 * pady
    assert bw <= (SAFE_X1 - SAFE_X0) * SS, f"subtitle too long for one line, split it: {text}"
    x0 = (W - bw) / 2
    y1 = SUB_BOTTOM * SS
    y0 = y1 - bh
    lay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(lay).rectangle((x0, y0, x0 + bw, y1), fill=SUB_RGBA)        # straight corners
    canvas.alpha_composite(lay)
    x = x0 + padx
    for ch, a in zip(text, adv):
        d.text((x, y0 + pady - gt), ch, font=f, fill=WHITE)
        x += a + track


def note(canvas, text, xy, camp, anchor="mm", size=26):
    """地点备注: 米黄底 + 阵营色文字/细线框 (思源黑体 Bold)"""
    col = RED if camp == "red" else BLUE
    f = hei(size)
    d = ImageDraw.Draw(canvas)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    px, py = 14 * SS, 6 * SS
    bw, bh = (r - l) + 2 * px, (b - t) + 2 * py
    x, y = xy
    x -= {"l": 0, "m": bw / 2, "r": bw}[anchor[0]]
    y -= {"t": 0, "m": bh / 2, "b": bh}[anchor[1]]
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rectangle((x + 2 * SS, y + 3 * SS, x + bw + 2 * SS, y + bh + 3 * SS), fill=(40, 20, 10, 70))
    canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(3 * SS)))
    d.rounded_rectangle((x, y, x + bw, y + bh), 6 * SS, fill=LABEL_BG, outline=col, width=int(2 * SS))
    d.text((x + px - l, y + py - t), text, font=f, fill=col)
    check_safe((x, y, x + bw, y + bh), text)
    return (x, y, x + bw, y + bh)


def action_plate(canvas, lines, xy, camp, anchor_pt, size=32):
    """重要行动说明: 阵营实色底 + 白色思源黑体 Bold, 虚线引导线连到地点"""
    col = RED if camp == "red" else BLUE
    f = hei(size)
    d = ImageDraw.Draw(canvas)
    boxes = [d.textbbox((0, 0), s, font=f) for s in lines]
    lh = max(b - t for _, t, _, b in boxes)
    gap = 10 * SS
    tw = max(r - l for l, _, r, _ in boxes)
    px, py = 22 * SS, 14 * SS
    bw, bh = tw + 2 * px, lh * len(lines) + gap * (len(lines) - 1) + 2 * py
    x, y = xy
    # dashed leader from the place edge to the nearest plate edge
    tx = min(max(anchor_pt[0], x), x + bw)
    ty = min(max(anchor_pt[1], y), y + bh)
    dashed_line(canvas, anchor_pt, (tx, ty), col)
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rectangle((x + 3 * SS, y + 4 * SS, x + bw + 3 * SS, y + bh + 4 * SS), fill=(30, 10, 5, 90))
    canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(4 * SS)))
    d.rectangle((x, y, x + bw, y + bh), fill=col)
    cy = y + py
    for s, (l, t, r, b) in zip(lines, boxes):
        d.text((x + (bw - (r - l)) / 2 - l, cy - t), s, font=f, fill=WHITE)
        cy += lh + gap
    check_safe((x, y, x + bw, y + bh), "/".join(lines))


def dashed_line(canvas, p0, p1, col, dash=12, gap=8, width=3):
    d = ImageDraw.Draw(canvas)
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1:
        return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    s = 0
    while s < L:
        e = min(L, s + dash * SS)
        d.line((x0 + ux * s, y0 + uy * s, x0 + ux * e, y0 + uy * e), fill=col, width=int(width * SS))
        s = e + gap * SS
    r = 5 * SS
    d.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=col)


def center_text(canvas, text, cy, size, color, black_shadow=True):
    """压暗屏幕大字: 思源黑体 Bold, 白字黑影 (规范 §11: 主行约 66% 画面宽, 放画面上部)"""
    f = hei(size)
    d = ImageDraw.Draw(canvas)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    x = W / 2 - (r - l) / 2 - l
    y = cy * SS - (b - t) / 2 - t
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((x + 3 * SS, y + 4 * SS), text, font=f, fill=(0, 0, 0, 200))
    canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(4 * SS)))
    d.text((x, y), text, font=f, fill=color)
    check_safe((x + l, y + t, x + r, y + b), text)


def footnote(canvas):
    f = font(18, bold=False)
    d = ImageDraw.Draw(canvas)
    text = "注：交通联系示意，非精确行军路线"
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    x, y = SAFE_X0 * SS, SAFE_Y1 * SS - (b - t) - 4 * SS
    d.text((x - l, y - t), text, font=f, fill=(92, 62, 40))
    check_safe((x, y, x + r - l, y + b - t), text)


VIOLATIONS = []


def check_safe(box, what):
    x0, y0, x1, y1 = (v / SS for v in box)
    if x0 < SAFE_X0 - 0.5 or x1 > SAFE_X1 + 0.5 or y0 < SAFE_Y0 - 0.5 or y1 > SAFE_Y1 + 0.5:
        VIOLATIONS.append((what, tuple(round(v) for v in (x0, y0, x1, y1))))


# ------------------------------------------------------------------ geometry (map coords)
CITY_BOX = {
    "范阳": (1158, 116, 1340, 274), "常山": (995, 352, 1097, 450), "灵昌": (890, 510, 994, 612),
    "陈留": (814, 626, 910, 714), "荥阳": (654, 628, 752, 722), "洛阳": (495, 628, 604, 754),
    "陕郡": (346, 643, 450, 754), "潼关": (216, 622, 304, 722), "长安": (36, 603, 160, 740),
}
ROUTE = [(1232, 212), (1150, 300), (1045, 398), (990, 480), (942, 560),
         (860, 668), (705, 676), (550, 688), (452, 700)]
FRONT = [(398, 700), (352, 700), (312, 694)]
CHANGSHAN = (1045, 398)


def catmull(points, n=24):
    pts = [points[0]] + points + [points[-1]]
    res = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = map(np.array, pts[i - 1:i + 3])
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            res.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    res.append(np.array(points[-1], float))
    return [tuple(map(float, p)) for p in res]


route_pts = [S(*p) for p in catmull(ROUTE)]
front_pts = [S(*p) for p in catmull(FRONT, 12)]


def nearest_idx(pts, xy):
    xy = np.array(S(*xy))
    return int(np.argmin([math.hypot(*(np.array(p) - xy)) for p in pts]))


IDX_CS = nearest_idx(route_pts, CHANGSHAN)
SCALE = K1 * SS                                    # map unit -> canvas px


def stroke(layer, pts, color, width, outline=RED_DARK + (255,)):
    d = ImageDraw.Draw(layer)
    ow = width + 6 * SS
    for w_, c_ in ((ow, outline), (width, color)):
        d.line(pts, fill=c_, width=int(w_), joint="curve")
        for p in (pts[0], pts[-1]):
            r = w_ / 2
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=c_)


def arrowhead(layer, pts, color, size):
    (x0, y0), (x1, y1) = pts[-4], pts[-1]
    a = math.atan2(y1 - y0, x1 - x0)
    tip = (x1 + math.cos(a) * size * 0.9, y1 + math.sin(a) * size * 0.9)
    left = (x1 + math.cos(a + 2.4) * size, y1 + math.sin(a + 2.4) * size)
    right = (x1 + math.cos(a - 2.4) * size, y1 + math.sin(a - 2.4) * size)
    ImageDraw.Draw(layer).polygon([tip, left, right], fill=color, outline=RED_DARK + (255,), width=int(3 * SS))


def glow(layer, radius, strength=1.0):
    g = layer.filter(ImageFilter.GaussianBlur(radius))
    a = np.array(g)
    a[..., 3] = np.clip(a[..., 3] * strength, 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def route_layer(dim_after=None, gap=0):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    col = RED + (255,)
    if dim_after is None:
        stroke(lay, route_pts, col, 10 * SS)
        return lay
    stroke(lay, route_pts[:dim_after + 1], col, 10 * SS)
    south = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    stroke(south, route_pts[dim_after + gap:], col, 10 * SS)
    a = np.array(south)
    a[..., 3] = (a[..., 3] * 0.35).astype(np.uint8)
    lay.alpha_composite(Image.fromarray(a))
    return lay


def front_layer(bright=False):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    stroke(lay, front_pts, RED + (255,), (13 if bright else 10) * SS)
    arrowhead(lay, front_pts, RED + (255,), (34 if bright else 28) * SS)
    if not bright:
        return lay
    g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    g.alpha_composite(glow(lay, 14 * SS, 2.0))
    g.alpha_composite(lay)
    return g


def repaste_cities(canvas, base):
    for box_map in CITY_BOX.values():
        box = Sbox(*box_map)
        w, h = box[2] - box[0], box[3] - box[1]
        m = Image.new("L", (w, h), 0)
        ImageDraw.Draw(m).rounded_rectangle((6 * SS, 6 * SS, w - 6 * SS, h - 6 * SS), 18 * SS, fill=255)
        canvas.paste(base.crop(box), box[:2], m.filter(ImageFilter.GaussianBlur(4 * SS)))


def ring_glow(canvas, center, r0, r1, color):
    cx, cy = S(*center)
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.hypot(xx - cx, yy - cy) / SCALE
    mid, half = (r0 + r1) / 2, (r1 - r0) / 2
    a = np.exp(-((dist - mid) / half) ** 2 * 2.2) * 140
    lay = np.zeros((H, W, 4), np.uint8)
    lay[..., :3] = color
    lay[..., 3] = a.astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(lay))


def dashed_ring(canvas, center, r, color, width=6, dash=14, gap=9, rot=4):
    lay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cx, cy = S(*center)
    rr = r * SCALE
    a = rot
    while a < 360 + rot:
        d.arc((cx - rr, cy - rr, cx + rr, cy + rr), a, a + dash, fill=color, width=int(width * SS))
        a += dash + gap
    canvas.alpha_composite(glow(lay, 10 * SS, 1.5))
    canvas.alpha_composite(lay)


def grain_badge(canvas, xy):
    cx, cy = xy
    r = 20 * SS
    d = ImageDraw.Draw(canvas)
    d.ellipse((cx - r + 3 * SS, cy - r + 4 * SS, cx + r + 3 * SS, cy + r + 4 * SS), fill=(40, 20, 8, 110))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(132, 84, 38), outline=(250, 236, 205), width=int(3 * SS))
    f = font(22)
    l, t, rr, b = d.textbbox((0, 0), "粮", font=f)
    d.text((cx - (rr - l) / 2 - l, cy - (b - t) / 2 - t), "粮", font=f, fill=(252, 240, 214))


def crack(canvas, xy, angle):
    cx, cy = xy
    n = (math.cos(angle + math.pi / 2), math.sin(angle + math.pi / 2))
    t = (math.cos(angle), math.sin(angle))
    pts = [(cx + n[0] * s * SS + t[0] * (7 if i % 2 else -7) * SS,
            cy + n[1] * s * SS + t[1] * (7 if i % 2 else -7) * SS) for i, s in enumerate([-30, -15, -4, 9, 20, 32])]
    d = ImageDraw.Draw(canvas)
    d.line(pts, fill=(255, 248, 235), width=int(11 * SS), joint="curve")
    d.line(pts, fill=(60, 10, 10), width=int(6 * SS), joint="curve")


def guides(canvas):
    if not GUIDES:
        return
    d = ImageDraw.Draw(canvas)
    d.rectangle((SAFE_X0 * SS, SAFE_Y0 * SS, SAFE_X1 * SS, SAFE_Y1 * SS), outline=(0, 200, 0), width=2 * SS)
    d.line((0, SUB_BOTTOM * SS, W, SUB_BOTTOM * SS), fill=(255, 0, 255), width=2 * SS)


def finish(canvas, name):
    guides(canvas)
    canvas.convert("RGB").resize((OUT_W, OUT_H), Image.LANCZOS).save(f"{out}/{name}", optimize=True)
    print("wrote", name)


def chrome(c, sub):
    """elements every frame carries: chapter title, fixed legend, footnote, subtitle"""
    title(c)
    legend(c)
    footnote(c)
    subtitle(c, sub)



if __name__ == "__main__":
    base_red = build_canvas("base_v13_red.png")
    base_blue = build_canvas("base_v13.png")


    # ================================================================ 1 · title
    c = base_red.copy()
    # layer order (规范 §10): map -> title/legend/footnote -> dark overlay -> centre text -> subtitle
    title(c)
    legend(c)
    footnote(c)
    c = Image.blend(c, Image.new("RGBA", c.size, (12, 8, 6, 255)), 0.55)
    center_text(c, "原因一、", 430, 64, (238, 200, 120))
    center_text(c, "连接北方根据地和南方战线", 545, 96, (255, 252, 244))
    subtitle(c, "原因一，连接北方根据地和南方战线")
    finish(c, "shot04_1_title.png")

    # ================================================================ 2 · route
    c = base_red.copy()
    ring_glow(c, CHANGSHAN, 58, 118, (255, 196, 60))
    c.alpha_composite(route_layer())
    c.alpha_composite(front_layer())
    repaste_cities(c, base_red)
    note(c, "北方根据地", S(1300, 196), "red", anchor="lm")
    note(c, "叛军后方", S(1108, 400), "red", anchor="lm", size=28)
    note(c, "南方战线", S(552, 600), "red", anchor="mm")
    chrome(c, "是连接安禄山老巢范阳和南方战线的重要战略地点。")
    finish(c, "shot04_2_route.png")

    # ================================================================ 3 · what if
    c = base_blue.copy()
    c.alpha_composite(route_layer())
    c.alpha_composite(front_layer())
    repaste_cities(c, base_blue)
    dashed_ring(c, CHANGSHAN, 82, BLUE + (255,))
    note(c, "如果常山反抗？", S(1145, 400), "blue", anchor="lm", size=30)
    note(c, "北方根据地", S(1300, 196), "red", anchor="lm")
    note(c, "南方战线", S(552, 600), "red", anchor="mm")
    chrome(c, "如果常山出现反抗，")
    finish(c, "shot04_3_whatif.png")

    # ================================================================ 4 · front vs rear
    c = base_blue.copy()
    gap = 7
    brk = nearest_idx(route_pts, (992, 474)) - gap // 2
    c.alpha_composite(route_layer(dim_after=brk, gap=gap))
    c.alpha_composite(front_layer(bright=True))
    repaste_cities(c, base_blue)
    dashed_ring(c, CHANGSHAN, 82, BLUE + (255,))
    cs = np.array(S(*CHANGSHAN))
    for dist in (110, 140, 170):
        i = min(range(IDX_CS), key=lambda j: abs(math.hypot(*(np.array(route_pts[j]) - cs)) - dist * SCALE))
        grain_badge(c, route_pts[i])
    mid = route_pts[brk + gap // 2]
    p0, p1 = route_pts[brk], route_pts[brk + gap]
    crack(c, mid, math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    note(c, "后方", S(1110, 400), "blue", anchor="lm", size=30)
    note(c, "粮运受阻", S(968, 470), "red", anchor="rm", size=24)
    note(c, "前方", S(380, 618), "red", anchor="mm", size=30)
    # key action plate, linked to 常山 by a dashed leader
    action_plate(c, ["前方推进", "后路受威胁"], (1335 * SS, 596 * SS), "red", S(1097, 452))
    chrome(c, "也可能面临后方交通、粮草转运受到威胁。")
    finish(c, "shot04_4_threat.png")

    print("safe-area violations:", VIOLATIONS or "none")

