"""Render shot 04 as a 1920x1080 / 30fps motion-graphics clip (no audio).

usage: video.py <build_dir> <images_dir> <out.mp4> [--preview t1,t2,...]
"""
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

build, images, out_mp4 = sys.argv[1:4]
preview = None
if "--preview" in sys.argv:
    preview = [float(v) for v in sys.argv[sys.argv.index("--preview") + 1].split(",")]

sys.argv = ["compose_v13.py", build, images, "/dev/null"]
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import compose_v13 as cv  # noqa: E402

SS, W, H = cv.SS, cv.W, cv.H
FPS, DUR = 30, 22.0


# ------------------------------------------------------------------ helpers
def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def ramp(t, a, b):
    return ease((t - a) / (b - a)) if b > a else float(t >= a)


def window(t, a_in, b_in, a_out=None, b_out=None):
    v = ramp(t, a_in, b_in)
    if a_out is not None:
        v *= 1 - ramp(t, a_out, b_out)
    return v


class Sprite:
    """A pre-rendered RGBA element, cropped to its bbox, composited with an alpha factor."""

    def __init__(self, draw_fn):
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_fn(lay)
        box = lay.getbbox() or (0, 0, 1, 1)
        self.img, self.xy = lay.crop(box), box[:2]
        self.alpha = np.array(self.img.split()[3], np.float32)

    def draw(self, canvas, a=1.0):
        if a <= 0.003:
            return
        im = self.img
        if a < 0.997:
            im = self.img.copy()
            im.putalpha(Image.fromarray((self.alpha * a).astype(np.uint8)))
        canvas.alpha_composite(im, self.xy)


def fade(img, a):
    im = img.copy()
    im.putalpha(Image.fromarray((np.array(img.split()[3], np.float32) * a).astype(np.uint8)))
    return im


# ------------------------------------------------------------------ static assets
base_red = cv.build_canvas("base_v13_red.png")
base_blue = cv.build_canvas("base_v13.png")


def city_patches(base):
    res = []
    for name, box_map in cv.CITY_BOX.items():
        box = cv.Sbox(*box_map)
        w, h = box[2] - box[0], box[3] - box[1]
        m = Image.new("L", (w, h), 0)
        ImageDraw.Draw(m).rounded_rectangle((6 * SS, 6 * SS, w - 6 * SS, h - 6 * SS), 18 * SS, fill=255)
        res.append((name, base.crop(box), box[:2], m.filter(ImageFilter.GaussianBlur(4 * SS))))
    return res


patches_red, patches_blue = city_patches(base_red), city_patches(base_blue)
cs_box = cv.Sbox(*cv.CITY_BOX["常山"])
cs_blue_patch = base_blue.crop(cs_box)
cs_mask = dict((n, m) for n, _, _, m in patches_blue)["常山"]

ui = Sprite(lambda c: (cv.legend(c), cv.footnote(c)))
SUBS = [
    (0.3, 4.9, "原因一，连接北方根据地和南方战线"),
    (5.0, 7.9, "常山在叛军后方"),
    (8.0, 12.9, "是连接安禄山老巢范阳和南方战线的重要战略地点"),
    (13.0, 15.9, "如果常山出现反抗"),
    (16.0, 17.9, "意味着安禄山即使在前方取得胜利"),
    (18.0, DUR, "也可能面临后方交通、粮草转运受到威胁"),
]
sub_sprites = [(a, b, Sprite(lambda c, s=s: cv.subtitle(c, s))) for a, b, s in SUBS]
txt_reason = Sprite(lambda c: cv.center_text(c, "原因一、", 430, 64, (238, 200, 120)))
txt_main = Sprite(lambda c: cv.center_text(c, "连接北方根据地和南方战线", 545, 96, (255, 252, 244)))

notes = {
    "叛军后方": (Sprite(lambda c: cv.note(c, "叛军后方", cv.S(1108, 400), "red", anchor="lm", size=28)), 6.0, 13.0, 13.4),
    "北方根据地": (Sprite(lambda c: cv.note(c, "北方根据地", cv.S(1300, 196), "red", anchor="lm")), 8.3, None, None),
    "南方战线": (Sprite(lambda c: cv.note(c, "南方战线", cv.S(552, 600), "red", anchor="mm")), 11.6, None, None),
    "如果常山反抗？": (Sprite(lambda c: cv.note(c, "如果常山反抗？", cv.S(1145, 400), "blue", anchor="lm", size=30)), 14.1, 16.0, 16.3),
    "前方": (Sprite(lambda c: cv.note(c, "前方", cv.S(380, 618), "red", anchor="mm", size=30)), 16.5, None, None),
    "后方": (Sprite(lambda c: cv.note(c, "后方", cv.S(1110, 400), "blue", anchor="lm", size=30)), 18.3, None, None),
    "粮运受阻": (Sprite(lambda c: cv.note(c, "粮运受阻", cv.S(968, 470), "red", anchor="rm", size=24)), 19.6, None, None),
}

# gold focus glow (static, faded)
gold = Sprite(lambda c: cv.ring_glow(c, cv.CHANGSHAN, 58, 118, (255, 196, 60)))

# title card: cropped once, scaled per frame
_tc = np.array(cv.TITLE_CARD)[..., 3]
_cols, _rows = np.where(_tc.max(0) > 30)[0], np.where(_tc.max(1) > 30)[0]
TITLE = cv.TITLE_CARD.crop((_cols.min(), _rows.min(), _cols.max() + 1, _rows.max() + 1))
TITLE_SHADOWED = {}


def draw_title(canvas, t):
    a = ramp(t, 0.15, 0.65)
    if a <= 0:
        return
    k = ramp(t, 1.4, 2.0)
    w_big, w_dock = 860, cv.TITLE_W
    width = w_big + (w_dock - w_big) * k
    h = TITLE.height * width / TITLE.width
    cx_big, cy_big = 960, 470
    x_big, y_big = cx_big - w_big / 2, cy_big - TITLE.height * w_big / TITLE.width / 2
    x = x_big + (cv.SAFE_X0 - x_big) * k
    y = y_big + (cv.SAFE_Y0 - y_big) * k
    pop = 0.92 + 0.08 * ramp(t, 0.15, 0.65)
    width *= pop
    h *= pop
    img = TITLE.resize((max(1, int(width * SS)), max(1, int(h * SS))), Image.LANCZOS)
    sh = Image.new("RGBA", img.size, (30, 15, 5, 255))
    sh.putalpha(img.split()[3].point(lambda v: v * 0.35))
    sh = sh.filter(ImageFilter.GaussianBlur(5 * SS))
    pos = (int(x * SS), int(y * SS))
    canvas.alpha_composite(fade(sh, a), (pos[0] + 4 * SS, pos[1] + 6 * SS))
    canvas.alpha_composite(fade(img, a), pos)


# ------------------------------------------------------------------ route animation
R = cv.route_pts
IDX = cv.IDX_CS
GAP = 7
BRK = cv.nearest_idx(R, (992, 474)) - GAP // 2
RED = cv.RED + (255,)


def partial(pts, frac):
    if frac <= 0:
        return []
    n = max(2, int(round(frac * (len(pts) - 1))) + 1)
    return pts[:n]


def draw_route(canvas, t):
    f1 = ramp(t, 8.3, 9.7)                    # 范阳 -> 常山
    f2 = ramp(t, 10.0, 11.9)                  # 常山 -> 陕郡
    seg1 = partial(R[:IDX + 1], f1)
    seg2 = partial(R[IDX:], f2) if f1 >= 1 else []
    dim = ramp(t, 19.3, 19.9)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if len(seg1) >= 2:
        cv.stroke(lay, seg1, RED, 10 * SS)
    if len(seg2) >= 2:
        if dim <= 0:
            cv.stroke(lay, seg2, RED, 10 * SS)
        else:
            local_brk = BRK - IDX
            north = seg2[:local_brk + 1]
            gap_pts = seg2[local_brk:local_brk + GAP + 1]
            south = seg2[local_brk + GAP:]
            if len(north) >= 2:
                cv.stroke(lay, north, RED, 10 * SS)
            for pts, a in ((gap_pts, 1 - dim), (south, 1 - 0.65 * dim)):
                if len(pts) >= 2 and a > 0:
                    s = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    cv.stroke(s, pts, RED, 10 * SS)
                    lay.alpha_composite(fade(s, a))
    canvas.alpha_composite(lay)


def draw_front(canvas, t):
    f = ramp(t, 12.0, 12.8)
    if f <= 0:
        return
    pts = partial(cv.front_pts, f)
    bright = ramp(t, 16.2, 17.0)
    w = (10 + 3 * bright) * SS
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if len(pts) >= 2:
        cv.stroke(lay, pts, RED, w)
    if f >= 1:
        cv.arrowhead(lay, cv.front_pts, RED, (28 + 6 * bright) * SS)
    if bright > 0:
        pulse = 0.8 + 0.2 * math.sin((t - 16.2) * 2 * math.pi * 0.9)
        canvas.alpha_composite(cv.glow(lay, 14 * SS, 2.0 * bright * pulse))
    canvas.alpha_composite(lay)


def draw_ring(canvas, t):
    sweep = ramp(t, 13.5, 14.3)
    if sweep <= 0:
        return
    rot = 4 + (t - 13.5) * 12                  # slow rotation
    pulse = 1.0 + 0.04 * math.sin((t - 13.5) * 2 * math.pi * 0.8)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cx, cy = cv.S(*cv.CHANGSHAN)
    rr = 82 * cv.SCALE * pulse
    a, end = rot, rot + 360 * sweep
    while a < end:
        d.arc((cx - rr, cy - rr, cx + rr, cy + rr), a, min(a + 14, end), fill=cv.BLUE + (255,), width=int(6 * SS))
        a += 23
    canvas.alpha_composite(cv.glow(lay, 10 * SS, 1.5))
    canvas.alpha_composite(lay)


BADGE_TARGETS = []
_cs = np.array(cv.S(*cv.CHANGSHAN))
for dist in (110, 140, 170):
    BADGE_TARGETS.append(min(range(IDX), key=lambda j: abs(math.hypot(*(np.array(R[j]) - _cs)) - dist * cv.SCALE)))
START_IDX = 6


def draw_badges(canvas, t):
    for k, tgt in enumerate(BADGE_TARGETS):        # nearest-to-常山 first
        t0 = 18.1 + k * 0.35
        f = ramp(t, t0, t0 + 1.2)
        if t < t0:
            continue
        i = int(START_IDX + (tgt - START_IDX) * f)
        cv.grain_badge(canvas, R[i])


def draw_crack(canvas, t):
    if t < 19.3:
        return
    mid = R[BRK + GAP // 2]
    p0, p1 = R[BRK], R[BRK + GAP]
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cv.crack(lay, mid, math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    canvas.alpha_composite(fade(lay, ramp(t, 19.3, 19.5)))


# key action plate + dashed leader
PLATE_XY = (1335 * SS, 596 * SS)
plate = Sprite(lambda c: cv.action_plate(c, ["前方推进", "后路受威胁"], PLATE_XY, "red",
                                         (PLATE_XY[0] + 2, PLATE_XY[1] + 2)))
LEADER_FROM = cv.S(1097, 452)
LEADER_TO = (PLATE_XY[0] + 2, PLATE_XY[1])        # top-left region of plate, as in the still


def draw_plate(canvas, t):
    f = ramp(t, 19.9, 20.4)
    if f > 0:
        p = (LEADER_FROM[0] + (LEADER_TO[0] - LEADER_FROM[0]) * f,
             LEADER_FROM[1] + (LEADER_TO[1] - LEADER_FROM[1]) * f)
        if math.hypot(p[0] - LEADER_FROM[0], p[1] - LEADER_FROM[1]) > 2:
            cv.dashed_line(canvas, LEADER_FROM, p, cv.RED)
    plate.draw(canvas, ramp(t, 20.3, 20.7))


# ------------------------------------------------------------------ frame
def render(t):
    c = base_red.copy()
    # 常山 red -> blue
    blue_k = ramp(t, 13.2, 13.8)
    if blue_k > 0:
        m = cs_mask.point(lambda v: v * blue_k)
        c.paste(cs_blue_patch, cs_box[:2], m)
    gold.draw(c, window(t, 5.2, 6.0, 13.1, 13.7) * (0.8 + 0.2 * math.sin((t - 5.2) * 2 * math.pi * 0.7)))
    draw_route(c, t)
    draw_front(c, t)
    # cities over the route
    for (name, crop, xy, m), (_, crop_b, _, _) in zip(patches_red, patches_blue):
        if name == "常山" and blue_k > 0:
            mixed = Image.blend(crop, crop_b, blue_k)
            c.paste(mixed, xy, m)
        else:
            c.paste(crop, xy, m)
    draw_ring(c, t)
    draw_badges(c, t)
    draw_crack(c, t)
    for spr, t_in, t_out0, t_out1 in notes.values():
        a = ramp(t, t_in, t_in + 0.35)
        if t_out0 is not None:
            a *= 1 - ramp(t, t_out0, t_out1)
        spr.draw(c, a)
    draw_plate(c, t)
    # layer order (规范 §10): map -> title/legend/footnote -> dark overlay -> centre text -> subtitle
    ui.draw(c)
    draw_title(c, t)
    dark = window(t, 2.0, 2.4, 4.6, 5.1) * 0.55
    if dark > 0:
        ov = Image.new("RGBA", c.size, (12, 8, 6, int(255 * dark)))
        c.alpha_composite(ov)
    txt_reason.draw(c, window(t, 2.2, 2.7, 4.5, 5.0))
    txt_main.draw(c, window(t, 2.4, 2.9, 4.5, 5.0))
    for a, b, spr in sub_sprites:
        if a <= t < b:
            spr.draw(c)
    return c.convert("RGB").resize((cv.OUT_W, cv.OUT_H), Image.LANCZOS)


if preview:
    for t in preview:
        render(t).save(out_mp4.replace(".mp4", f"_t{t:05.2f}.png"))
        print("preview", t)
    sys.exit(0)

n = int(DUR * FPS)
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{cv.OUT_W}x{cv.OUT_H}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", out_mp4], stdin=subprocess.PIPE)
for i in range(n):
    ff.stdin.write(render(i / FPS).tobytes())
    if i % 60 == 0:
        print(f"frame {i}/{n}", flush=True)
ff.stdin.close()
ff.wait()
print("done", out_mp4, ff.returncode)
