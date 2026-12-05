"""The places of Attack on Titan: the Wall, the town of Shiganshina at its foot, the sky above it.

Everything is painted as cel shapes and gouache strokes, then air, mist and light are laid over the paint.
"""
import numpy as np, cv2, math, os
from . import W, H
from .paint import rgb, f32, fbm, ramp, grid, smooth, mix, lum, Canvas, arcs, mottle
from .comp import over, blur, radial, screen, add
from .ink import Cel, spl, resample, paste
from . import kit

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PAD = 300
PW, PH = W + PAD * 2, H + PAD * 2


def C(c): return rgb(c) if isinstance(c, str) else np.asarray(c, f32)


def _blob(cx, cy, rx, ry, r, jag=13, amp=.34, rot=0.):
    a = np.linspace(0, 2 * np.pi, jag, endpoint=False) + r.normal(0, .10, jag) + rot
    k = 1 + r.normal(0, amp, jag)
    return np.c_[cx + np.cos(a) * rx * k, cy + np.sin(a) * ry * k]


# ------------------------------------------------------------------ the sky
SKY_DAWN = [(0., '#2a3450'), (.30, '#4a4a68'), (.55, '#8a6a72'), (.75, '#c88a6a'), (.9, '#e8b088'), (1., '#f4d0a8')]
SKY_DAY = [(0., '#5a7a9a'), (.4, '#7a9ab4'), (.7, '#a8c0d0'), (1., '#c8d8e0')]
SKY_DUSK = [(0., '#2a2438'), (.35, '#4a3a52'), (.6, '#8a5a5a'), (.8, '#c88a5a'), (1., '#e8b078')]


def sky(w=PW, h=PH, kind='dawn', seed=3):
    r = np.random.default_rng(seed); x, y = grid(h, w)
    stops = {'dawn': SKY_DAWN, 'day': SKY_DAY, 'dusk': SKY_DUSK}[kind]
    base = ramp(np.clip(y / h, 0, 1), stops).astype(f32)
    base += fbm(h, w, (320, 120, 48), (1, .6, .3), seed=seed + 1, aspect=2.2)[..., None] * C('#8a7a8a') * .08
    # clouds: soft horizontal bands
    cl = fbm(h, w, (200, 80, 30), (1, .55, .3), seed=seed + 7, aspect=3.4)
    cm = np.clip(cl * .5 + .5, 0, 1) ** 1.5
    band = smooth(h * .10, h * .30, y) * (1 - smooth(h * .55, h * .75, y))
    cloud = C('#e8d8c8' if kind != 'day' else '#ffffff')
    base = base + (cloud - base) * (cm * band * .30)[..., None]
    # a low sun glow near the horizon
    mx, my = w * .5, h * .62
    glow = np.exp(-(((x - mx) ** 2 + (y - my) ** 2) / (h * .5) ** 2))
    base = base + (C('#ffd8a0') - base) * (glow * .09)[..., None]
    return np.clip(base, 0, 1).astype(f32)


# ------------------------------------------------------------------ the Wall
WALL = dict(light='#b0a488', base='#7e7258', shadow='#463e2e', deep='#28221a', moss='#4e5640', crack='#3a3226')


def _wall_block(cel, x, y, w_, h_, r, tones, light=(-.5, -.7)):
    """one block of the Wall: a rough stone with a lit top edge and a dark underside"""
    P = _blob(x + w_ / 2, y + h_ / 2, w_ / 2, h_ / 2, r, jag=9, amp=.16)
    cel.fill(P, C(tones[1]), .97)
    # lit top edge
    top = P[np.argsort(P[:, 1])]
    cel.fill(np.vstack([top[:max(2, len(top) // 3)], (top[:max(2, len(top) // 3)] + [light[0] * w_ * .14, light[1] * h_ * .16])[::-1]]), C(tones[0]), .9)
    # dark underside
    bot = P[np.argsort(-P[:, 1])]
    cel.fill(np.vstack([bot[:max(2, len(bot) // 3)], (bot[:max(2, len(bot) // 3)] - [light[0] * w_ * .10, light[1] * h_ * .14])[::-1]]), C(tones[2]), .85)
    # mortar lines
    for k in range(2):
        yy = y + h_ * (.3 + .4 * k)
        cel.line(np.array([(x + w_ * .06, yy), (x + w_ * .94, yy + r.normal(0, h_ * .04))]), max(1.2, w_ * .028), C(tones[3]), taper=(.08, .85), alpha=.75, seed=int(r.random() * 1e6))
    return cel


def wall(w=PW, h=PH, seed=5, top=.30, bottom=.92, intact=False):
    """the Wall: a towering stone face, courses of blocks, weathered and cracked.
    intact=True draws the unbreached Wall: a sheer face of strata and seams."""
    r = np.random.default_rng(seed); cel = Cel(w, h, ss=1)
    y0, y1 = h * top, h * bottom
    if intact:
        stops = [(0.0, WALL['light']), (.30, WALL['base']), (.72, WALL['shadow']), (1.0, WALL['deep'])]
        def _ramp(t):
            t = min(1., max(0., t))
            for i in range(3):
                if t <= stops[i + 1][0] or i == 2:
                    u_ = (t - stops[i][0]) / max(1e-6, stops[i + 1][0] - stops[i][0])
                    u_ = min(1., max(0., u_)); u_ = u_ * u_ * (3 - 2 * u_)
                    a = np.array(C(stops[i][1]), float); b = np.array(C(stops[i + 1][1]), float)
                    return a * (1 - u_) + b * u_
        for yy in range(int(y0), int(y1), 3):
            cel.fill(np.array([(0, yy), (w, yy), (w, yy + 4), (0, yy + 4)]), _ramp((yy - y0) / (y1 - y0)), .98)
        nst = 26
        for i in range(nst):
            yy = y0 + (y1 - y0) * (i / nst) ** 1.15
            xx = np.linspace(0, w, 40)
            yy2 = yy + np.sin(xx / w * 9 + i) * h * .004 + r.normal(0, h * .0015)
            cel.line(np.c_[xx, yy2], r.uniform(1.0, 2.2), C(WALL['shadow']), taper=(.05, .9), alpha=.16, seed=seed * 7 + i)
        for j in range(22):
            xx = w * (j + .5) / 22
            yy = y0 + r.uniform(0, (y1 - y0) * .5)
            ln = (y1 - y0) * r.uniform(.08, .22)
            cel.line(np.array([(xx, yy), (xx + r.normal(0, 3), yy + ln)]), r.uniform(1., 2.), C(WALL['deep']), taper=(.1, .8), alpha=.14, seed=seed * 11 + j)
        for k in range(8):
            xx = r.uniform(w * .05, w * .95); yy0 = r.uniform(y0, y0 + (y1 - y0) * .6); ln = r.uniform(h * .04, h * .14)
            pts = [(xx, yy0)]
            for q in range(4):
                pts.append((pts[-1][0] + r.normal(0, 6), pts[-1][1] + ln / 4))
            cel.line(np.array(pts), r.uniform(1.5, 3.), C(WALL['crack']), taper=(.1, .8), alpha=.4, seed=seed * 13 + k)
        for k in range(30):
            xx = r.uniform(0, w); yy = y1 - r.uniform(0, h * .06)
            cel.fill(_blob(xx, yy, r.uniform(8, 30), r.uniform(4, 12), r, jag=8, amp=.4), C(WALL['moss']), .3)
        cel.fill(np.array([(0, y0 - h * .012), (w, y0 - h * .012), (w, y0 + h * .006), (0, y0 + h * .006)]), C(WALL['light']), .9)
        cel.fill(np.array([(0, y0 + h * .006), (w, y0 + h * .006), (w, y0 + h * .016), (0, y0 + h * .016)]), C(WALL['shadow']), .5)
        return cel.rgba()
    # the base face
    cel.fill(np.array([(0, y0), (w, y0), (w, y1), (0, y1)]), C(WALL['shadow']), .98)
    # courses of blocks
    nrow = 9; ncol = 16
    for i in range(nrow):
        t = i / (nrow - 1)
        yy = y0 + (y1 - y0) * t
        hh = (y1 - y0) / nrow * 1.08
        off = (i % 2) * (w / ncol / 2)
        for j in range(ncol + 1):
            xx = off + j * (w / ncol)
            bw = w / ncol * r.uniform(.92, 1.06); bh = hh * r.uniform(.9, 1.1)
            _wall_block(cel, xx, yy, bw, bh, r, (WALL['light'], WALL['base'], WALL['shadow'], WALL['deep']))
    # weathering: vertical streaks and cracks
    for k in range(40):
        xx = r.uniform(0, w); yy0 = r.uniform(y0, y1); ln = r.uniform(h * .02, h * .12)
        cel.line(np.array([(xx, yy0), (xx + r.normal(0, 4), yy0 + ln)]), r.uniform(1., 3.), C(WALL['crack']), taper=(.1, .7), alpha=.35, seed=seed * 13 + k)
    # moss near the base
    for k in range(30):
        xx = r.uniform(0, w); yy = y1 - r.uniform(0, h * .06)
        cel.fill(_blob(xx, yy, r.uniform(8, 30), r.uniform(4, 12), r, jag=8, amp=.4), C(WALL['moss']), .3)
    # the top of the wall: a lit parapet
    cel.fill(np.array([(0, y0 - h * .012), (w, y0 - h * .012), (w, y0 + h * .006), (0, y0 + h * .006)]), C(WALL['light']), .9)
    return cel.rgba()


# ------------------------------------------------------------------ the town
TOWN = dict(roof_d='#463830', roof_l='#66503f', wall_d='#6a5a46', wall_l='#8a7a60', win='#221c16', timber='#3a2c20')


def _house(cel, x, y, w_, h_, r, tones, seed=0):
    """one Shiganshan house: a box with a gabled tiled roof and timber framing"""
    body = np.array([(x, y), (x + w_, y), (x + w_, y - h_), (x, y - h_)])
    cel.fill(body, C(tones[1]), .97)
    # gabled roof
    roof = np.array([(x - w_ * .08, y - h_), (x + w_ / 2, y - h_ - h_ * .55), (x + w_ * 1.08, y - h_), (x + w_ * 1.08, y - h_ + h_ * .06), (x - w_ * .08, y - h_ + h_ * .06)])
    cel.fill(roof, C(tones[0]), .97)
    # roof tiles
    for k in range(4):
        yy = y - h_ - h_ * .55 * (1 - k / 4) + h_ * .05
        cel.line(np.array([(x - w_ * .08, yy), (x + w_ * 1.08, yy)]), max(1., w_ * .015), C(tones[0]), taper=(.05, .9), alpha=.5, seed=seed + k)
    # lit side
    cel.fill(np.array([(x + w_ * .82, y), (x + w_, y), (x + w_, y - h_), (x + w_ * .82, y - h_)]), C(tones[2]), .5)
    # windows
    for k in range(2):
        wx = x + w_ * (.2 + .5 * k); wy = y - h_ * .55
        cel.fill(np.array([(wx, wy), (wx + w_ * .16, wy), (wx + w_ * .16, wy - h_ * .22), (wx, wy - h_ * .22)]), C(tones[3]), .9)
    # timber framing
    cel.line(np.array([(x, y - h_ * .5), (x + w_, y - h_ * .5)]), max(1., w_ * .02), C(tones[4]), taper=(.05, .9), alpha=.6, seed=seed + 9)
    return cel


def town(w=PW, h=PH, seed=9, y_base=.92, scale=1.0):
    """the town of Shiganshina: a cluster of houses at the foot of the Wall"""
    r = np.random.default_rng(seed); cel = Cel(w, h, ss=1)
    n = 26
    for i in range(n):
        t = (i + .5) / n
        x = w * (.04 + .92 * t) + r.normal(0, w * .02)
        hw = w * r.uniform(.030, .060) * scale; hh = hw * r.uniform(1.0, 1.7)
        y = h * y_base - r.uniform(0, h * .02)
        _house(cel, x, y, hw, hh, r, (TOWN['roof_d'], TOWN['wall_d'], TOWN['roof_l'], TOWN['win'], TOWN['timber']), seed=i * 7)
    # the cathedral: a taller building with a spire
    cx = w * .5; cw = w * .05; ch = h * .10
    _house(cel, cx, h * y_base, cw, ch, r, (TOWN['roof_d'], TOWN['wall_d'], TOWN['roof_l'], TOWN['win'], TOWN['timber']), seed=99)
    spire = np.array([(cx - cw * .3, h * y_base - ch), (cx, h * y_base - ch - h * .07), (cx + cw * .3, h * y_base - ch)])
    cel.fill(spire, C(TOWN['roof_d']), .97)
    return cel.rgba()


# ------------------------------------------------------------------ the ground
GROUND = [(0., '#5a5244'), (.4, '#6a6050'), (.75, '#7a7058'), (1., '#8a8064')]


def ground(w=PW, h=PH, seed=13, y_top=.86):
    r = np.random.default_rng(seed); x, y = grid(h, w)
    g = np.clip((y - h * y_top) / (h * (1 - y_top)), 0, 1)
    base = ramp(g, GROUND).astype(f32)
    base += fbm(h, w, (90, 30, 10), seed=seed + 5, aspect=4.)[..., None] * .04
    a = smooth(h * y_top, h * (y_top + .05), y)
    return np.dstack([np.clip(base, 0, 1), a[..., None]]).astype(f32)


# ------------------------------------------------------------------ composite
_cache = {}


def shiganshina(seed=3, kind='dawn', with_town=True, with_wall=True, w=PW, h=PH, wall_intact=False):
    key = (seed, kind, with_town, with_wall, wall_intact)
    if key in _cache: return _cache[key]
    img = sky(w, h, kind, seed)
    if with_wall:
        img = over(img, wall(w, h, seed=seed + 5, intact=wall_intact))
    if with_town:
        img = over(img, town(w, h, seed=seed + 9))
    img = over(img, ground(w, h, seed=seed + 13))
    # air: haze near the ground
    x, y = grid(h, w)
    fog = np.clip(fbm(h, w, (260, 90, 26), (1, .6, .35), seed + 11, aspect=2.8) * .5 + .5, 0, 1) * smooth(h * .80, h * .95, y)
    img = img * (1 - fog[..., None] * .10) + C('#c8b8a8') * (fog[..., None] * .10)
    img = mottle(img, .012, seed=seed + 2)
    _cache[key] = np.clip(img, 0, 1).astype(f32)
    return _cache[key]
