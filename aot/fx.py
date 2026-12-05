"""Weather, light and matter: mist, rain, embers, sparks, ash, leaves, blood, flashes, impact frames."""
import numpy as np, cv2, math
from . import W, H
from .paint import rgb, f32, fbm, smooth, lum, grid
from .ink import Cel, spl, resample
from . import comp, kit


def mist(img, f=0, amt=.16, col='#6a8098', scale=2.0, drift=(1.0, .0), h=None, w=None):
    h = img.shape[0] if h is None else h; w = img.shape[1] if w is None else w
    x, y = grid(h, w)
    n = fbm(h, w, (180, 60, 22), (1, .55, .3), seed=31, aspect=2.2)
    m = np.clip((n * .5 + .5), 0, 1) * smooth(h * .72, h * .55, y) * smooth(h * .55, h * .35, y + h * .2)
    m = m * amt
    return img * (1 - m[..., None]) + rgb(col) * m[..., None]


def rain(img, f=0, amt=.5, ang=.30, col='#cfe0e8', n=140, speed=70, len_=(60, 220), wd=(.6, 1.4), seed=0):
    h, w = img.shape[:2]; r = np.random.default_rng(seed + 3); f = float(f)
    X = r.uniform(0, w, n); Y = r.uniform(0, h + 400, n); S = r.uniform(.6, 1.4, n)
    dx, dy = math.sin(ang), math.cos(ang)
    cel = Cel(w, h, 0, 0, ss=1); c = rgb(col)
    for k in range(n):
        y = (Y[k] + speed * S[k] * f) % (h + 400) - 200; x = X[k] + dx * y
        L = len_[0] + (len_[1] - len_[0]) * S[k]; q = wd[0] + (wd[1] - wd[0]) * S[k]
        cel.line(np.array([(x, y), (x + dx * L * .5, y + dy * L * .5), (x + dx * L, y + dy * L)]), q, c, taper=(.05, .9), alpha=.30 * amt, seed=seed + k)
    a = cel.rgba()[..., 3]
    return img * (1 - a[..., None] * .5) + rgb(col) * a[..., None] * .5


def embers(img, f=0, n=40, box=(0, 1920, 0, 1080), col='#ffb45a', seed=0, rise=1.2, size=(1.5, 4.5)):
    h, w = img.shape[:2]; r = np.random.default_rng(seed + 11); f = float(f)
    cel = Cel(w, h, 0, 0, ss=1); a = np.linspace(0, 2 * math.pi, 8)[:-1]
    for k in range(n):
        x = box[0] + (box[1] - box[0]) * r.random(); y0 = box[2] + (box[3] - box[2]) * r.random(); ph = r.random() * 20
        y = (y0 - f * rise * (0.5 + r.random())) % (h + 80) - 40; x += math.sin(f * .04 + k) * 14
        s = size[0] + (size[1] - size[0]) * r.random(); al = .5 + .5 * math.sin(f * .2 + ph)
        cel.fill(np.c_[x + s * np.cos(a), y + s * np.sin(a)], col, .35 * al)
        cel.fill(np.c_[x + s * .4 * np.cos(a), y + s * .4 * np.sin(a)], '#fff0c8', .8 * al)
    return comp.screen(img, cel.rgba()[..., :3] * cel.rgba()[..., 3:4])


def sparks(cel, f, pts, n=14, col='#ffe0a0', spread=30, life=6):
    r = np.random.default_rng(seed_hash(f) + 7)
    for (x, y) in pts:
        for k in range(n):
            a = r.uniform(0, 2 * math.pi); L = spread * r.uniform(.4, 1.); t = (f % life) / life
            p = np.array([x + math.cos(a) * L * t, y + math.sin(a) * L * t - 20 * t])
            cel.line(np.array([p - np.array([math.cos(a) * 6, math.sin(a) * 6]), p]), r.uniform(.6, 2.2), col, taper=(.1, .8), alpha=1 - t, seed=int(a * 10) + k)


def seed_hash(f):
    return (int(f) * 2654435761) & 0x7fffffff


def ash(img, f=0, n=50, col='#c8c0b8', seed=0, box=(0, 1920, 0, 1080)):
    h, w = img.shape[:2]; r = np.random.default_rng(seed + 17); f = float(f)
    cel = Cel(w, h, 0, 0, ss=1); a = np.linspace(0, 2 * math.pi, 7)[:-1]
    for k in range(n):
        x = box[0] + (box[1] - box[0]) * r.random(); y0 = box[2] + (box[3] - box[2]) * r.random(); ph = r.random() * 10
        y = (y0 + f * .6 * (0.4 + r.random())) % (h + 60) - 30; x += math.sin(f * .03 + ph) * 20
        s = r.uniform(1.5, 4.5); cel.fill(np.c_[x + s * np.cos(a), y + s * np.sin(a) * .7], col, .55)
    L = cel.rgba(); return img * (1 - L[..., 3:4]) + L[..., :3]


def leaves(img, f=0, n=12, col='#3a4a2a', seed=0, box=(0, 1920, 0, 1080)):
    h, w = img.shape[:2]; r = np.random.default_rng(seed + 19); f = float(f)
    cel = Cel(w, h, 0, 0, ss=1)
    for k in range(n):
        x = box[0] + (box[1] - box[0]) * r.random(); y0 = box[2] + (box[3] - box[2]) * r.random()
        y = (y0 + f * .8) % (h + 100) - 50; x += math.sin(f * .04 + k) * 30
        ang = f * .05 + k; L = 8 + 4 * r.random(); T = np.array([math.cos(ang), math.sin(ang)]); N = np.array([-T[1], T[0]])
        cel.fill(np.array([x + T * L, x + N * L * .3, x - T * L, x - N * L * .3]), col, .7)
    L = cel.rgba(); return img * (1 - L[..., 3:4]) + L[..., :3]


def flash(img, amt=1.0, col='#ffffff'):
    return img + (rgb(col) - img) * amt


def glow(img, cx, cy, r, col, amt=.6):
    return comp.screen(img, comp.radial(cx, cy, r, power=2.2)[..., None] * rgb(col) * amt)


def shock(cel, cx, cy, R, w=4., col='#ffffff', n=3):
    for k in range(n):
        rr = R * (1 + .18 * k); al = 1. - .22 * k
        a = np.linspace(0, 2 * math.pi, 70)[:-1]
        cel.line(np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a)], w, col, closed=True, alpha=al, taper=(.1, .1), seed=3 + k)


# ------------------------------------------------------------------ Attack on Titan
def steam(img, f=0, n=26, box=(0, 1920, 0, 1080), col='#e8e6e0', seed=0, rise=1.4, size=(16, 70), life=60):
    """rising steam: soft blobs that climb, widen and thin out (ODM gas, titan vapor)"""
    h, w = img.shape[:2]; r = np.random.default_rng(seed + 7); f = float(f)
    cel = Cel(w, h, 0, 0, ss=1)
    for k in range(n):
        x = box[0] + (box[1] - box[0]) * r.random(); y0 = box[2] + (box[3] - box[2]) * r.random()
        ph = r.random() * 20; sp = .5 + r.random()
        y = y0 - f * rise * sp * 3; x += math.sin(f * .03 + k) * 22
        if y < -120 or f > life: continue
        s = size[0] + (size[1] - size[0]) * r.random() * (.5 + .5 * min(1, f / 30))
        al = max(0, .55 - f * .010) * (.4 + .6 * r.random())
        a = np.linspace(0, 2 * math.pi, 12)[:-1]
        cel.fill(np.c_[x + s * np.cos(a) * (1 + .28 * np.sin(a * 3 + k)), y + s * np.sin(a) * .8], col, al)
    rgba = cv2.GaussianBlur(cel.rgba(), (0, 0), 6)
    return comp.screen(img, rgba[..., :3] * rgba[..., 3:4] * .85)


def debris(img, f=0, n=44, box=(0, 1920, 0, 1080), col='#8a7a62', seed=0, spread=140, grav=2.2, life=70):
    """flying rock and stone fragments from a breach"""
    h, w = img.shape[:2]; r = np.random.default_rng(seed + 13); f = float(f)
    if f > life: return img
    cel = Cel(w, h, 0, 0, ss=1)
    for k in range(n):
        x0 = box[0] + (box[1] - box[0]) * r.random(); y0 = box[2] + (box[3] - box[2]) * r.random()
        ang = r.uniform(0, 2 * math.pi); sp = spread * (.3 + r.random())
        x = x0 + math.cos(ang) * sp * f * .10; y = y0 + math.sin(ang) * sp * f * .10 + grav * f * f * .018
        s = 2 + r.random() * 9
        a = np.linspace(0, 2 * math.pi, 7)[:-1] + r.random()
        cel.fill(np.c_[x + s * np.cos(a) * (.6 + .4 * r.random(6)), y + s * np.sin(a) * (.6 + .4 * r.random(6))], col, .85)
    return comp.over(img, cel.rgba())


def smoke(img, f=0, n=18, box=(0, 1920, 0, 1080), col='#5a544c', seed=0, rise=.8, size=(40, 160), life=110):
    """thick dark smoke: slow, billowing, lingering"""
    h, w = img.shape[:2]; r = np.random.default_rng(seed + 23); f = float(f)
    cel = Cel(w, h, 0, 0, ss=1)
    for k in range(n):
        x = box[0] + (box[1] - box[0]) * r.random(); y0 = box[2] + (box[3] - box[2]) * r.random()
        ph = r.random() * 20; sp = .4 + r.random() * .8
        y = y0 - f * rise * sp * 2.2; x += math.sin(f * .02 + k) * 30
        if y < -200 or f > life: continue
        s = size[0] + (size[1] - size[0]) * r.random() * (.5 + .5 * min(1, f / 50))
        al = max(0, .4 - f * .0035) * (.4 + .6 * r.random())
        a = np.linspace(0, 2 * math.pi, 14)[:-1]
        cel.fill(np.c_[x + s * np.cos(a) * (1 + .3 * np.sin(a * 2 + k)), y + s * np.sin(a) * .75], col, al)
    rgba = cv2.GaussianBlur(cel.rgba(), (0, 0), 9)
    return comp.over(img, rgba)


def dust(img, f=0, amt=.3, col='#b8a888', seed=0, scale=2.0):
    """a hanging dust haze"""
    h, w = img.shape[:2]
    n = fbm(h, w, (200, 70, 24), (1, .55, .3), seed=seed + 3, aspect=2.4)
    m = np.clip(n * .5 + .5, 0, 1) ** 1.4 * amt
    return img * (1 - m[..., None]) + rgb(col) * m[..., None]
