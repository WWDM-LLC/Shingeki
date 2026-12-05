"""Sets and camera: crop the painted plate, place figures, draw sword arcs and threads."""
import numpy as np, cv2, math, os
from . import W, H
from .paint import rgb, f32, smooth
from .ink import Cel, spl, resample, paste
from . import comp, kit
from .cam import Camera3D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CACHE = {}


def plate(name='forest_night', cx=None, cy=None, zoom=1., rot=0., w=W, h=H):
    if name not in _CACHE:
        p = os.path.join(ROOT, 'cache', name + '_v1.npy')
        _CACHE[name] = np.load(p).astype(f32)
    im = _CACHE[name]
    if cx is None: cx = im.shape[1] / 2
    if cy is None: cy = im.shape[0] / 2
    return comp.cam2d(im, cx, cy, zoom, rot, w, h)


def cam(eye, target, f=1400., roll=0.):
    return Camera3D(eye, target, f, roll=roll)


def over(base, layer, op=1.0):
    a = layer[..., 3:4] * op
    if base.shape[-1] == 3:
        return base * (1 - a) + layer[..., :3] * op
    out = base.copy()
    out[..., :3] = base[..., :3] * (1 - a) + layer[..., :3] * op
    out[..., 3:4] = base[..., 3:4] * (1 - a) + a
    return out


def sword_tip(F, f=None):
    sk = F.skel(f) if f is not None else F.skel()
    R = sk.Rhand['R']; fd = R[:, 1] / (np.linalg.norm(R[:, 1]) + 1e-9)
    fist = sk.spot('fistR'); L = .92 * sk.H / 1.66
    return fist + fd * L


def sword_trail(F, c, f, n=6, w=9., col='#cfe8ff', core='#ffffff', alpha=.75):
    """a swept blade: tips at past frames, a tapered ribbon, a hot core and a dry-brush tail"""
    pts = [sword_tip(F, f - q) for q in range(n)]
    xy, z = c.project(np.array(pts)); ok = z > .15
    if ok.sum() < 3: return np.zeros((c.h, c.w, 4), f32)
    xy = xy[ok][::-1]
    T = np.gradient(xy, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9; N = np.c_[-T[:, 1], T[:, 0]]
    t = np.linspace(0, 1, len(xy))[:, None]; wd = (w * (0.3 + 0.9 * np.sin(t * math.pi)) * (1 - .55 * t))[:, 0]
    cel = Cel(c.w, c.h, 0, 0, ss=2)
    for k, (cc, ww, aa) in enumerate(((col, 1.0, alpha * .55), (core, .55, alpha * .9))):
        A = xy + N * wd[:, None] * ww; B = xy - N * wd[:, None] * ww
        cel.fill(np.vstack([A, B[::-1]]), cc, aa)
    # ink edge on the far side
    cel.line(spl(xy, n=6), max(1., w * .18), '#1a1418', taper=(.7, .1), seed=3)
    return cel.rgba()


def arc(c, F, f, n=8, w=26., col='#9fe0ff', core='#e8fbff', alpha=.8, yoff=0.):
    """a crescent following the blade path: the water of water breathing, or fire"""
    pts = [sword_tip(F, f - q) for q in range(n)]
    xy, z = c.project(np.array(pts)); ok = z > .15
    if ok.sum() < 3: return np.zeros((c.h, c.w, 4), f32)
    xy = xy[ok][::-1]
    if len(xy) < 3: return np.zeros((c.h, c.w, 4), f32)
    travel = float(np.hypot(*(xy[-1] - xy[0])))
    cel = Cel(c.w, c.h, 0, 0, ss=2)
    if travel < max(40., w * 2.2):
        # the blade is nearly still: water runs back along the steel from the tip, never a collapsed ribbon
        sk = F.skel(); R = sk.Rhand['R']; fd = R[:, 1] / (np.linalg.norm(R[:, 1]) + 1e-9)
        fist3 = sk.spot('fistR'); tip3 = sword_tip(F, f)
        pr, _ = c.project(np.array([fist3, tip3])); pa, pb = pr[0], pr[1]
        ds = pb - pa; Lb = float(np.linalg.norm(ds))
        if Lb < 10: return np.zeros((c.h, c.w, 4), f32)
        d = ds / Lb; nn = np.array([-d[1], d[0]])
        tt = np.linspace(0, 1, 18)[:, None]
        base = pb - d * (tt[:, 0] * Lb * .62)[:, None] + nn * (np.sin(tt[:, 0] * 2.4) * w * .16)[:, None]
        wd = w * (1.05 - .92 * tt[:, 0]) * (0.55 + .55 * np.sin(np.clip(tt[:, 0] * 1.4, 0, 1) * math.pi))
        cel = Cel(c.w, c.h, 0, 0, ss=2)
        A = base + nn * wd[:, None] * .55; B = base - nn * wd[:, None] * .75
        cel.fill(np.vstack([A, B[::-1]]), col, alpha * .55)
        cel.fill(np.vstack([base + nn * wd[:, None] * .18, (base - nn * wd[:, None] * .24)[::-1]]), core, alpha * .85)
        r_ = np.random.default_rng(int(f) + 11)
        for k in range(10):
            q = pb + nn * r_.normal(0, w * .8) + d * (-r_.uniform(0, w * 1.4)) + np.array([0, -r_.uniform(0, 14)])
            rr = r_.uniform(.8, 2.4); a = np.linspace(0, 6.283, 7)[:-1]
            cel.fill(np.c_[q[0] + rr * np.cos(a), q[1] + rr * np.sin(a) * .9], core, r_.uniform(.25, .6))
        return cel.rgba()
    T = np.gradient(xy, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9; N = np.c_[-T[:, 1], T[:, 0]]
    t = np.linspace(0, 1, len(xy))[:, None]
    wd = (w * np.sin(t * math.pi) ** .7)[:, 0]
    cel = Cel(c.w, c.h, 0, 0, ss=2)
    for k, (cc, ww, aa) in enumerate(((col, 1.0, alpha), (core, .45, alpha * .9))):
        A = xy + N * wd[:, None] * ww; B = xy - N * wd[:, None] * ww
        cel.fill(np.vstack([A, B[::-1]]), cc, aa)
    # drops and a broken outer line
    r = np.random.default_rng(int(f) + 7)
    for k in range(18):
        i = r.integers(0, len(xy)); p = xy[i] + N[i] * r.normal(0, wd[i] * 1.1) + np.array([0, r.uniform(0, 40)]); rr = r.uniform(1., 3.5)
        a = np.linspace(0, 2 * math.pi, 9)[:-1]; cel.fill(np.c_[p[0] + rr * np.cos(a), p[1] + rr * np.sin(a)], core, r.uniform(.3, .8))
    return cel.rgba()


def thread(c, a, b, sag=(0, 0, 0), w=3., col='#c82030', glow='#ff8a96', n=12):
    """one blood thread between two world points, sagging in the middle, drawn as a tapered line"""
    a, b = np.asarray(a, float), np.asarray(b, float); mid = (a + b) / 2 + np.asarray(sag, float)
    t = np.linspace(0, 1, n)[:, None]
    Q = (1 - t) ** 2 * a + 2 * (1 - t) * t * mid + t * t * b
    xy, z = c.project(Q); ok = z > .12
    if ok.sum() < 3: return np.zeros((c.h, c.w, 4), f32)
    xy = xy[ok]; cel = Cel(c.w, c.h, 0, 0, ss=2)
    cel.line(spl(xy, n=4), w * 2.2, glow, taper=(.15, .15), alpha=.35, seed=2)
    cel.line(spl(xy, n=4), w, col, taper=(.2, .2), seed=3)
    return cel.rgba()


def web(cam_, hub, pts, w=2.4, col='#d82030', sag=(0, 0, 0)):
    out = np.zeros((c.h, c.w, 4), f32)
    for p in pts: out = over(out, thread(cam_, hub, p, sag=sag, w=w, col=col))
    return out


def _h1(*k):
    n = 2166136261
    for q in k:
        n = ((n ^ (int(q) & 0xffffffff)) * 16777619) & 0xffffffff
    n ^= n >> 15; n = (n * 2246822519) & 0xffffffff; n ^= n >> 13; n = (n * 3266489917) & 0xffffffff; n ^= n >> 16
    return (n & 0xffffff) / 16777216.


def _bms(u, big=.18, med=.34):
    if u < big: return .85 + .30 * (u / big)
    if u < big + med: return .45 + .25 * (u - big) / med
    return .16 + .20 * (u - big - med) / (1 - big - med)


def _lickw(s, hw, root=.16, belly=.36, need=1.5, gain=1.0):
    """width of a fire tongue along its own length: pinched root, belly, needle tip"""
    s = np.clip(s, 0, 1)
    return gain * hw * np.clip(s / root, 0, 1) ** .72 * (1 - s) ** need * (1 + .55 * np.exp(-((s - belly) / .20) ** 2))


def _tongue(x, y, dx, dy, ln, hw, f, ph, bend=.20, n=22, need=1.5, gain=1.0):
    s = np.linspace(0, 1, n)
    b = np.sin(s * math.pi * 1.35 + ph + f * .38) * ln * bend * (0.25 + 0.75 * s)
    P = np.c_[x + dx * ln * s - dy * b, y + dy * ln * s + dx * b]
    T = np.gradient(P, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9; N = np.c_[-T[:, 1], T[:, 0]]
    wd = _lickw(s, hw, need=need, gain=gain) + .5
    return np.vstack([P + N * wd[:, None], (P - N * wd[:, None])[::-1]])


def blade_flame(F, cam_, f, w=26., col='#ff6a14', core='#fff3c8', alpha=.9, seed=0):
    """Hinokami Kagura: drawn fire wrapped round the blade — a ragged band under big peeled licks,
    each lick nested dark red -> orange -> pale yellow, plus embers.  No long white core: the hot spots are islands."""
    sk = F.skel(); R = sk.Rhand['R']; fd = R[:, 1] / (np.linalg.norm(R[:, 1]) + 1e-9); bk = R[:, 2]
    fist = sk.spot('fistR'); L = .92 * sk.H / 1.66
    u = np.linspace(0, 1, 96)
    bow = (np.sin(u * 2.7 + f * .19) * .030 + np.sin(u * 5.4 - f * .31) * .015) * sk.H
    Q = fist + fd * (u * L)[:, None] + bk * bow[:, None]
    xy, z = cam_.project(Q); ok = z > .12
    if ok.sum() < 12: return np.zeros((c.h, c.w, 4), f32)
    xy = xy[ok]; u = u[ok]; n = len(xy)
    T = np.gradient(xy, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9; N = np.c_[-T[:, 1], T[:, 0]]
    prof = (0.34 + 1.00 * np.sin(math.pi * np.clip(u * .98, 0, 1)) ** .80) * np.clip(1.04 - u, 0, 1) ** .34
    hw = w * prof
    base = hw + 3.0
    cel = Cel(cam_.w, cam_.h, 0, 0, ss=2)
    p0 = (float(xy[0, 0]), float(xy[0, 1])); p1 = (float(xy[-1, 0]), float(xy[-1, 1]))

    # ragged band: rim + body
    wob = 1 + .16 * np.sin(u * 13.1 + f * .61) + .09 * np.sin(u * 27.7 - f * .83)
    rim = np.vstack([xy + N * ((base + 4) * wob)[:, None], (xy - N * ((base + 4) * wob)[:, None])[::-1]])
    cel.fill_grad(rim, p0, p1, [(0., '#6a1304', 0.), (.10, '#982008', alpha * .75), (.48, '#a82608', alpha * .70), (.82, '#7c1806', alpha * .30), (1., '#5a1004', 0.)])
    body = np.vstack([xy + N * (base * wob)[:, None], (xy - N * (base * wob * .94)[:, None])[::-1]])
    cel.fill_grad(body, p0, p1, [(0., '#c83208', alpha * .55), (.12, col, alpha * .95), (.42, '#ff9a24', alpha * .97), (.68, '#ff7a18', alpha * .9), (.88, '#ffb84a', alpha * .55), (1., '#ffd67a', 0.)])

    # peeled licks, both sides: big, nested, curling outward and up
    r0 = np.random.default_rng(seed * 977 + 13)
    for side in (1, -1):
        for k in range(7):
            i = int(n * (.10 + .118 * k + .045 * math.sin(f * .47 + k * 2.1 + side)))
            i = max(2, min(n - 3, i))
            z_ = .35 + .65 * r0.random()
            ln = hw[i] * (2.0 + 2.6 * z_) * (1 + .18 * math.sin(f * .61 + k * 2.4 + side))
            out = N[i] * side
            up = np.array([0., -1.]) if out[1] > -.35 else np.array([0., 1.])
            d = out * .88 + up * .30 + T[i] * .12; d /= np.linalg.norm(d) + 1e-9
            ph = k * 1.73 + side * 1.1
            cel.fill(_tongue(xy[i][0], xy[i][1], d[0], d[1], ln * 1.10, hw[i] * .62 + 5., f, ph, bend=.20), '#8e1c06', alpha * .85)
            cel.fill(_tongue(xy[i][0], xy[i][1], d[0], d[1], ln, hw[i] * .58 + 4., f, ph, bend=.22), col, alpha * .95)
            cel.fill(_tongue(xy[i][0], xy[i][1], d[0], d[1], ln * .62, hw[i] * .26 + 2., f, ph + .9, bend=.26), '#ffc44c', alpha * .9)
            if z_ > .55:
                cel.fill(_tongue(xy[i][0], xy[i][1], d[0], d[1], ln * .34, hw[i] * .12 + 1., f, ph + 1.6, bend=.30), core, alpha * .92)

    # hot islands in the belly, pointing outward (never along the blade)
    for k in range(4):
        i = int(np.clip(n * (.24 + .16 * k + .02 * math.sin(f * .5 + k)), 2, n - 3))
        r_ = hw[i] * (.30 + .14 * math.sin(f * .43 + k * 1.7))
        ln = hw[i] * (1.5 + .6 * math.sin(f * .61 + k))
        d = N[i] * (1 if k % 2 else -1) * .72 + np.array([0., -1.]) * .45 + T[i] * .10
        d /= np.linalg.norm(d) + 1e-9
        cel.fill(_tongue(xy[i][0], xy[i][1], d[0], d[1], ln, r_, f, k * 2.3, bend=.16, need=1.2), '#ffd97a', alpha * .6)
        cel.fill(_tongue(xy[i][0], xy[i][1], d[0], d[1], ln * .55, r_ * .66, f, k * 2.3 + 1.2, bend=.18, need=1.1), core, alpha * .9)

    # fire blown past the tip
    tip = xy[-1]; td = T[-1]
    for k, sg in enumerate((-.8, -.25, .3, .85)):
        dd = td + N[-1] * sg * .95; dd /= np.linalg.norm(dd) + 1e-9
        ln = w * (.72 + .46 * (.5 + .5 * math.sin(f * .71 + k * 2.2)))
        cel.fill(_tongue(tip[0], tip[1], dd[0], dd[1], ln * 1.12, w * .24 + 4., f, k * 2.3, bend=.16), '#8e1c06', alpha * .8)
        cel.fill(_tongue(tip[0], tip[1], dd[0], dd[1], ln, w * .21 + 2.6, f, k * 2.3 + .4, bend=.18), col, alpha * .92)
        cel.fill(_tongue(tip[0], tip[1], dd[0], dd[1], ln * .52, w * .10 + 1.4, f, k * 2.3 + 1.1, bend=.22), core, alpha * .9)

    # embers
    r = np.random.default_rng(seed + int(f * 7.31))
    for k in range(20):
        i = int(r.integers(0, n)); p = xy[i] + N[i] * r.normal(0, (hw[i] + 8) * .9)
        p = p + np.array([r.normal(0, 5) + math.sin(f * .6 + k) * 4, -7 - r.uniform(4, 50)])
        rr = r.uniform(1.0, 2.8); a = np.linspace(0, 6.283, 7)[:-1]
        cel.fill(np.c_[p[0] + rr * np.cos(a), p[1] + rr * np.sin(a)], core if k % 3 else col, r.uniform(.35, .85) * alpha)
    return cel.rgba()


def glow(base, cx, cy, r, col, amt=.5):
    return comp.screen(base, comp.radial(cx, cy, r, power=2.2)[..., None] * rgb(col) * amt)


def vignette(img, amt=.12):
    return img
