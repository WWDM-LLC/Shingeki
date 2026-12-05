"""Cel ink on 2x supersampled Skia surfaces: antialiased vector fills, tapered brush ribbons, clips, groups.

The API mirrors the cairo Cel of the reference films (fill/line/clip/shade/_path/_src/ctx) so that the
clay-to-cel drawing pass can speak one language: a line is a filled variable-width polygon, never a
stroked path, and every edge is a contour that has been simplified and bent, not a spline handed to the
rasteriser."""
import numpy as np, cv2, math, skia
from . import W, H
from .paint import rgb, f32


# -------------------------------------------------------------- splines
def _cr(P, n, closed):
    P = np.asarray(P, float)
    m = len(P)
    if m < 3 and not closed:
        t = np.linspace(0, 1, max(2, n))[:, None]
        return P[0] * (1 - t) + P[-1] * t
    out = []
    segs = m if closed else m - 1
    for i in range(segs):
        if closed:
            p0, p1, p2, p3 = P[(i - 1) % m], P[i], P[(i + 1) % m], P[(i + 2) % m]
        else:
            p1, p2 = P[i], P[i + 1]
            p0 = P[i - 1] if i > 0 else 2 * p1 - p2
            p3 = P[i + 2] if i + 2 < m else 2 * p2 - p1
        d1 = max(np.hypot(*(p1 - p0)), 1e-4) ** .5
        d2 = max(np.hypot(*(p2 - p1)), 1e-4) ** .5
        d3 = max(np.hypot(*(p3 - p2)), 1e-4) ** .5
        m1 = (p2 - p1) + d2 * ((p1 - p0) / d1 - (p2 - p0) / (d1 + d2))
        m2 = (p2 - p1) + d2 * ((p3 - p2) / d3 - (p3 - p1) / (d2 + d3))
        k = max(3, int(n * d2 * d2 / 12) + 3) if n <= 0 else n
        t = np.linspace(0, 1, k, endpoint=False)[:, None]
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2; h11 = t ** 3 - t ** 2
        out.append(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2)
    out = np.concatenate(out)
    if not closed: out = np.vstack([out, P[-1]])
    return out


def spl(P, closed=False, corners=(), n=10):
    """Catmull-Rom through P.  corners = indices where the tangent breaks (sharp tips)."""
    P = np.asarray(P, float)
    c = sorted(set(int(i) % len(P) for i in corners))
    if not c: return _cr(P, n, closed)
    out = []
    if closed:
        for a, b in zip(c, c[1:] + [c[0] + len(P)]):
            seg = P[[k % len(P) for k in range(a, b + 1)]]
            out.append(_cr(seg, n, False)[:-1])
        return np.concatenate(out)
    cs = [0] + [k for k in c if 0 < k < len(P) - 1] + [len(P) - 1]
    for a, b in zip(cs[:-1], cs[1:]):
        out.append(_cr(P[a:b + 1], n, False)[:-1])
    return np.vstack(out + [P[-1:]])


def resample(P, step=2.0):
    P = np.asarray(P, float)
    d = np.hypot(*np.diff(P, axis=0).T)
    keep = np.r_[True, d > 1e-6]
    P = P[keep]
    if len(P) < 2: return P
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    n = max(3, int(s[-1] / step) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]


def noise1(n, scale, r):
    m = max(4, int(n / max(scale, 1)) + 4)
    g = r.standard_normal(m)
    x = np.linspace(0, m - 3.001, n) + 1
    i = x.astype(int); f = x - i; f = f * f * (3 - 2 * f)
    return g[i] * (1 - f) + g[np.minimum(i + 1, m - 1)] * f


def ribbon(P, w, taper=(.25, .25), press=.22, seed=0, tremor=.3, closed=False, wfun=None, tmin=.12):
    """variable-width ink polygon.  w = full width px at screen scale.  Single closed outline."""
    P = resample(P, 1.6)
    n = len(P)
    if n < 3: return None
    r = np.random.default_rng(abs(int(seed)))
    if closed and np.hypot(*(P[0] - P[-1])) > 1e-3: P = np.vstack([P, P[0]]); n += 1
    T = np.gradient(P, axis=0)
    T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9
    N = np.c_[-T[:, 1], T[:, 0]]
    t = np.linspace(0, 1, n)
    wl = np.ones(n)
    if not closed:
        if taper[0] > 0: wl *= tmin + (1 - tmin) * np.clip(t / taper[0], 0, 1) ** .7
        if taper[1] > 0: wl *= tmin + (1 - tmin) * np.clip((1 - t) / taper[1], 0, 1) ** .7
    wl *= 1 + press * np.clip(noise1(n, 26, r), -1.6, 1.6) * .6
    if wfun is not None: wl *= wfun(t)
    P = P + N * (noise1(n, 22, r) * tremor * .5)[:, None]
    hw = np.maximum(.22, .5 * w * wl)[:, None]
    return np.vstack([P + N * hw, (P - N * hw)[::-1]])


def ribbon_edges(P, w, taper=(.25, .25), press=.22, seed=0, tremor=.3, closed=False, wfun=None, tmin=.12):
    R = ribbon(P, w, taper, press, seed, tremor, closed, wfun, tmin)
    n = len(R) // 2
    return R[:n], R[n:][::-1]


def boil(P, amp, seed, scale=3):
    r = np.random.default_rng(abs(int(seed)))
    return np.asarray(P, float) + r.normal(0, amp, np.shape(P))


def xf(P, sx=1, sy=None, rot=0, tx=0, ty=0, pivot=(0, 0)):
    P = np.asarray(P, float) - pivot
    sy = sx if sy is None else sy
    c, s = math.cos(rot), math.sin(rot)
    x = P[..., 0] * sx; y = P[..., 1] * sy
    return np.stack([x * c - y * s + tx + pivot[0], x * s + y * c + ty + pivot[1]], -1)


# -------------------------------------------------------------- Skia helpers
def _col(c, alpha=1.0):
    a = np.clip(np.asarray(c, f32) if not isinstance(c, str) else rgb(c), 0, 1)
    return skia.Color(int(a[0] * 255 + .5), int(a[1] * 255 + .5), int(a[2] * 255 + .5), int(np.clip(alpha, 0, 1) * 255 + .5))


def _path(pts):
    p = skia.Path()
    polys = pts if isinstance(pts, (list, tuple)) and len(pts) and np.ndim(pts[0]) == 2 else [pts]
    for q in polys:
        q = np.asarray(q, float)
        if len(q) < 2: continue
        p.moveTo(float(q[0, 0]), float(q[0, 1]))
        for x, y in q[1:]:
            p.lineTo(float(x), float(y))
        p.close()
    return p


class _Ctx:
    """the small cairo-like facade the drawing pass uses: current path + source, fill, clip, save/restore."""

    def __init__(self, cel):
        self.c = cel

    def set_fill_rule(self, rule):
        self.c._fill_rule = 1 if int(rule) else 0

    def fill(self):
        self.c._cur.setFillType(skia.PathFillType.kEvenOdd if self.c._fill_rule else skia.PathFillType.kWinding)
        self.c.canvas.drawPath(self.c._cur, skia.Paint(AntiAlias=True, Color=self.c._curcol))

    def clip(self):
        self.c.canvas.clipPath(self.c._cur, skia.ClipOp.kIntersect, True)

    def save(self): self.c.canvas.save()

    def restore(self): self.c.canvas.restore()


class Cel:
    """One cel.  Coordinates are screen pixels; (ox, oy) is the ROI origin; ss = supersample."""

    def __init__(self, w=W, h=H, ox=0, oy=0, ss=2):
        self.w, self.h, self.ox, self.oy, self.ss = int(w), int(h), int(ox), int(oy), ss
        self.surf = skia.Surface(self.w * self.ss, self.h * self.ss)
        self.canvas = self.surf.getCanvas()
        self.canvas.scale(self.ss, self.ss)
        self.canvas.translate(-self.ox, -self.oy)
        self._nclip = 0
        self._fill_rule = 0
        self._cur = skia.Path()
        self._curcol = skia.Color(0, 0, 0, 255)
        self.ctx = _Ctx(self)

    @property
    def ctx_(self): return self.ctx

    # ---------------------------------------------------------- drawing
    def _path(self, pts):
        self._cur = _path(pts); return self

    def _src(self, col, alpha=1.0):
        self._curcol = _col(col, alpha); return self

    def fill(self, pts, col, alpha=1.0, evenodd=False):
        p = _path(pts)
        if evenodd: p.setFillType(skia.PathFillType.kEvenOdd)
        self.canvas.drawPath(p, skia.Paint(AntiAlias=True, Color=_col(col, alpha)))
        return self

    def fill_grad(self, pts, p0, p1, stops):
        cs, pos = [], []
        for c in stops:
            k = rgb(c[1]) if isinstance(c[1], str) else np.asarray(c[1], f32)
            a = c[2] if len(c) > 2 else 1.0
            cs.append(skia.Color(int(k[0] * 255 + .5), int(k[1] * 255 + .5), int(k[2] * 255 + .5), int(np.clip(a, 0, 1) * 255 + .5)))
            pos.append(float(c[0]))
        sh = skia.GradientShader.MakeLinear([skia.Point(float(p0[0]), float(p0[1])), skia.Point(float(p1[0]), float(p1[1]))], cs, pos)
        self.canvas.drawPath(_path(pts), skia.Paint(AntiAlias=True, Shader=sh))
        return self

    def grad(self, pts, p0, p1, stops):
        return self.fill_grad(pts, p0, p1, stops)

    def clip(self, pts):
        self.canvas.save()
        self.canvas.clipPath(_path(pts), skia.ClipOp.kIntersect, True)
        self._nclip += 1
        return self

    def unclip(self):
        if self._nclip:
            self.canvas.restore(); self._nclip -= 1
        return self

    def shade(self, pts, col, within=None, alpha=1.0):
        if within is not None: self.clip(within)
        self.fill(pts, col, alpha)
        if within is not None: self.unclip()
        return self

    def line(self, P, w=2.4, col='#2b1d1c', taper=(.25, .25), press=.22, seed=0, tremor=.3, alpha=1.0,
             closed=False, wfun=None, tmin=.12):
        if closed:
            P = resample(np.asarray(P, float), 2.0)
            n = len(P)
            if n < 4: return self
            T = np.gradient(np.vstack([P, P[:1]]), axis=0)[:n]
            T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9
            N = np.c_[-T[:, 1], T[:, 0]]
            hw = np.maximum(.22, .5 * w * np.ones(n))[:, None]
            p = skia.Path(); p.setFillType(skia.PathFillType.kEvenOdd)
            for q in (P + N * hw, P - N * hw):
                p.moveTo(float(q[0, 0]), float(q[0, 1]))
                for x, y in q[1:]: p.lineTo(float(x), float(y))
                p.close()
            self.canvas.drawPath(p, skia.Paint(AntiAlias=True, Color=_col(col, alpha)))
        else:
            R = ribbon(P, w, taper, press, seed, tremor, closed, wfun, tmin)
            if R is None: return self
            self.fill(R, col, alpha)
        return self

    def group(self):
        self.canvas.saveLayer(skia.Paint(AntiAlias=True))
        return self

    def ungroup(self, alpha=1.0):
        self.canvas.restore()
        return self

    def rgba(self):
        """premultiplied float RGBA of the ROI at 1x"""
        self.canvas.flush()
        a = self.surf.makeImageSnapshot().toarray()
        if self.ss != 1:
            a = cv2.resize(a, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return a.astype(f32) / 255.

    def layer(self, h=H, w=W):
        f = self.rgba()
        out = np.zeros((h, w, 4), f32)
        paste(out, f, self.ox, self.oy)
        return out

    def rgb(self, h=H, w=W):
        return self.layer(h, w)[..., :3]


def paste(dst, src, ox, oy):
    h, w = dst.shape[:2]; sh, sw = src.shape[:2]
    x0, y0 = max(0, ox), max(0, oy); x1, y1 = min(w, ox + sw), min(h, oy + sh)
    if x1 <= x0 or y1 <= y0: return
    dst[y0:y1, x0:x1] = src[y0 - oy:y1 - oy, x0 - ox:x1 - ox]


def over_roi(base, src, ox, oy, opacity=1.0):
    h, w = base.shape[:2]; sh, sw = src.shape[:2]
    x0, y0 = max(0, ox), max(0, oy); x1, y1 = min(w, ox + sw), min(h, oy + sh)
    if x1 <= x0 or y1 <= y0: return base
    s = src[y0 - oy:y1 - oy, x0 - ox:x1 - ox] * opacity
    b = base[y0:y1, x0:x1]
    base[y0:y1, x0:x1] = b * (1 - s[..., 3:4]) + s[..., :3]
    return base


# -------------------------------------------------------------- stroke vocabulary
def outline(cel, P, w=3.0, col='#17131a', seed=0, closed=True, press=.35, corners=(), breaks=0, tremor=.25, gaps=None, alpha=1.0):
    """ink a closed contour like a pen: split at sharp corners so every stroke tapers into its corner."""
    P = resample(np.asarray(P, float), 2.0)
    if closed: P = np.vstack([P, P[:1]])
    T = np.diff(P, axis=0); ang = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
    k = 4
    turn = np.abs(ang[k:] - ang[:-k]) if len(ang) > k else np.zeros(0)
    idx = []
    j = 0
    while j < len(turn):
        if turn[j] > .85:
            e = j
            while e + 1 < len(turn) and turn[e + 1] > .85: e += 1
            idx.append(int(j + np.argmax(turn[j:e + 1])) + k // 2 + 1); j = e + k
        j += 1
    cut = [0] + [q for q in idx if 3 < q < len(P) - 3] + [len(P) - 1]
    r = np.random.default_rng(abs(int(seed)) + 5)
    gp = list(gaps or [])
    for _ in range(breaks):
        g = r.uniform(.05, .9); gp.append((g, g + r.uniform(.008, .022)))
    for q, (a, b) in enumerate(zip(cut[:-1], cut[1:])):
        seg = P[a:b + 1]
        if len(seg) < 4: continue
        parts = [seg]
        for g0, g1 in gp:
            i0, i1 = int(g0 * len(P)), int(g1 * len(P))
            np_ = []
            for s in parts:
                off = a if s is seg else None
                if off is None: np_.append(s); continue
                l0, l1 = i0 - a, i1 - a
                if 4 < l0 < len(s) - 4: np_ += [s[:l0], s[min(l1, len(s) - 4):]]
                else: np_.append(s)
            parts = np_
        for s in parts:
            if len(s) >= 4: cel.line(s, w, col, taper=(.16, .16), press=press, seed=seed * 31 + q, tremor=tremor, tmin=.32, alpha=alpha)
    return cel


def shape(cel, P, fill, w=3.0, ink='#17131a', seed=0, **k):
    Ps = P if isinstance(P, list) else [P]
    cel.fill(Ps, fill)
    if w > 0:
        for i, q in enumerate(Ps): outline(cel, q, w, ink, seed + i, **k)
    return cel


def brush(cel, P, w, col, seed=0, taper=(.2, .35), press=.3, tremor=.35, alpha=1.0, dry=0, bristle=.04):
    P = np.asarray(P, float)
    R = ribbon(P, w, taper, press, seed, tremor, tmin=.18)
    if R is None: return cel
    cel.fill(R, col, alpha)
    if bristle > 0:
        r = np.random.default_rng(abs(int(seed)) + 13)
        n = 2 if w < 8 else 3
        for i in range(n):
            off = (i - (n - 1) / 2) * w * .26
            Q = boil(P + np.array([0, off]), w * .04, seed + i * 7)
            ww = max(.6, w * r.uniform(.06, .13))
            cel.line(Q, ww, col, taper=(.3, .5), press=.4, seed=seed + i * 11, tremor=.4, alpha=alpha * r.uniform(.3, .6), tmin=.05)
    return cel
