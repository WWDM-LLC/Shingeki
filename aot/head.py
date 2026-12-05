"""Heads for kag.fig: one 3-D head construction authored in front coordinates, drawn as an inked anime
face at any angle; hair as layered 3-D locks; hanafuda earrings, bamboo muzzle, demon eyes.

Nothing is textured: each eyelid, brow, lash and lock is a filled contour, and its weight follows the
drawing scale (px from eye line to chin) the way a pen changes weight as the camera comes close."""
import numpy as np, math, cv2
from .paint import rgb, f32, smooth, mix
from .ink import Cel, spl, resample
from . import kit
from .head3 import Head
from .draw import _mixc

PI = math.pi

A_BOY = [(-1.0, .11), (-.96, .22), (-.90, .34), (-.78, .47), (-.62, .57), (-.40, .645), (-.14, .690), (.12, .705), (.36, .71), (.62, .685), (.82, .545), (.94, .33), (1.0, .05)]
A_GIRL = [(-1.0, .13), (-.96, .24), (-.90, .36), (-.78, .49), (-.60, .58), (-.38, .66), (-.14, .705), (.10, .72), (.34, .72), (.58, .695), (.79, .555), (.92, .34), (1.0, .05)]

CHAR = dict(
    eren=dict(a=A_BOY, nose=(.095, -.10, -.40, -.455, .135), ear=(.72, .10, -.40, -.10), cheek=.032, socket=.038,
              skin=('#f6dcbc', '#e6bc90', '#c08a62', '#875740'), hair=('#7a5636', '#64442a', '#422c1a', '#2a1c10', '#a87848'),
              iris=('#3a6a3a', '#5a8a4a', '#2a4a2a'), brow='#4a3020', line='#241318', lash='#1a0f14'),
    mikasa=dict(a=A_GIRL, nose=(.08, -.11, -.40, -.45, .12), ear=(.73, .11, -.40, -.11), cheek=.034, socket=.040,
                skin=('#f2d4b4', '#e0b489', '#b5805c', '#7d503c'), hair=('#20202e', '#16161f', '#0c0c12', '#060608', '#3a3a4a'),
                iris=('#5a6a7a', '#7a8a9a', '#3a4a5a'), brow='#1a1a24', line='#241318', lash='#160c18'),
    levi=dict(a=A_BOY, nose=(.09, -.10, -.41, -.46, .13), ear=(.71, .10, -.40, -.10), cheek=.030, socket=.044,
              skin=('#f2d4b4', '#e0b489', '#b5805c', '#7d503c'), hair=('#24242e', '#181820', '#0e0e14', '#07070a', '#40404e'),
              iris=('#5a6a7a', '#7a8a9a', '#3a4a5a'), brow='#1a1a24', line='#241318', lash='#1a0f14'),
    titan=dict(a=A_BOY, nose=(.095, -.10, -.40, -.455, .135), ear=(.72, .10, -.40, -.10), cheek=.032, socket=.038,
               skin=('#e8d4bc', '#d4b898', '#a88468', '#785840'), hair=('#3a2c20', '#2c2018', '#1c1410', '#100c08', '#5a4a3a'),
               iris=('#3a2c20', '#5a4a3a', '#2c2018'), brow='#2c2018', line='#241318', lash='#1a0f14', fangs=True),
    colossal=dict(a=A_BOY, nose=(.095, -.10, -.40, -.455, .135), ear=(.72, .10, -.40, -.10), cheek=.032, socket=.038,
                  skin=('#c8584a', '#a83828', '#7c2018', '#4c1210'), hair=('#3a2c20', '#2c2018', '#1c1410', '#100c08', '#5a4a3a'),
                  iris=('#3a2c20', '#5a4a3a', '#2c2018'), brow='#2c2018', line='#241318', lash='#1a0f14', fangs=True),
)

DEF_EXPR = dict(eren='calm', mikasa='calm', levi='calm', titan='calm', colossal='calm')


def pose_info(cam, sk):
    c = sk.head; p, z = cam.project(c); t = cam.eye - c; D = np.linalg.norm(t); t = t / D
    up = -cam.R[1]; r = np.cross(up, t); r /= np.linalg.norm(r) + 1e-9; u = np.cross(t, r); M = np.stack([-sk.Rh[:, 0], sk.Rh[:, 2], sk.Rh[:, 1]], 1); R = np.stack([r, u, t]) @ M
    pitch = math.asin(float(np.clip(-R[2, 1], -1, 1))); yaw = math.atan2(-R[2, 0], R[2, 2]); cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Q = R @ np.array([[cy, 0, sy], [-sp * sy, cp, sp * cy], [-cp * sy, -sp, cp * cy]]).T; roll = -math.atan2(Q[1, 0], Q[0, 0]); s = cam.f / max(float(z), .05) * sk.u
    return dict(x=float(p[0]), y=float(p[1]), s=float(s), z=float(z), u=sk.u, R=R, yaw=yaw, pitch=pitch, roll=roll, persp=float(min(.42, sk.u / D)), view=np.stack([r, u, t]), H=None, world=c)


def surf(H, th, y):
    """point and outward normal on the head surface at azimuth theta (0 front) and height y"""
    a = np.interp(y, H.yy, H.A); f = np.interp(y, H.yy, H.F); b = np.interp(y, H.yy, H.B); p = H.k['p']; sx, cz = math.sin(th), math.cos(th)
    r = (abs(sx) ** p + abs(cz) ** p) ** (-1 / p); d = f if cz >= 0 else b
    n = np.array([sx / max(a, .18), (y - .10) * .95, cz / max(d, .18)]); n /= np.linalg.norm(n)
    return np.array([a * sx * r, y, d * cz * r]), n


def curve3(C, n=24):
    C = np.asarray(C, float)
    if len(C) < 4: return np.linspace(C[0], C[-1], n)
    out = []
    for i in range(len(C) - 1):
        p0 = C[i - 1] if i > 0 else 2 * C[i] - C[i + 1]
        p1, p2 = C[i], C[i + 1]
        p3 = C[i + 2] if i + 2 < len(C) else 2 * p2 - p1
        t = np.linspace(0, 1, max(3, n // (len(C) - 1)), endpoint=(i == len(C) - 2))[:, None]
        out.append((2 * t ** 3 - 3 * t ** 2 + 1) * p1 + (t ** 3 - 2 * t ** 2 + t) * (p2 - p0) / 2 + (-2 * t ** 3 + 3 * t ** 2) * p2 + (t ** 3 - t ** 2) * (p3 - p1) / 2)
    return np.vstack(out)


class HD:
    """draws one head onto a Cel.  All 2-D coordinates are front-face coordinates; P() puts them on
    the head surface, P3() takes free 3-D points, and P2() takes already-screen pixels."""

    def __init__(self, cel, H, ch, lw, pal, seed=0):
        self.c, self.H, self.C, self.lw, self.pal, self.seed = cel, H, CHAR[ch], lw, pal, seed
        self.ink = pal.ink

    # ---- projection
    def P(self, xy, dz=0.):
        return self.H.P(np.asarray(xy, float), dz)

    def P3(self, Q):
        return self.H.P3(np.asarray(Q, float))

    def s(self): return self.H.s

    # ---- ink
    def line(self, P, w, col, taper=(.25, .25), closed=False, seed=0, press=.3):
        self.c.line(P, max(.5, w), col, taper=taper, closed=closed, seed=seed, press=press, tremor=.25, tmin=.30)

    def shape(self, P, fill, w, ink=None, seed=0, closed=True):
        self.c.fill(P, fill)
        if w > 0: self.line(P, w, ink or self.ink, closed=closed, seed=seed, taper=(.12, .12))

    # ---- eye
    def eye(self, e, X, expr):
        H, lw, C = self.H, self.lw, self.C
        yc = .005 + X.get('eye_y', 0.); hh = X.get('eye_h', 1.0); close = X.get('eye_close', 0.)
        cx = .325
        if close > .8:
            P = self.P(spl(np.array([(e * (cx - .175), yc - .018), (e * (cx - .03), yc + .036), (e * (cx + .13), yc + .014), (e * (cx + .18), yc - .014)]), n=6), .006)
            self.line(P, lw * .95, C['lash'], taper=(.2, .2), seed=11 + e); return
        top = yc + .072 * hh * (1 - .40 * close); bot = yc - .060 * hh * (1 - .65 * close)
        shape = np.array([(e * (cx - .195), yc - .010), (e * (cx - .150), top - .022), (e * (cx - .055), top), (e * (cx + .060), top - .014), (e * (cx + .165), yc + .014),
                          (e * (cx + .205), yc + .002), (e * (cx + .145), bot + .016), (e * (cx + .025), bot - .006), (e * (cx - .105), bot + .020)])
        # lash: a heavy stroke along the upper lid, heavier on the outer corner
        lid = self.P(spl(shape[:6], n=7), .006)
        T = np.gradient(lid, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9; N = np.c_[-T[:, 1], T[:, 0]]
        t = np.linspace(0, 1, len(lid))[:, None]
        wl = (lw * (0.7 + 1.0 * t))[:, 0]
        self.c.fill(np.vstack([lid + N * (wl * .55)[:, None], (lid - N * (wl * .10)[:, None])[::-1]]), C['lash'])
        # white of the eye
        white = mix(rgb('#ffffff'), rgb('#eef2f6'), .0)
        self.c.fill(self.P(shape, .006), white)
        # iris (clipped inside the almond)
        a = np.linspace(0, 2 * PI, 22)[:-1]
        ix, iy = e * cx, yc + .004; rad = .064 * hh
        if C.get('slit'): q = np.c_[ix + .026 * np.cos(a), iy + .072 * np.sin(a)]
        else: q = np.c_[ix + rad * np.cos(a), iy + rad * 1.12 * np.sin(a)]
        Q = self.P(q, .007)
        self.c.clip(self.P(shape, .006))
        self.c.fill(Q, rgb(C['iris'][1]))
        self.c.fill(self.P(np.c_[ix + rad * .52 * np.cos(a) - rad * .16, iy + rad * .52 * np.sin(a) + rad * .20], .007), rgb(C['iris'][0]), .92)
        self.c.fill(self.P(np.c_[ix + rad * .26 * np.cos(a) + rad * .24, iy + rad * .26 * np.sin(a) - rad * .24], .007), rgb(C['iris'][2]), .65)
        self.c.fill(self.P(np.c_[ix + rad * .86 * np.cos(a), iy + rad * 1.02 * np.sin(a)], .007), rgb(C['line']), .55)
        self.c.fill(self.P(np.c_[ix + rad * .55 * np.cos(a), iy + rad * .72 * np.sin(a)], .007), rgb(C['iris'][2]), .75)
        self.c.unclip()
        # pupil and highlights
        if not C.get('slit'):
            self.c.fill(self.P(np.c_[ix + .022 * np.cos(a), iy + .030 * np.sin(a)], .008), rgb('#201015'))
        self.c.fill(self.P(np.c_[ix - .020 + .016 * np.cos(a), iy + .028 + .018 * np.sin(a)], .008), rgb('#ffffff'), .96)
        self.c.fill(self.P(np.c_[ix + .022 + .008 * np.cos(a), iy - .014 + .009 * np.sin(a)], .008), rgb('#ffffff'), .72)
        # lower lid line
        ll = self.P(spl(shape[5:], n=6), .006)
        self.line(ll, lw * .58, _mixc(C['line'], C['skin'][2], .50), taper=(.12, .35), seed=27 + e)

    # ---- brow
    def brow(self, e, X):
        C, lw = self.C, self.lw
        by = .115 + X.get('brow_y', 0.); arch = X.get('brow_arch', .0); ang = X.get('brow_ang', .0); wd = X.get('brow_w', 1.0)
        pts = np.array([(e * .10, by - .016), (e * .20, by + .012 + arch), (e * .34, by + .026 + arch), (e * .48, by + .014 + arch * .3), (e * .55, by + .002)]) * np.array([wd, 1.])
        pts[:, 1] -= ang * pts[:, 0] * .10
        P = self.P(pts, .006)
        T = np.gradient(P, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9; N = np.c_[-T[:, 1], T[:, 0]]
        hw = (np.array([.26, .74, 1.00, .66, .24]) * (lw * .55))[:, None]
        self.c.fill(np.vstack([P + N * hw, (P - N * hw)[::-1]]), rgb(C['brow']))
        self.line(P, lw * .5, _mixc(C['brow'], C['line'], .35), taper=(.25, .6), seed=31 + e)

    # ---- nose
    def nose(self, X):
        C, lw = self.C, self.lw; n = self.H.nose_profile(); P = self.P3(n[3:7])
        self.line(P, lw * .62, _mixc(C['line'], C['skin'][2], .35), taper=(.15, .55), seed=5)
        if X.get('nose_shadow', 1):
            q = self.P3(np.array([n[4] + [0, .02, 0], n[5] + [.014, -.008, -.01], n[5] + [.048, -.012, -.05], n[4] + [.034, .016, -.038]]))
            self.c.fill(q, rgb(C['skin'][2]), .5)

    # ---- mouth
    def mouth(self, X, expr):
        C, lw = self.C, self.lw
        mood = X.get('mouth', expr); my = -.635 + X.get('mouth_y', 0.)
        op = dict(calm=0., smile=.55, grin=.9, shout=1., rage=.85, pain=.7, laugh=.95, grit=.25).get(mood, 0.)
        if op < .2:
            P = self.P(spl(np.array([(-.135, my - .004 + (.022 if mood == 'smile' else 0)), (0, my + (.006 if mood != 'smile' else -.014)), (.14, my - .004 + (.028 if mood == 'smile' else 0))]), n=6), .006)
            self.line(P, lw * .82, _mixc(C['line'], rgb('#5a1a1a'), .35), taper=(.25, .25), seed=7); return
        if mood == 'grin':
            M = [(-.18, my + .03), (-.08, my - .015), (0, my - .03), (.08, my - .015), (.18, my + .03), (.12, my - .05), (0, my - .075), (-.12, my - .05)]
        elif mood in ('shout', 'laugh'):
            M = [(-.15, my + .04), (0, my + .075), (.15, my + .04), (.17, my - .07), (.08, my - .13), (-.08, my - .13), (-.17, my - .07)]
        else:
            M = [(-.16, my + .01), (-.10, my + .05), (.10, my + .05), (.16, my + .01), (.12, my - .06), (-.12, my - .06)]
        P = self.P(spl(np.array(M), closed=True, n=4), .006)
        self.c.fill(P, rgb('#4a1420')); self.c.clip(P)
        self.c.fill(self.P(np.array([(-.14, my + .06), (.14, my + .06), (.10, my - .01), (-.10, my - .01)]), .006), rgb('#8a2a30'), .8)
        self.c.unclip()
        self.line(P, lw * .92, _mixc(C['line'], rgb('#3a0a10'), .5), closed=True, seed=9)
        if C.get('fangs') and mood in ('grin', 'rage', 'shout'):
            for s in (-1, 1):
                self.c.fill(self.P(np.array([(s * .12, my + .045), (s * .095, my + .045), (s * .108, my + .002)]), .006), rgb('#fff8ee'))
        return

    # ---- hair
    def _lock(self, th, y, tip, wd, bulge=.20, bend=0., sway=(0, 0)):
        """one pointed lock: root on the skull (two points across the growth axis) -> tip"""
        r, n = surf(self.H, math.radians(th), y)
        tip = np.asarray(tip, float) + np.array([sway[0] * .05, sway[1] * .03, 0]) * (.5 + .5 * abs(th) / 110)
        d = tip - r; L = np.linalg.norm(d); d /= L + 1e-9
        e = np.cross(d, n); e /= np.linalg.norm(e) + 1e-9
        a = self.H.P3(np.array([r - e * wd * .5]))[0]; b = self.H.P3(np.array([r + e * wd * .5]))[0]
        t = self.H.P3(np.array([tip]))[0]
        return kit.spike(a, t, b, bulge, bend)

    def hair(self, back, X):
        C, lw, H = self.C, self.lw, self.H; hc = C['hair']
        wind = np.asarray(X.get('wind', (0, 0)), float)
        if back:
            sk = H.skull(); c = sk.mean(0); P = c + (sk - c) * 1.10; P[:, 1] = P[:, 1] - H.s * .03
            self.c.fill(P, rgb(hc[2]))
            if C.get('ribbons'):
                for th in (-30, 30, -70, 70, -104, 104):
                    poly = self._lock(th, .58, (math.sin(math.radians(th)) * .95, -.72, -.18), .14, .26, sway=(wind[0] * .5, 0))
                    self.c.fill(poly, rgb(hc[1]))
            return
        cap = H._sil([H._mesh(.42, 1.02, 1.0)])
        self.c.fill(cap, rgb(hc[2]))
        if C is CHAR['eren']:
            FR = [(-80, .66, (-1.06, .36, -.14), .155), (-68, .69, (-.92, .20, -.12), .160), (-54, .71, (-.74, .34, -.10), .165),
                  (-40, .72, (-.56, .16, -.08), .160), (-26, .73, (-.34, .28, -.06), .165), (-12, .74, (-.12, .14, -.05), .160),
                  (0, .74, (.00, .30, -.04), .155), (12, .74, (.12, .16, -.05), .160), (26, .73, (.34, .30, -.06), .165),
                  (40, .72, (.56, .14, -.08), .160), (54, .71, (.74, .32, -.10), .165), (68, .69, (.92, .18, -.12), .160), (80, .66, (1.06, .34, -.14), .155)]
            CR = [(0, .86, (0, 1.24, .06), .090), (-30, .84, (-.42, 1.14, .04), .085), (32, .84, (.44, 1.12, .04), .085), (-58, .80, (-.76, .94, -.02), .078), (60, .78, (.78, .92, -.02), .078)]
            SD = [(-86, .56, (-1.12, .16, -.30), .095), (88, .54, (1.14, .14, -.30), .095)]
        elif C is CHAR['mikasa']:
            FR = [(-72, .70, (-.98, .34, -.12), .165), (-56, .72, (-.80, .26, -.10), .160), (-40, .73, (-.60, .18, -.08), .160),
                  (-24, .74, (-.36, .28, -.06), .160), (-8, .75, (-.12, .16, -.05), .160), (8, .75, (.12, .24, -.05), .160),
                  (24, .74, (.36, .14, -.06), .160), (40, .73, (.60, .30, -.08), .160), (56, .72, (.80, .20, -.10), .160), (72, .70, (.98, .32, -.12), .165)]
            CR = [(0, .88, (0, 1.28, .06), .100), (-32, .86, (-.44, 1.18, .04), .095), (34, .86, (.46, 1.16, .04), .095)]
            SD = [(-84, .60, (-1.18, .05, -.28), .130), (86, .58, (1.20, .03, -.28), .130)]
        else:
            FR = [(-72, .68, (-.92, .30, -.10), .140), (-56, .70, (-.74, .24, -.08), .135), (-40, .71, (-.56, .20, -.06), .135),
                  (-24, .72, (-.34, .16, -.05), .135), (-8, .73, (-.12, .14, -.04), .135), (8, .73, (.12, .14, -.04), .135),
                  (24, .72, (.34, .16, -.05), .135), (40, .71, (.56, .20, -.06), .135), (56, .70, (.74, .24, -.08), .135), (72, .68, (.92, .30, -.10), .140)]
            CR = [(0, .86, (0, 1.18, .04), .080), (-34, .84, (-.46, 1.06, .02), .076), (36, .84, (.48, 1.04, .02), .076)]
            SD = [(-86, .56, (-1.04, .18, -.28), .085), (88, .54, (1.06, .16, -.28), .085)]
        # fringe locks, from the hairline down over the forehead; root edge overlaps the cap
        tips = []
        for i, (th, y, tip, wd) in enumerate(FR):
            poly = self._lock(th, y, tip, wd, .26, 0., sway=(wind[0] * .08, wind[1] * .05))
            self.c.fill(poly, rgb(hc[1]))
            tips.append((poly, th, tip))
        # the fringe silhouette: a single jagged line through the lock tips, not a cage of outlines
        tipP = self.H.P3(np.array([t for _, _, t in tips]))
        tipP = tipP[np.argsort(tipP[:, 0])]
        self.line(tipP, lw * .95, _mixc(C['line'], hc[3], .40), taper=(.10, .10), seed=41, press=.15)
        # strands: dark, thin, from the crown to the tips, only inside the mass
        for i, (poly, th, tip) in enumerate(tips):
            if i % 2: continue
            a = np.array([math.sin(math.radians(th)) * .30, .86, .18])
            b = np.array([math.sin(math.radians(th)) * .55, .50, .16])
            c = np.array([tip[0] * .82, tip[1] + .06, .05])
            Q = self.H.P3(curve3(np.array([a, b, c]), 12))
            self.line(Q, lw * .40, _mixc(hc[3], hc[2], .55), taper=(.2, .4), seed=50 + i)
        # crown locks
        for i, (th, y, tip, wd) in enumerate(CR):
            poly = self._lock(th, y, tip, wd, .20, 0., sway=(wind[0] * .06, wind[1] * .04))
            self.c.fill(poly, rgb(hc[1]))
            self.line(poly, lw * .85, _mixc(C['line'], hc[3], .35), closed=True, seed=60 + i, taper=(.15, .15))
        # side locks (short for the boys, long for Nezuko)
        if C is CHAR['mikasa']:
            for sg in (-1, 1):
                for k in range(3):
                    root = np.array([sg * (.58 + .05 * k), .58 - .07 * k, .10])
                    tip = np.array([sg * (.74 + .12 * k), -.62 - .20 * k, -.12 - .08 * k])
                    mid = (root + tip) / 2 + np.array([sg * .12, -.04, .24])
                    Q = self.H.P3(curve3(np.array([root, mid, tip]), 16))
                    T = np.gradient(Q, axis=0); T /= np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9; N = np.c_[-T[:, 1], T[:, 0]]
                    u = np.linspace(0, 1, len(Q)); hw = (H.s * .055 * np.sin(np.clip(u * 1.15, 0, 1) * PI) ** .55)[:, None]
                    poly = np.vstack([Q + N * hw, (Q - N * hw)[::-1]])
                    self.c.fill(poly, rgb(hc[1]))
                    self.line(poly, lw * .60, _mixc(C['line'], hc[3], .45), closed=True, seed=80 + sg * 3 + k, taper=(.2, .3))
        else:
            for i, (th, y, tip, wd) in enumerate(SD):
                poly = self._lock(th, y, tip, wd, .22, 0., sway=(wind[0] * .06, wind[1] * .04))
                self.c.fill(poly, rgb(hc[1]))
                self.line(poly, lw * .70, _mixc(C['line'], hc[3], .42), closed=True, seed=90 + i, taper=(.15, .25))
        # a sheen across the crown, painted as one soft plane
        self.c.fill(H.P3(np.array([(-.42, 1.02, .30), (.42, 1.02, .30), (.46, .88, .38), (0, .94, .40), (-.46, .88, .38)])), rgb(hc[4]), .18)

    # ---- face extras
    def scar(self, X):
        C = self.C
        if not C.get('scar') or X.get('scar', 1) <= 0: return
        pts = np.array([(.04, .30), (.10, .22), (.16, .29), (.23, .20), (.31, .27), (.27, .36), (.20, .32), (.14, .40), (.09, .34), (.03, .38)])
        P = self.P(pts, .006)
        self.c.fill(P, rgb('#b06a52'), .95)
        self.c.clip(P)
        self.c.fill(self.P(pts * np.array([.45, .85]) + np.array([.16, .05])), rgb('#8f4a38'), .65)
        self.c.unclip()
        self.line(P, self.lw * .55, _mixc(C['line'], rgb('#6a2014'), .55), closed=True, seed=19, taper=(.2, .2))
        for a, b in (((.12, .28), (.20, .24)), ((.20, .26), (.28, .21)), ((.28, .28), (.35, .24))):
            self.line(self.P(np.array([a, b]), .007), self.lw * .45, _mixc(C['line'], rgb('#8a3a2a'), .4), taper=(.3, .3), seed=20)

    def earrings(self, f):
        C = self.C
        if not C.get('earrings'): return
        for s in (-1, 1):
            E = self.H.ear(s)
            if E['vis'] < .02: continue
            root = self.P3(np.array([(s * .70, -.28, -.10)]))[0]
            sw = math.sin(f * .16 + s * 1.3) * .10
            base = root + np.array([0, self.H.s * .085])
            rt = np.array([1., 0.]) + np.array([0, 1.]) * sw; rt /= np.linalg.norm(rt)
            up = np.array([0, -1.]); up = up - rt * (up @ rt); up /= np.linalg.norm(up)
            rad = self.H.s * .072
            # the cord from the ear to the plate
            cord = root + np.array([0, self.H.s * .004])
            self.line(np.array([cord, cord + up * self.H.s * .052 + rt * s * self.H.s * .010]), self.lw * .75, rgb('#8a4a3a'), taper=(.2, .3), seed=56 + s)
            # white plate, a red ring, a white core and a red sun
            a = np.linspace(0, 2 * PI, 26)[:-1]
            disc = np.c_[base[0] + rt[0] * rad * np.cos(a) + up[0] * rad * 1.18 * np.sin(a), base[1] + rt[1] * rad * np.cos(a) + up[1] * rad * 1.18 * np.sin(a)]
            self.c.fill(disc, rgb('#f8f2e6'))
            ring = np.c_[base[0] + rt[0] * rad * .74 * np.cos(a) + up[0] * rad * .88 * np.sin(a), base[1] + rt[1] * rad * .74 * np.cos(a) + up[1] * rad * .88 * np.sin(a)]
            self.c.fill(ring, rgb('#c3202e'))
            core = np.c_[base[0] + rt[0] * rad * .52 * np.cos(a) + up[0] * rad * .62 * np.sin(a), base[1] + rt[1] * rad * .52 * np.cos(a) + up[1] * rad * .62 * np.sin(a)]
            self.c.fill(core, rgb('#f8f2e6'))
            sun = np.c_[base[0] + rt[0] * rad * .26 * np.cos(a) + up[0] * rad * .31 * np.sin(a), base[1] + rt[1] * rad * .26 * np.cos(a) + up[1] * rad * .31 * np.sin(a)]
            self.c.fill(sun, rgb('#c3202e'))
            self.line(disc, self.lw * .70, _mixc(C['line'], rgb('#4a2018'), .5), closed=True, seed=57 + s, taper=(.12, .12))

    def muzzle(self, X):
        C = self.C
        if not C.get('muzzle') or X.get('muzzle', 1) <= 0: return
        y0 = -.585 + X.get('mouth_y', 0.); w0 = .285; h0 = .062
        # body: a rounded rectangle on the face surface
        top = self.P(np.array([(-w0, y0 + h0), (w0, y0 + h0)]), .035)
        bot = self.P(np.array([(-w0, y0 - h0), (w0, y0 - h0)]), .035)
        cap = np.vstack([top, bot[::-1]])
        self.c.fill(cap, rgb('#7c9a5c'))
        # cylinder shading: a dark lower band and a light upper edge
        self.c.fill(np.vstack([self.P(np.array([(-w0, y0 + h0 * .2), (w0, y0 + h0 * .2)]), .034), bot[::-1]]), rgb('#5c7644'), .85)
        self.c.fill(np.vstack([top, self.P(np.array([(-w0, y0 + h0 * .55), (w0, y0 + h0 * .55)]), .036)[::-1]]), rgb('#a8c284'), .55)
        # rounded ends
        for sg in (-1, 1):
            a = np.linspace(0, 2 * PI, 18)[:-1]
            self.c.fill(self.P(np.c_[sg * w0 + .022 * np.cos(a), y0 + h0 * .55 * np.sin(a)], .035), rgb('#6b8a52'))
        # bamboo joints: two thin dark rings across the tube
        for xx in (-.09, .09):
            self.line(self.P(np.array([(xx, y0 + h0), (xx, y0 - h0)]), .036), self.lw * .55, rgb('#4e6a3a'), taper=(.3, .3), seed=63)
        # rope bindings
        for xx in (-.19, .19):
            q = self.P(np.array([(xx, y0 + h0), (xx, y0 - h0)]), .037)
            self.line(q, self.lw * 1.25, rgb('#b8362e'), taper=(.2, .2), seed=61)
            self.line(q + np.array([0, -2]), self.lw * .45, rgb('#e07a64'), taper=(.2, .4), seed=64)
        # silhouette
        self.line(cap, self.lw * .65, rgb('#2a1a12'), closed=True, seed=62, taper=(.12, .12))

    def ribbons(self, f):
        C = self.C
        if not C.get('ribbons'): return
        for s in (-1, 1):
            r0 = self.P3(np.array([(s * .52, .62, .30)]))[0]
            sw = math.sin(f * .18 + s) * .08
            L = self.H.s * .28
            d = np.array([sw * 8 + s * 6, 1.0]) * L / (np.linalg.norm(np.array([sw * 8 + s * 6, 1.0])))
            tip = r0 + d
            T = np.gradient(np.array([r0, (r0 + tip) / 2 + np.array([s * 7, 0]), tip]), axis=0)
            # a bow knot and two falling tails
            a = np.linspace(0, 2 * PI, 14)[:-1]
            self.c.fill(np.c_[r0[0] + .022 * self.H.s * np.cos(a), r0[1] + .016 * self.H.s * np.sin(a)], rgb('#d96a86'))
            for t in (-1, 1):
                tail = self.P(np.array([(s * .5, .60), (s * .50 + t * .03, .40), (s * .50 + t * .05, .20)]), .0)
                tail = tail + np.array([sw * 6 + s * 3, 0])
                self.line(tail, self.lw * .9, rgb('#d96a86'), taper=(.2, .4), seed=70 + s * t)


# ------------------------------------------------------------------ render
def render(s, hi, roi):
    ch = s.fig.char; C = CHAR[ch]; pal = s.pal
    X = dict(s.expr or {}) if isinstance(s.expr, dict) else {}
    if isinstance(s.expr, str): X['mouth'] = s.expr
    x0, y0, x1, y1 = roi
    H = Head(**{k: C[k] for k in ('a', 'nose', 'ear', 'cheek', 'socket')}).pose(hi['x'], hi['y'], hi['s'], hi['yaw'], hi['pitch'], hi['roll'], hi['persp'])
    H.R = hi['R']
    cel = Cel(x1 - x0, y1 - y0, x0, y0, ss=2 if hi['s'] > 16 else 3)
    D = HD(cel, H, ch, max(.6, hi['s'] * .0175), pal, s.seed)
    D.hair(True, X)
    face = H.face(); skull = H.skull(); sk = C['skin']
    # skin: flat lit tone; a curved cheek plane and a fringe shadow
    cel.fill(face, rgb(sk[1])); cel.fill(skull, rgb(sk[1]))
    cel.clip(face)
    cel.fill(H.P(np.array([(.10, .62), (.38, .58), (.60, .40), (.70, .12), (.66, -.18), (.54, -.44), (.36, -.60), (.26, -.54), (.36, -.28), (.20, -.06), (.12, .22)]), .004), rgb(sk[2]), .32)
    fsh = np.array([(-.76, .82), (-.58, .34), (-.44, .42), (-.28, .28), (-.12, .38), (.04, .26), (.20, .38), (.34, .26), (.48, .36), (.66, .28), (.78, .82)])
    cel.fill(H.P(fsh, .006), rgb(sk[2]), .40)
    # jaw and chin
    cel.fill(H.P(np.array([(-.30, -.68), (0, -.74), (.30, -.68), (.24, -.86), (0, -.90), (-.24, -.86)]), .004), rgb(sk[2]), .22)
    aa = np.linspace(0, 2 * PI, 22)[:-1]
    for sg in (-1, 1):
        for k, sc in enumerate((1.0, .82, .64, .46)):
            cel.fill(H.P(np.c_[sg * .46 + sc * .15 * np.cos(aa), -.34 + sc * .13 * np.sin(aa)], .004), rgb('#e0867a'), .10)
    cel.unclip()
    D.hair(False, X)
    D.scar(X)
    for q in (-1, 1):
        E = H.ear(q)
        if E['vis'] > .02:
            cel.fill(E['outer'], rgb(sk[1]))
            D.line(E['outer'], D.lw * .65, _mixc(C['line'], sk[2], .35), closed=True, seed=7 + q, taper=(.15, .15))
    if abs(hi['yaw']) < 1.55:
        D.brow(-1, X); D.brow(1, X)
        for q in (-1, 1):
            if abs(hi['yaw']) < 1.15 or q * hi['yaw'] < 0: D.eye(q, X, X.get('mouth', DEF_EXPR[ch]))
        D.nose(X); D.mouth(X, X.get('mouth', DEF_EXPR[ch]))
    D.earrings(s.fx.get('f', 0))
    D.muzzle(X)
    D.ribbons(s.fx.get('f', 0))
    return None, cel.rgba()
