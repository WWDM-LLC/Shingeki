"""a1: title.  The Wings of Freedom, brush letters, embers, one slash."""
import numpy as np, math
from aot import W, H, comp, fx, kit
from aot import letters as LT
from aot.ink import Cel, spl
from aot.paint import rgb, f32, smooth


def _wing(cel, cx, cy, s, col, dirn, seed=0):
    """one wing of the Wings of Freedom: a filled fan of feather blades sweeping up and out"""
    r = np.random.default_rng(seed)
    # the wing's silhouette: a curved fan from the base out to the tip
    base = np.array([cx, cy])
    tip = base + np.array([dirn * s * .92, -s * .78])
    # outer edge: curves up from base to tip; inner edge: curves back down
    n = 16
    outer = []
    for i in range(n):
        t = i / (n - 1.)
        # a quadratic-ish curve from base to tip, bowing outward
        x = cx + dirn * s * (.92 * t + .10 * math.sin(t * math.pi))
        y = cy - s * (.78 * t + .16 * math.sin(t * math.pi) * (1 - t))
        outer.append([x, y])
    outer = np.array(outer)
    inner = []
    for i in range(n):
        t = i / (n - 1.)
        x = cx + dirn * s * (.30 * t + .04 * math.sin(t * math.pi))
        y = cy - s * (.30 * t + .10 * math.sin(t * math.pi) * (1 - t))
        inner.append([x, y])
    inner = np.array(inner)
    poly = np.vstack([outer, inner[::-1]])
    cel.fill(spl(poly, closed=True, n=6), col, .96)
    # feather blades: tapered lines fanning from the base, sweeping up and out
    for i in range(6):
        t = i / 5.
        ang = .12 + .62 * t
        L = s * (1.0 - .08 * t)
        p0 = base + np.array([dirn * s * .03, -s * .02])
        p1 = p0 + np.array([dirn * math.cos(ang) * L, -math.sin(ang) * L * .90])
        cel.line(np.array([p0, (p0 + p1) / 2 + [0, -s * .02], p1]), s * .042, col, taper=(.15, .5), press=.4, seed=seed + i, tremor=.5)
    return cel


class Shot:
    id = 'a1'; n = 96
    finish = dict(bloom=.34, soft=.20, vig=.22, ca=.4)

    def setup(self):
        pass

    def frame(self, f):
        u = f / 96.
        img = np.zeros((H, W, 3), f32) + rgb('#07060a')
        x, y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
        d = np.sqrt((x - .5) ** 2 + (y - .42) ** 2)
        glow = np.exp(-(d / .30) ** 2)
        img = img + (rgb('#3a2418') - img) * (glow * .30)[..., None]
        cel = Cel(W, H, 0, 0, ss=2)
        cx, cy, s = W * .5, H * .42, H * .30
        _wing(cel, cx - s * .05, cy, s, '#3e6a96', -1, seed=3)
        _wing(cel, cx + s * .05, cy, s, '#e8e8e4', 1, seed=7)
        LT.draw_text(cel, 'SHINGEKI', W * .5 - 300, 660, 84, '#f6efe2', seed=11, weight=1.1)
        LT.draw_kanji(cel, '進', W * .5 - 160, 780, 150, '#f8f0e0', seed=17, lw=1.2)
        LT.draw_kanji(cel, '撃', W * .5 + 40, 780, 150, '#f8f0e0', seed=19, lw=1.2)
        if f >= 16:
            g = min(1., (f - 16) / 6.); a = 1 - max(0, f - 44) / 44.
            if a > 0:
                Q = np.array([(W * .10, H * .84), (W * .36, H * .70), (W * .60, H * .58), (W * .90, H * .26)])
                cel.line(Q, 9. * g, '#ffffff', taper=(.1, .7), alpha=a * .9, seed=5)
                cel.line(Q + np.array([0, 7]), 3.5 * g, '#9fd8ff', taper=(.1, .7), alpha=a * .7, seed=6)
        img = comp.over(img, cel.rgba())
        img = fx.embers(img, f, n=34, box=(200, 1700, 300, 900), seed=8)
        img = fx.ash(img, f, n=24, seed=4)
        img = img * (smooth(0, 8, f) * (1 - smooth(84, 96, f)))
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
