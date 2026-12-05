"""g1: end card.  進撃 / charge / the Wings of Freedom / see you."""
import numpy as np, math
from aot import W, H, comp, fx, kit
from aot import letters as LT
from aot.ink import Cel, spl
from aot.paint import rgb, f32, smooth


def _wing(cel, cx, cy, s, col, dirn, seed=0):
    r = np.random.default_rng(seed)
    base = np.array([cx, cy])
    n = 16
    outer = []
    for i in range(n):
        t = i / (n - 1.)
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
    for i in range(6):
        t = i / 5.
        ang = .12 + .62 * t
        L = s * (1.0 - .08 * t)
        p0 = base + np.array([dirn * s * .03, -s * .02])
        p1 = p0 + np.array([dirn * math.cos(ang) * L, -math.sin(ang) * L * .90])
        cel.line(np.array([p0, (p0 + p1) / 2 + [0, -s * .02], p1]), s * .042, col, taper=(.15, .5), press=.4, seed=seed + i, tremor=.5)
    return cel


class Shot:
    id = 'g1'; n = 96
    finish = dict(bloom=.30, soft=.18, vig=.22, ca=.5)

    def setup(self):
        pass

    def frame(self, f):
        u = f / 96.
        img = np.zeros((H, W, 3), f32) + rgb('#0a0810')
        x, y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
        d = np.sqrt((x - .5) ** 2 + (y - .45) ** 2)
        glow = np.exp(-(d / .32) ** 2)
        img = img + (rgb('#2a1c14') - img) * (glow * .30)[..., None]
        cel = Cel(W, H, 0, 0, ss=2)
        cx, cy, s = W * .5, H * .38, H * .26
        _wing(cel, cx - s * .05, cy, s, '#3e6a96', -1, seed=3)
        _wing(cel, cx + s * .05, cy, s, '#e8e8e4', 1, seed=7)
        LT.draw_kanji(cel, '進', W * .5 - 150, 640, 140, '#f8f0e0', seed=17, lw=1.2)
        LT.draw_kanji(cel, '撃', W * .5 + 40, 640, 140, '#f8f0e0', seed=19, lw=1.2)
        LT.draw_text(cel, 'SHINGEKI', W * .5 - 260, 820, 64, '#e8dcc8', seed=11, weight=1.0)
        img = comp.over(img, cel.rgba())
        img = fx.embers(img, f, n=30, box=(200, 1700, 300, 900), seed=8)
        img = fx.ash(img, f, n=22, seed=4)
        img = img * (smooth(0, 8, f) * (1 - smooth(84, 96, f)))
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
