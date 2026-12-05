"""a3: the breach.  The Colossal Titan's foot comes through the gate: steam, debris, the wall cracks."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.ink import Cel
from aot.paint import rgb, f32, smooth


class Shot:
    id = 'a3'; n = 72
    finish = dict(bloom=.30, soft=.18, vig=.20, ca=.6)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 72.
        # the foot comes down: the camera shakes, the gate explodes
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .55, 1.05 + .05 * u, 0, W, H)
        # the Colossal Titan's foot: a huge silhouette crashing through the gate
        cel = Cel(W, H, 0, 0, ss=2)
        # the foot descends from the top
        fy = -H * .3 + H * 1.1 * smooth(0, .55, u)
        fx_ = W * .5 + 30 * math.sin(u * 4)
        LEG, FOOT, DARK = rgb('#4a1c14'), rgb('#5c2418'), rgb('#30100a')
        # the leg: a tapering column out of the sky
        cel.fill(np.array([(fx_ - W * .085, -H * .2), (fx_ + W * .085, -H * .2), (fx_ + W * .115, fy), (fx_ - W * .115, fy)]), LEG, .96)
        # the ankle, then the foot with four toes
        cel.fill(np.array([(fx_ - W * .115, fy - H * .02), (fx_ + W * .115, fy - H * .02), (fx_ + W * .15, fy + H * .06), (fx_ - W * .15, fy + H * .06)]), FOOT, .96)
        for k in range(4):
            tx = fx_ - W * .115 + k * W * .077
            cel.fill(np.array([(tx - W * .036, fy + H * .03), (tx + W * .036, fy + H * .03), (tx + W * .040, fy + H * .115), (tx - W * .040, fy + H * .115)]), FOOT, .96)
            cel.fill(np.array([(tx - W * .030, fy + H * .09), (tx + W * .030, fy + H * .09), (tx, fy + H * .145)]), FOOT, .96)
        # muscle striations down the leg, dark, sparse
        for k in range(5):
            xx = fx_ - W * .07 + k * W * .035
            cel.line(np.array([(xx, -H * .15), (xx + W * .012, fy - H * .04)]), W * .010, DARK, taper=(.1, .8), alpha=.55, seed=k)
        # a rim of light on the left edge, so the silhouette reads as mass, not paste
        cel.line(np.array([(fx_ - W * .085, -H * .2), (fx_ - W * .115, fy), (fx_ - W * .15, fy + H * .06)]), W * .008, rgb('#c88868'), taper=(.2, .8), alpha=.5, seed=9)
        img = comp.over(img, cel.rgba())
        # the impact: steam and debris at the moment of contact
        if f >= 38:
            g = f - 38
            img = fx.steam(img, g, n=30, box=(W * .2, W * .8, H * .5, H * .95), col='#e8e6e0', seed=3, rise=1.6, life=40)
            img = fx.debris(img, g, n=50, box=(W * .25, W * .75, H * .55, H * .85), col='#8a7a62', seed=7, spread=180, life=40)
            img = fx.smoke(img, g, n=14, box=(W * .3, W * .7, H * .5, H * .8), col='#5a544c', seed=11, life=40)
            if g < 3:
                img = kit.impact(img, mode='inv' if g == 1 else 'bw', lo=.35, hi=.75)
        # shake
        if 38 <= f < 56:
            dx, dy = kit.shake(f, 5.0, 7, decay=3., t0=38)
            img = np.roll(img, (int(dy), int(dx)), axis=(0, 1))
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
