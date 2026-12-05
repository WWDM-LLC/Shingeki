"""b1: Eren's rage.  Eren watches the breach; the memory of his mother; his scream."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.fig import Fig
from aot.cam import Camera3D
from aot.pose import seq, track, idle
from aot.paint import rgb, f32, smooth


class Shot:
    id = 'b1'; n = 96
    finish = dict(bloom=.26, soft=.16, vig=.20, ca=.5)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 96.
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .55, 1.06, 0, W, H)
        img = fx.mist(img, f, amt=.08, col='#c8b8a8')
        # Eren in the foreground: breathing, the head rising to the sky, then the tremor of the scream
        cam = Camera3D((0, -3.2, 1.35), (0, 0, 1.10), 1450.)
        F = Fig('eren')
        trem = smooth(60, 70, f)
        F.anim(lambda f: dict(
            pose=idle(seq(f, [(0, 'stand'), (28, 'lookup', 'io'), (56, 'stand', 'io')]),
                      f, amt=1.0 + 1.4 * trem),
            look=(0, 6, 2.2) if f > 20 else None, lookw=smooth(20, 34, f),
            hand=dict(L=.3 + .9 * trem, R=.3 + .9 * trem),
            x=.006 * math.sin(f * .9) * trem, roll=.012 * math.sin(f * 1.31) * trem,
            heading=math.pi))
        F.at(f)
        L = F.draw(cam, f, light=(-.5, .75, .4), pal='day', rim=dict(dir=(.85, .2, -.4), col='#c8d8e8', thr=.44, amt=.5), expr=dict(expr='rage' if f > 60 else 'calm'))
        img = comp.over(img, L)
        # the memory: a flicker of the wall and the sun, on the beat
        if 40 <= f < 52:
            g = (f - 40) / 12.
            d = np.sqrt((np.linspace(0, 1, W)[None, :] - .5) ** 2 + (np.linspace(0, 1, H)[:, None] - .4) ** 2)
            glow = np.exp(-(d / .25) ** 2)
            img = img + (rgb('#ffd8a0') - img) * (glow * .25 * (1 - g))[..., None]
        # his scream: the camera pushes in, the light flares
        if f >= 60:
            g = smooth(60, 80, f)
            img = comp.cam2d(img, W * .5, H * .45, 1.0 + .08 * g, 0, W, H)
            img = comp.screen(img, rgb('#ffe0b0') * (g * .18))
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
