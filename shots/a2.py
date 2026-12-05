"""a2: the Wall.  Shiganshina at dawn: the towering stone face, the town at its foot, mist and light."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.paint import rgb, f32, smooth
from aot.cam import Camera3D


class Shot:
    id = 'a2'; n = 96
    finish = dict(bloom=.22, soft=.16, vig=.18, ca=.5)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn', wall_intact=True)

    def frame(self, f):
        u = f / 96.
        # a slow push-in over the wall and the town
        zoom = 1.0 + .16 * smooth(0, 1, u)
        cx = world.PW * .5 + 40 * math.sin(u * math.pi)
        cy = world.PH * .52 - 30 * smooth(0, 1, u)
        img = comp.cam2d(self.plate, cx, cy, zoom, 0, W, H)
        img = fx.mist(img, f, amt=.10, col='#c8b8a8')
        img = fx.dust(img, f, amt=.10, col='#c8b090', seed=5)
        # a shaft of dawn light from the left
        shaft = comp.shaft(H, W, [(0, H * .1), (W * .5, H * .30), (W * .42, H * .95), (0, H * .7)], soft_px=40, seed=3, streak=.3)
        img = comp.screen(img, shaft[..., None] * rgb('#ffd8a0') * .16)
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
