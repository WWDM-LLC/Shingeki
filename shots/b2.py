"""b2: the gear.  The ODM gear: the canisters, the harness, the steam, the first swing."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.fig import Fig
from aot.cam import Camera3D
from aot.pose import seq, track, idle
from aot.ink import Cel
from aot.paint import rgb, f32, smooth


class Shot:
    id = 'b2'; n = 72
    finish = dict(bloom=.28, soft=.16, vig=.20, ca=.5)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 72.
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .5, 1.10, 0, W, H)
        img = fx.mist(img, f, amt=.08, col='#c8b8a8')
        # Eren, gear up: the crouch loading, then the launch into the air
        cam = Camera3D((0, -3.0, 1.30), (0, 0, 1.15), 1500.)
        F = Fig('eren')
        F.anim(lambda f: dict(
            pose=idle(seq(f, [(0, 'crouch'), (26, 'crouch'), (34, 'launch', 'out'), (46, 'fly', 'io')]), f, .8),
            z=track(f, [(0, 0.), (34, 0.), (42, .7), (72, 2.8)]),
            pitch=track(f, [(34, 0.), (46, -.45), (72, -.30)]),
            heading=math.pi, x=0., y=0.))
        F.at(f)
        L = F.draw(cam, f, light=(-.5, .75, .4), pal='day', rim=dict(dir=(.85, .2, -.4), col='#c8d8e8', thr=.44, amt=.55))
        img = comp.over(img, L)
        # the steam from the canisters, then the blast of the launch
        img = fx.steam(img, f, n=16, box=(W * .35, W * .65, H * .55, H * .85), col='#e8e6e0', seed=5, rise=1.2, life=40)
        if f >= 32:
            g = smooth(32, 60, f)
            img = comp.cam2d(img, W * .5, H * .5, 1.0 + .10 * g, 0, W, H)
            img = fx.steam(img, f - 32, n=22, box=(W * .3, W * .7, H * .5, H * .9), col='#e8e6e0', seed=9, rise=1.8, life=30)
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
