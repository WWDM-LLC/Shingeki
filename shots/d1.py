"""d1: the transformation.  Eren's body convulses, the flash, and the titan rises
out of the steam from a crouch to a standing roar."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.fig import Fig
from aot.cam import Camera3D
from aot.pose import seq, track, idle
from aot.ink import Cel
from aot.paint import rgb, f32, smooth


class Shot:
    id = 'd1'; n = 96
    finish = dict(bloom=.34, soft=.20, vig=.20, ca=.6)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 96.
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .52, 1.10, 0, W, H)
        img = fx.mist(img, f, amt=.08, col='#c8b8a8')
        # Eren, then the flash
        cam = Camera3D((0, -3.2, 1.35), (0, 0, 1.10), 1450.)
        if f < 44:
            F = Fig('eren')
            conv = smooth(24, 34, f)
            F.anim(lambda f: dict(
                pose=idle(seq(f, [(0, 'stand'), (26, 'hit_gut', 'io'), (32, 'hit_head', 'io'), (38, 'hit_up', 'snap')]), f, .8),
                roll=.06 * math.sin(f * .8) * conv, x=.005 * math.sin(f * 1.1) * conv,
                heading=math.pi))
            F.at(f)
            L = F.draw(cam, f, light=(-.5, .75, .4), pal='day', rim=dict(dir=(.85, .2, -.4), col='#c8d8e8', thr=.44, amt=.5))
            img = comp.over(img, L)
        # the flash: a blinding light, then the steam
        if 40 <= f < 56:
            g = smooth(40, 50, f)
            img = comp.screen(img, rgb('#ffffff') * (g * .9))
        if f >= 48:
            g = (f - 48) / 48.
            img = fx.steam(img, g, n=30, box=(W * .25, W * .75, H * .3, H * .9), col='#e8e6e0', seed=5, rise=1.6, life=46)
            # the titan rising out of the steam: crouch, heave up, stand, roar
            cam2 = Camera3D((0, -10.0, 3.4), (0, 0, 3.2), 1250.)
            T = Fig('titan', scale=1.8)
            T.anim(lambda f: dict(
                pose=seq(f, [(0, 'crouch'), (56, 'crouch'), (66, 'kneel_up', 'io'), (80, 'stand', 'io')]),
                z=track(f, [(48, -1.6), (80, 1.0)]),
                look=(0, 0, 5.0), lookw=smooth(78, 92, f),
                heading=math.pi, x=0., y=0.))
            T.at(f)
            L = T.draw(cam2, f, light=(-.5, .75, .4), pal='day', rim=dict(dir=(.85, .2, -.4), col='#e0a080', thr=.44, amt=.5))
            a = smooth(56, 76, f)
            if a > 0:
                img = comp.over(img, L * a)
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
