"""d2: the Colossal Titan.  A wide shot: the 60-metre giant walks — heavy steps,
the ground bobbing, steam rolling off the hide."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.fig import Fig
from aot.cam import Camera3D
from aot.pose import seq, track, idle
from aot.paint import rgb, f32, smooth


class Shot:
    id = 'd2'; n = 72
    finish = dict(bloom=.30, soft=.18, vig=.22, ca=.6)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 72.
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .48, 1.0 + .06 * u, 0, W, H)
        img = fx.mist(img, f, amt=.09, col='#c8b8a8')
        # the Colossal Titan: a huge figure behind the wall, taking slow steps
        cam = Camera3D((0, -16.0, 4.0), (0, 0, 4.5), 1200.)
        T = Fig('colossal', scale=2.0)
        bob = [(0, 0.), (10, .16), (17, -.06), (24, .14), (31, -.04), (38, .16), (45, -.04),
               (52, .14), (59, -.04), (66, .10), (72, 0.)]
        T.anim(lambda f: dict(
            pose=seq(f, [(0, 'stand'), (10, 'walk_contact', 'io'), (24, 'walk_pass', 'io'),
                         (38, 'walk_contact', 'io'), (52, 'walk_pass', 'io'), (66, 'stand')]),
            z=track(f, bob),
            heading=math.pi + .04 * math.sin(f * .1),
            look=(0, 0, 5.0), lookw=.6, x=0., y=2.0))
        T.at(f)
        L = T.draw(cam, f, light=(-.5, .75, .4), pal='day', rim=dict(dir=(.85, .2, -.4), col='#e0a080', thr=.44, amt=.5))
        # steam and smoke behind the Colossal Titan
        img = fx.smoke(img, f, n=10, box=(W * .35, W * .65, H * .25, H * .55), col='#6a5a52', seed=11, life=50)
        img = fx.steam(img, f, n=16, box=(W * .3, W * .7, H * .18, H * .55), col='#e8e6e0', seed=7, rise=1.2, life=50)
        # steam pulses at the footfalls
        for t0 in (8, 40):
            g = f - t0
            if 0 <= g < 24:
                img = fx.steam(img, g, n=10, box=(W * .3, W * .7, H * .55, H * .8), col='#e8e6e0', seed=t0, rise=1.0, life=24)
                img = fx.debris(img, g, n=10, box=(W * .35, W * .65, H * .6, H * .75), col='#8a7a62', seed=t0 + 3, spread=90, life=24)
        img = comp.over(img, L)
        # a thin veil of steam in front
        img = fx.steam(img, f, n=6, box=(W * .35, W * .65, H * .3, H * .7), col='#e8e6e0', seed=8, rise=1.0, life=50)
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
