"""e1: the charge.  The Survey Corps charge into battle: three full sprint cycles,
cloaks streaming, boots kicking up the dust."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.fig import Fig, compose
from aot.cam import Camera3D
from aot.pose import sprint, track
from aot.ink import Cel
from aot.paint import rgb, f32, smooth


class Shot:
    id = 'e1'; n = 96
    finish = dict(bloom=.30, soft=.18, vig=.20, ca=.6)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 96.
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .55, 1.08 + .05 * u, 0, W, H)
        img = fx.mist(img, f, amt=.08, col='#c8b8a8')
        img = fx.dust(img, f, amt=.14, col='#b8a888', seed=7)
        # three soldiers charging, on the sprint cycle, out of phase
        cam = Camera3D((0, -6.0, 1.8), (0, .5, 1.4), 1350.)
        A = Fig('eren'); A.anim(lambda f: dict(pose=sprint(f * .085), x=track(f, [(0, -1.6), (96, -.6)]), y=0., z=0., heading=math.pi, look=(0, 0, 1.6), lookw=.4))
        B = Fig('mikasa'); B.anim(lambda f: dict(pose=sprint(f * .085 + .33), x=0., y=.3, z=0., heading=math.pi, look=(0, 0, 1.6), lookw=.4))
        C = Fig('levi'); C.anim(lambda f: dict(pose=sprint(f * .085 + .66), x=track(f, [(0, 1.6), (96, .6)]), y=0., z=0., heading=math.pi, look=(0, 0, 1.6), lookw=.4))
        A.at(f); B.at(f); C.at(f)
        L = compose([(A, dict(pal='day', light=(-.5, .75, .4), rim=dict(dir=(.85, .2, -.4), col='#c8d8e8', thr=.44, amt=.55))),
                     (B, dict(pal='day', light=(-.5, .75, .4), rim=dict(dir=(.85, .2, -.4), col='#e0c0c8', thr=.44, amt=.5))),
                     (C, dict(pal='day', light=(-.5, .75, .4), rim=dict(dir=(.85, .2, -.4), col='#c0d0e0', thr=.44, amt=.5)))], cam, f)
        img = comp.over(img, L)
        # kicked-up dust at the runners' feet
        img = fx.steam(img, f, n=12, box=(W * .25, W * .75, H * .78, H * .95), col='#c8b898', seed=9, rise=.7, life=34)
        # speed lines
        cel = Cel(W, H, 0, 0, ss=1)
        r = np.random.default_rng(5)
        for k in range(24):
            y = r.uniform(0, H); L_ = r.uniform(80, 300)
            cel.line(np.array([(W * .1, y), (W * .1 + L_, y)]), r.uniform(1, 3), '#e8e0d0', taper=(.05, .9), alpha=.25, seed=k)
        img = comp.over(img, cel.rgba())
        img = fx.steam(img, f, n=14, box=(W * .2, W * .8, H * .5, H * .9), col='#e8e6e0', seed=9, rise=1.0, life=40)
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
