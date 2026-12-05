"""c2: the kill.  The titan falls: it tumbles, lands, steaming; Eren lands, kneels,
breathing, and watches it go."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.fig import Fig
from aot.cam import Camera3D
from aot.pose import seq, track, idle
from aot.paint import rgb, f32, smooth


class Shot:
    id = 'c2'; n = 72
    finish = dict(bloom=.30, soft=.18, vig=.22, ca=.6)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 72.
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .52, 1.12, 0, W, H)
        img = fx.mist(img, f, amt=.08, col='#c8b8a8')
        # the titan toppling: fall, swing over, tumble, land
        cam = Camera3D((0, -7.6, 2.4), (0, .5, 2.5), 1250.)
        T = Fig('titan', scale=1.5)
        T.anim(lambda f: dict(
            pose=seq(f, [(0, 'fall'), (18, 'swung', 'io'), (34, 'tumble', 'io'), (52, 'land', 'snap'), (72, 'land_settle')]),
            pitch=track(f, [(0, .3), (34, .8), (52, 1.3), (72, 1.45)]),
            z=track(f, [(0, 2.6), (52, .8), (72, .3)]),
            x=0., y=1.0, heading=math.pi))
        # Eren lands behind it, drops to one knee, breathes, watches
        E = Fig('eren')
        E.anim(lambda f: dict(
            pose=idle(seq(f, [(0, 'fly'), (10, 'land', 'snap'), (20, 'kneel', 'io'), (72, 'kneel')]), f, .9),
            x=track(f, [(0, 1.8), (10, 1.2), (72, 1.2)]),
            z=track(f, [(0, 1.6), (10, 0.)]),
            heading=math.pi, look=(0, 0, 2.0), lookw=smooth(26, 44, f)))
        T.at(f); E.at(f)
        L = T.draw(cam, f, light=(-.5, .75, .4), pal='day', rim=dict(dir=(.85, .2, -.4), col='#e0a080', thr=.44, amt=.5))
        img = comp.over(img, L)
        L2 = E.draw(cam, f, light=(-.5, .75, .4), pal='day', rim=dict(dir=(.85, .2, -.4), col='#c8d8e8', thr=.44, amt=.6))
        img = comp.over(img, L2)
        # the steam and blood as it falls
        img = fx.steam(img, f, n=26, box=(W * .3, W * .7, H * .35, H * .75), col='#e8e6e0', seed=5, rise=1.4, life=50)
        img = fx.smoke(img, f, n=12, box=(W * .35, W * .65, H * .4, H * .7), col='#6a5a52', seed=9, life=50)
        # blood spray, at the moment of the cut
        if f < 26:
            cel = kit.Cel(W, H, 0, 0, ss=1)
            r = np.random.default_rng(11)
            for k in range(30):
                x = W * .5 + r.normal(0, W * .12); y = H * .5 + r.normal(0, H * .1)
                s = 2 + r.random() * 6
                a = np.linspace(0, 2 * math.pi, 6)[:-1]
                cel.fill(np.c_[x + s * np.cos(a), y + s * np.sin(a)], '#a01818', .6 * (1 - f / 26.))
            img = comp.over(img, cel.rgba())
        if 52 <= f < 64:
            dx, dy = kit.shake(f, 3.5, 6, decay=4., t0=52)
            img = np.roll(img, (int(dy), int(dx)), axis=(0, 1))
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
