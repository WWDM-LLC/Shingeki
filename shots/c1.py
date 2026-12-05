"""c1: the titan fight.  Eren against a titan: blades, the swing, the nape.
The titan swings, is cut, staggers; Eren weaves and strikes on the beat."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.fig import Fig, compose
from aot.cam import Camera3D
from aot.pose import seq, track, idle
from aot.paint import rgb, f32, smooth


class Shot:
    id = 'c1'; n = 96
    finish = dict(bloom=.30, soft=.18, vig=.20, ca=.6)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 96.
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .5, 1.14, 0, W, H)
        img = fx.mist(img, f, amt=.07, col='#c8b8a8')
        img = fx.dust(img, f, amt=.12, col='#b8a888', seed=7)
        # the titan looms and swings; Eren weaves in and cuts
        cam = Camera3D((0, -6.8, 2.4), (0, .5, 2.8), 1250.)
        T = Fig('titan', scale=1.5)
        T.anim(lambda f: dict(
            pose=idle(seq(f, [(0, 'stand'), (8, 'punch_wind', 'io'), (16, 'punch_hit', 'snap'),
                              (28, 'stagger', 'io'), (40, 'stand', 'io'), (50, 'gut_punch', 'io'),
                              (58, 'hit_gut', 'snap'), (70, 'stagger', 'io'), (84, 'stand')]), f, .7),
            heading=math.pi, x=0., y=1.2, z=0., look=(0, 0, 2.4), lookw=.5))
        E = Fig('eren')
        E.anim(lambda f: dict(
            pose=seq(f, [(0, 'fly'), (6, 'lunge', 'io'), (14, 'punch_hit', 'snap'), (24, 'fly', 'io'),
                         (34, 'lunge', 'io'), (42, 'punch_hit', 'snap'), (52, 'fly', 'io'),
                         (62, 'lunge', 'io'), (70, 'punch_hit', 'snap'), (82, 'fly_bank', 'io')]),
            x=track(f, [(0, -2.4), (14, -1.0), (24, .4), (34, -1.2), (42, -.4), (52, -1.6),
                        (62, -.8), (70, -.2), (82, 1.2), (96, 1.8)]),
            y=-.4,
            z=track(f, [(0, 1.0), (14, 1.9), (24, 1.6), (42, 2.0), (70, 1.8), (96, 1.2)]),
            heading=math.pi + .3))
        T.at(f); E.at(f)
        # the swept blade under the strike
        if any(a <= f <= a + 5 for a in (14, 42, 70)):
            img = comp.over(img, E.smear(cam, f - 3, f, 'armR'))
        L = compose([(T, dict(pal='day', light=(-.5, .75, .4), rim=dict(dir=(.85, .2, -.4), col='#e0a080', thr=.44, amt=.5))),
                     (E, dict(pal='day', light=(-.5, .75, .4), rim=dict(dir=(.85, .2, -.4), col='#c8d8e8', thr=.44, amt=.6)))], cam, f)
        img = comp.over(img, L)
        # the blade arc, only while the blade is swinging
        for a in (14, 42, 70):
            g = f - a
            if 0 <= g < 8:
                sk = E.skel(f)
                tip = sk.spot('fistR')
                p, _ = cam.project(tip)
                cel = kit.Cel(W, H, 0, 0, ss=2)
                aa = np.linspace(0, math.pi, 12)
                arc = np.c_[p[0] + 150 * np.cos(aa), p[1] - 90 * np.sin(aa)]
                al = .6 * (1 - g / 8.)
                cel.line(arc, 10., '#cfe8ff', taper=(.1, .8), alpha=al, seed=3)
                cel.line(arc, 4., '#ffffff', taper=(.1, .8), alpha=al + .2, seed=4)
                img = comp.screen(img, cel.rgba()[..., :3] * cel.rgba()[..., 3:4])
        # the cut on the nape: impact + steam
        for t0 in (40, 76):
            g = f - t0
            if 0 <= g < 3:
                img = kit.impact(img, mode='inv' if g == 1 else 'bw', lo=.35, hi=.75)
            if 0 <= g < 30:
                img = fx.steam(img, g, n=14, box=(W * .4, W * .6, H * .3, H * .6), col='#e8e6e0', seed=t0, rise=1.2, life=30)
        if 40 <= f < 56:
            dx, dy = kit.shake(f, 3.0, 7, decay=4., t0=40)
            img = np.roll(img, (int(dy), int(dx)), axis=(0, 1))
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
