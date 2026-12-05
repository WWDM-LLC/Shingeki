"""b3: the swing.  Eren swings on his wires through the air — and the famous spin:
two bursts of rotation, blades out, the world turning behind him."""
import numpy as np, math
from aot import W, H, comp, fx, world, kit
from aot.fig import Fig, ghosts
from aot.cam import Camera3D
from aot.pose import seq, track
from aot.ink import Cel
from aot.paint import rgb, f32, smooth

RIM = dict(dir=(.85, .2, -.4), col='#c8d8e8', thr=.44, amt=.6)


def spin(f):
    """the spin attack: 1.5 turns, then 2 more, easing into and out"""
    return 2 * math.pi * (1.5 * smooth(16, 34, f) + 2.0 * smooth(44, 66, f))


class Shot:
    id = 'b3'; n = 96
    finish = dict(bloom=.30, soft=.18, vig=.20, ca=.6)

    def setup(self):
        self.plate = world.shiganshina(seed=3, kind='dawn')

    def frame(self, f):
        u = f / 96.
        # the camera tracks Eren as he swings and spins
        ang = -.4 + 1.2 * smooth(0, 1, u)
        R = 3.4 - .6 * math.sin(u * math.pi)
        ex = float(track(f, [(0, -1.2), (30, 0.), (66, .6), (96, 1.4)]))
        ez = float(track(f, [(0, .5), (20, 2.2), (50, 2.6), (96, 1.4)]))
        cam = Camera3D((math.sin(ang) * R, -math.cos(ang) * R, .6 + ez * .55),
                       (ex * .55, .2, .7 + ez * .8), 1400.)
        img = comp.cam2d(self.plate, world.PW * .5, world.PH * .5, 1.12, 0, W, H)
        img = fx.mist(img, f, amt=.07, col='#c8b8a8')
        # Eren: the swing arc, then the spin, blades out, spinning on his own axis
        F = Fig('eren')
        F.anim(lambda f: dict(
            pose=seq(f, [(0, 'fly'), (14, 'fly'), (20, 'fly_punch', 'snap'), (34, 'fly', 'io'),
                         (44, 'fly'), (50, 'fly_punch', 'snap'), (66, 'fly', 'io'), (80, 'fly_bank', 'io')]),
            heading=math.pi - .3 + .5 * math.sin(u * math.pi) + spin(f),
            pitch=track(f, [(0, -.35), (20, -.15), (66, -.20), (96, -.40)]),
            roll=.25 * math.sin(u * math.pi),
            z=track(f, [(0, .5), (20, 2.2), (50, 2.6), (96, 1.4)]),
            x=track(f, [(0, -1.2), (30, 0.), (66, .6), (96, 1.4)]),
            pivot='pelvis'))
        F.at(f)
        spinning = (16 <= f < 34) or (44 <= f < 66)
        if spinning:
            L = ghosts(F, cam, [f - 7, f - 4, f - 2, f], alphas=[.10, .16, .26, .9],
                       pal='day', light=(-.5, .75, .4), rim=RIM, tint='#bcd0e0')
        else:
            L = F.draw(cam, f, light=(-.5, .75, .4), pal='day', rim=RIM)
        img = comp.over(img, L)
        # the wires: two lines from Eren's wrists up to the anchor points
        cel = Cel(W, H, 0, 0, ss=2)
        sk = F.skel(f)
        for s in ('L', 'R'):
            wr = sk.wr[s]
            anchor = np.array([wr[0] * .3, wr[1] * .3 + 2.0, 4.5])
            p0, _ = cam.project(wr); p1, _ = cam.project(anchor)
            cel.line(np.array([p0, (p0 + p1) / 2 + [0, -8], p1]), 2.2, '#3a3a42', taper=(.05, .9), alpha=.8, seed=3)
        img = comp.over(img, cel.rgba())
        # speed lines and the steam trail
        img = fx.steam(img, f, n=12, box=(W * .3, W * .7, H * .4, H * .8), col='#e8e6e0', seed=7, rise=1.0, life=30)
        # the cut: a flash on the beat
        for t0 in (30, 66):
            g = f - t0
            if 0 <= g < 3:
                img = kit.impact(img, mode='inv' if g == 1 else 'bw', lo=.35, hi=.75)
        img = comp.finish(img, f, **self.finish)
        return img.astype(f32)
