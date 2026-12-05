"""Shared shot helpers: palettes, figure kwargs, trails, impacts, shakes."""
import numpy as np, math
import chars
from aot import W, H, comp, fx, scene, kit
from aot.fig import Fig, compose, seq
from aot.paint import rgb, f32, smooth
from aot import letters as LT


EREN = dict(pal='day', light=(-.5, .75, .4), rim=dict(dir=(.85, .20, -.40), col='#c8d8e8', thr=.44, amt=.55))
MIKASA = dict(pal='day', light=(-.5, .75, .4), rim=dict(dir=(.85, .20, -.40), col='#e0c0c8', thr=.44, amt=.5))
LEVI = dict(pal='day', light=(-.5, .75, .4), rim=dict(dir=(.85, .20, -.40), col='#c0d0e0', thr=.44, amt=.5))


def two(cam, f, A, B, ka=None, kb=None):
    return compose([(A, ka or dict(EREN)), (B, kb or dict(MIKASA))], cam, f)


def impact(img, f, t0, kind='white', dur=3):
    g = f - t0
    if g < 0 or g >= dur: return img
    if kind == 'white': return fx.flash(img, 1.0 if g == 0 else .55)
    return kit.impact(img, mode='inv' if g == 1 else 'bw', lo=.38, hi=.78)


def shake(img, f, t0, amp=3.0, decay=4.):
    if t0 <= f < t0 + 12:
        dx, dy = kit.shake(f, amp, 7, decay=decay, t0=t0)
        return np.roll(img, (int(dy), int(dx)), axis=(0, 1))
    return img
