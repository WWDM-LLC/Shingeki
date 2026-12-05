"""Sound effects of the film: wind, steam, ODM gas, rubble, blades, roars, heartbeats, steps."""
import numpy as np, math
from .dsp import SR, t, noise, exp_env, adsr, filt, sine, Bus

SPF = SR // 24
N = 1056 * SPF


def wind(n, seed=0, fc=400, amt=.04):
    x = noise(n, seed, 'pink'); x = filt(x, fc, 'lp'); return x * amt


def gas(seed=0, dur=.5):
    """ODM gas / steam burst: a short high hiss with a soft shoulder"""
    n = int(dur * SR); tt = t(n)
    x = noise(n, seed) * adsr(n, .02, .12, .45, .3) * .3
    return filt(x, 3800, 'hp')


def steam_bed(n, seed=0, amt=.09):
    """titan vapour: pink noise breathing in a wide band"""
    x = filt(noise(n, seed, 'pink'), 2600, 'lp') * (.5 + .5 * np.abs(np.sin(np.linspace(0, 12, n))))
    return x * amt


def rumble(n, seed=0, amt=.5):
    """a wall giving way: subsonic wash and a low boom"""
    x = filt(noise(n, seed, 'pink'), 150, 'lp') * .8
    x += np.sin(2 * np.pi * 38 * t(n)) * .25 * np.exp(-t(n) * 1.3)
    return x * amt


def impact(seed=0, big=False):
    n = int((.8 if big else .45) * SR); tt = t(n)
    x = np.sin(2 * np.pi * (60 * np.exp(-tt * 5) + 30) * tt) * np.exp(-tt * 4) * .8
    x += noise(n, seed) * .5 * exp_env(n, .03, .001)
    return filt(x, 900, 'lp') * (.95 if big else .7)


def step(seed=0):
    n = int(.22 * SR); tt = t(n)
    x = noise(n, seed) * .3 * exp_env(n, .05, .001) + np.sin(2 * np.pi * 90 * tt) * .2 * exp_env(n, .08, .001)
    return filt(x, 1200, 'lp') * .5


def sword(seed=0, dur=.34, pitch=1.0):
    """a swung blade: a thin band of noise sweeping down"""
    n = int(dur * SR); tt = t(n)
    x = noise(n, seed) * np.linspace(.1, 1., n) * np.exp(-tt * 5)
    x = filt(x, 3200 * pitch, 'bp', order=2)
    return x * .7


def heartbeat(seed=0):
    n = int(.5 * SR); tt = t(n)
    a = np.sin(2 * np.pi * 55 * tt) * np.exp(-tt * 9)
    b = np.sin(2 * np.pi * 48 * tt) * np.exp(-np.maximum(tt - .18, 0) * 10) * (tt > .18)
    return filt(a + b, 300, 'lp') * .8


def foot_run(seed=0):
    """a boot strike on stone, the charge"""
    n = int(.16 * SR); tt = t(n)
    x = noise(n, seed) * .35 * exp_env(n, .03, .001) + np.sin(2 * np.pi * 110 * tt) * .25 * exp_env(n, .05, .001)
    return filt(x, 1600, 'lp') * .45


def ash(n, seed=0):
    return filt(noise(n, seed, 'pink'), 5000, 'lp') * .02


def render():
    S = Bus(N)
    # wind bed across the whole film, rising into the charge
    w = wind(N, 4, 300, .07); S.add_st(np.stack([w, w], -1), 0)
    w2 = wind(96 * SPF, 5, 500, .06); S.add_st(np.stack([w2, w2], -1), 864 * SPF, gain=1.0)
    # a3: the breach — boom, rubble wash, steam
    S.add(impact(1, big=True), 192 * SPF, .95)
    r = rumble(96 * SPF, 2, .55); S.add_st(np.stack([r, r], -1), 192 * SPF)
    s = steam_bed(72 * SPF, 3, .10); S.add_st(np.stack([s, s], -1), 196 * SPF)
    # b1: the rage — heartbeat
    for k in range(5):
        S.add(heartbeat(10 + k), (270 + k * 22) * SPF, .85)
    # b2/b3: the gear and the swing — gas bursts, blade whooshes
    for f in (372, 396, 420):
        S.add(gas(f, .55), f * SPF, .8, pan=.25)
    for f in (440, 470, 500):
        S.add(gas(f + 1, .45), f * SPF, .7, pan=-.25)
    for f in (452, 486):
        S.add(sword(f, .36, 1.0), f * SPF, .85, pan=-.2)
    # c1/c2: the fight and the kill — steel on hide, impacts
    for f in (546, 578, 610):
        S.add(sword(f, .34, 1.0 + .1 * (f % 3)), f * SPF, .85, pan=.2)
    for f in (568, 604):
        S.add(impact(f, big=True), f * SPF, .95)
    S.add(impact(652, big=True), 652 * SPF, 1.0)
    s = steam_bed(72 * SPF, 6, .09); S.add_st(np.stack([s, s], -1), 628 * SPF)
    # d1/d2: the transformation and the Colossal — gas, roar, titanic steps
    S.add(gas(736, .8), 736 * SPF, .9, pan=0.)
    from . import instruments as I
    S.add(I.roar(1.8, .9, seed=7), 742 * SPF, .9)
    s = steam_bed(96 * SPF, 8, .11); S.add_st(np.stack([s, s], -1), 740 * SPF)
    S.add(impact(800, big=True), 800 * SPF, 1.0)
    S.add(impact(832, big=True), 832 * SPF, 1.0)
    S.add(I.roar(1.6, .8, seed=9), 810 * SPF, .8)
    # e1: the charge — running steps, alternating pan
    for k in range(13):
        S.add(foot_run(20 + k), (866 + k * 7) * SPF, .6, pan=.3 if k % 2 else -.3)
    # g1: ash and the fade
    a_ = ash(96 * SPF, 3); S.add_st(np.stack([a_, a_], -1), 960 * SPF)
    return S
