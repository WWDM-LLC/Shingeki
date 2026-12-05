"""Voices of the film: taiko, drums, strings, ostinato stabs, singing violin, lament cello,
horn, choir, bass, the titan's roar, and the clang of steel on titan hide."""
import numpy as np, math
from .dsp import SR, t, sine, saw, noise, adsr, exp_env, filt, formant


def midi_hz(m): return 440.0 * 2 ** ((m - 69) / 12.0)


def strings(m, dur, vel=1.0, seed=0):
    """sustained pad: three detuned saws, soft bow, low-passed"""
    f = midi_hz(m); n = int((dur + .5) * SR); tt = t(n)
    x = np.zeros(n, np.float32)
    for d in (-.003, 0., .003):
        x += saw(f * (1 + d), n) * .3
    x = filt(x, 2200, 'lp')
    x *= adsr(n, .25, .35, .9, .35, 1.4)
    return (x * vel * .18).astype(np.float32)


def stabs(m, dur, vel=1.0, seed=0):
    """8th-note ostinato: fast attack, quick body, driving repeat"""
    f = midi_hz(m); n = int((dur + .18) * SR); tt = t(n)
    x = np.zeros(n, np.float32)
    for d in (-.004, 0., .004):
        x += saw(f * (1 + d), n) * .32
    x += saw(f * 2.001, n) * .10
    x = filt(x, 2600, 'lp')
    x *= np.clip(tt / .012, 0, 1) * np.exp(-tt * (2.2 / max(dur, .1)))
    return (x * vel * .16).astype(np.float32)


def viol(m, dur, vel=1.0, seed=0):
    """singing melody line: vibrato, formant body, medium attack"""
    f = midi_hz(m); n = int((dur + .4) * SR); tt = t(n)
    vib = 1 + .010 * np.sin(2 * np.pi * 5.2 * tt + seed)
    x = saw(f * vib, n) * .5 + saw(f * 1.004, n) * .25 + sine(f * 2, n) * .10
    x = formant(x, [300, 900, 2400, 3200], [1., .5, .25, .1], bw=(60, 90, 140, 190))
    x *= adsr(n, .09, .22, .88, .28, 1.3)
    x = filt(x, 4000, 'lp')
    return (x * vel * .17).astype(np.float32)


def cello(m, dur, vel=1.0, seed=0):
    """the lament: dark, slow, wide vibrato, an octave of weight below"""
    f = midi_hz(m); n = int((dur + .6) * SR); tt = t(n)
    vib = 1 + .014 * np.sin(2 * np.pi * 4.6 * tt + seed)
    x = saw(f * vib, n) * .55 + saw(f * .997, n) * .3 + sine(f * .5, n) * .18
    x = formant(x, [180, 520, 1400, 2400], [1., .6, .28, .10], bw=(40, 70, 120, 170))
    x *= adsr(n, .16, .30, .86, .40, 1.5)
    x = filt(x, 2600, 'lp')
    return (x * vel * .22).astype(np.float32)


def horn(m, dur, vel=1.0, seed=0):
    f = midi_hz(m); n = int((dur + .4) * SR); tt = t(n)
    x = saw(f, n) * .7 + sine(f * 2, n) * .2
    x = filt(x, 1400, 'lp')
    x *= adsr(n, .10, .20, .8, .3, 1.2)
    return (x * vel * .20).astype(np.float32)


def bass(m, dur, vel=1.0, seed=0):
    f = midi_hz(m); n = int((dur + .4) * SR); tt = t(n)
    x = saw(f, n) * .55 + sine(f, n) * .6
    x = filt(x, 700, 'lp') * adsr(n, .03, .30, .8, .35, 1.5)
    return (x * vel * .32).astype(np.float32)


def choir(m, dur, vel=1.0, vowel='a', seed=0, voices=4):
    """a small mixed choir: detuned formant voices, wide and soft"""
    f = midi_hz(m); n = int((dur + .8) * SR); tt = t(n)
    F = {'a': ([800, 1150, 2900, 3900], [1., .55, .25, .1]),
         'o': ([450, 800, 2830, 3800], [1., .5, .2, .08]),
         'e': ([400, 1600, 2700, 3800], [1., .55, .25, .1]),
         'u': ([350, 600, 2400, 3400], [1., .4, .15, .06]),
         'm': ([250, 1100, 2400, 3300], [1., .35, .1, .04])}[vowel]
    x = np.zeros(n, np.float32)
    for k in range(voices):
        d = (k - (voices - 1) / 2) * .0045
        vib = 1 + .015 * np.sin(2 * np.pi * (4.8 + k * .2) * tt + seed + k)
        src = saw(f * (1 + d) * vib, n)
        x += formant(src, F[0], F[1], bw=(80, 100, 140, 180)) * (1 - .1 * k)
    x /= voices
    x *= adsr(n, .35, .30, .85, .45, 1.5)
    x = filt(x, 4200, 'lp')
    return (x * vel * .30).astype(np.float32)


def taiko(m=1.0, dur=1.0, vel=1.0, seed=0, pitch=1.0, big=False):
    """skin drum: a pitched thump, a slap, and a long roomy tail"""
    n = int((.9 if big else .5) * SR); tt = t(n)
    f = (95 if big else 150) * pitch * np.exp(-tt * 8) + 48
    x = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 5.5)
    x += noise(n, seed) * .35 * exp_env(n, .04, .002)
    x += np.sin(2 * np.pi * f * .5 * tt) * np.exp(-tt * 2.4) * .4
    return (x * vel * .85).astype(np.float32)


def kick(vel=1.0, seed=0):
    n = int(.35 * SR); tt = t(n)
    f = 140 * np.exp(-tt * 14) + 50
    x = np.sin(2 * np.pi * f * tt).astype(np.float32) * np.exp(-tt * 6)
    x += noise(n, seed) * .12 * exp_env(n, .02, .001)
    return (x * vel * .8).astype(np.float32)


def snare(vel=1.0, seed=0, brush=False):
    n = int(.28 * SR); tt = t(n)
    x = noise(n, seed) * .5 * exp_env(n, .10 if brush else .05, .001)
    x += np.sin(2 * np.pi * 180 * tt) * .18 * exp_env(n, .04, .001)
    return (x * vel * .35).astype(np.float32)


def ride(vel=1.0, seed=0):
    n = int(.6 * SR); tt = t(n)
    x = noise(n, seed) * exp_env(n, .25, .002) * .25
    x = filt(x, 6000, 'hp')
    return (x * vel * .18).astype(np.float32)


def roar(dur=1.6, vel=1.0, seed=0):
    """the titan: a gliding formant growl over a sub, with a noisy throat"""
    n = int(dur * SR); tt = t(n)
    f = 110 * np.exp(-tt * 1.1) + 42
    ph = 2 * np.pi * np.cumsum(f) / SR
    src = (2 * ((ph / (2 * np.pi)) % 1) - 1).astype(np.float32) * .6 + noise(n, seed) * .35
    x = formant(src, [300, 700, 1300, 2200], [1., .7, .4, .15], bw=(60, 90, 140, 200))
    x += np.sin(ph * .5) * .5 * np.exp(-tt * 1.4)
    x *= adsr(n, .06, .5, .8, .5, 1.4)
    x = filt(x, 3000, 'lp')
    return (x * vel * .5).astype(np.float32)


def metal(dur=.5, vel=1.0, seed=0):
    """blades on titan hide: inharmonic partials and a noise snap"""
    n = int(dur * SR); tt = t(n)
    x = np.zeros(n, np.float32)
    for mul, g, dec in ((1., 1., 9.), (1.53, .6, 12.), (2.21, .4, 15.), (3.4, .25, 18.)):
        f = 1650 * mul
        x += (np.sin(2 * np.pi * f * tt + seed) * g * np.exp(-tt * dec)).astype(np.float32)
    x += noise(n, seed) * .5 * exp_env(n, .012, .001)
    x = filt(x, 7000, 'hp')
    return (x * vel * .30).astype(np.float32)
