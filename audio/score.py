"""進撃: 29.3 bars at 160 BPM (9 frames a beat, 36 a bar), cut against the picture.
Title breath, the wall at dawn, the breach, a rage that will not cool, the gear, the swing,
the titan fight, the kill and its lament, the transformation, the Colossal, the charge,
and the wings over a dark field."""
import numpy as np, math
from .dsp import SR, Bus
from . import instruments as I

SPF = SR // 24
N = 1056 * SPF
BEAT = 9            # frames
BAR = 36            # frames
BT = 60.0 / 160.0   # seconds per beat


def _bus():
    return Bus(N)


def sched(b, inst, fr, dur_b, m, vel=1.0, pan=0.0, seed=0, **kw):
    b.add(inst(m, dur_b * BT, vel, seed=seed, **kw), int(fr * SPF), gain=1.0, pan=pan)


def sched_x(b, x, fr, pan=0.0, gain=1.0):
    b.add(x, int(fr * SPF), gain=gain, pan=pan)


# chords
Dm = [50, 53, 57, 62]
Bb = [46, 50, 53, 58]
Gm = [43, 46, 50, 55]
Am = [45, 48, 52, 57]


def eighths(base, vel, b, m_pattern, seed0):
    """an 8th-note ostinato bar: offsets in frames inside one 36-frame bar"""
    off = [0, 4, 9, 13, 18, 22, 27, 31]
    for k, o in enumerate(off):
        sched(b, I.stabs, base + o, .42, m_pattern[k % len(m_pattern)], vel[k] if isinstance(vel, (list, tuple)) else vel,
              pan=.15 - .3 * (k % 2), seed=seed0 + k)


DM8 = [50, 50, 53, 50, 57, 53, 50, 46]
BB8 = [46, 46, 50, 46, 53, 50, 46, 43]


def render():
    bass = _bus(); str_ = _bus(); stab = _bus(); viol = _bus()
    cello = _bus(); horn = _bus(); choir = _bus(); drum = _bus()

    # ---- 0-96: title.  a breath, a drum, a drone, one cello.
    sched(bass, I.bass, 0, 10., 38, .8)
    sched(choir, I.choir, 0, 10., 50, .5, vowel='o', seed=3)
    sched(str_, I.strings, 24, 8., 50, .4, pan=-.15, seed=4)
    sched(str_, I.strings, 24, 8., 57, .3, pan=.2, seed=5)
    sched_x(drum, I.taiko(1., 1., 1.1, seed=1, big=True), 0)
    sched_x(drum, I.taiko(1., 1., .8, seed=2), 54)
    sched(cello, I.cello, 18, 4., 50, .7, pan=.05, seed=6)
    sched(cello, I.cello, 48, 3., 46, .65, pan=-.05, seed=7)
    sched(cello, I.cello, 72, 3., 45, .6, pan=.05, seed=8)

    # ---- 96-192: the wall at dawn.  pads, a violin line over a low D.
    sched(str_, I.strings, 96, 8., 50, .45, pan=-.15, seed=10)
    sched(str_, I.strings, 96, 8., 57, .35, pan=.2, seed=11)
    sched(choir, I.choir, 96, 8., 45, .35, vowel='u', seed=12)
    sched(bass, I.bass, 96, 8., 38, .6)
    sched_x(drum, I.taiko(1., 1., .7, seed=13), 96)
    sched_x(drum, I.taiko(1., 1., .6, seed=14), 144)
    for k, (m, d) in enumerate(((62, 2.), (65, 2.), (64, 2.), (62, 4.), (57, 3.))):
        sched(viol, I.viol, 96 + [0, 12, 24, 36, 60][k], d, m, .7, pan=.1, seed=15 + k)

    # ---- 192-264: the breach.  a drum roll, horn calls, a cluster.
    for k in range(8):
        sched_x(drum, I.taiko(1., .8, .5 + .07 * k, seed=20 + k), 192 + k * 6)
    sched(horn, I.horn, 192, 2., 38, .9, pan=-.2, seed=30)
    sched(horn, I.horn, 216, 2., 46, .9, pan=.2, seed=31)
    sched(horn, I.horn, 240, 2., 38, 1.0, seed=32)
    sched(str_, I.strings, 192, 4., 46, .7, pan=-.2, seed=33)
    sched(str_, I.strings, 192, 4., 52, .6, pan=.2, seed=34)
    sched(str_, I.strings, 228, 4., 47, .6, pan=-.2, seed=35)
    sched(str_, I.strings, 228, 4., 53, .5, pan=.2, seed=36)
    sched(choir, I.choir, 192, 6., 50, .8, vowel='a', seed=37)
    sched(bass, I.bass, 192, 6., 38, .9)

    # ---- 264-360: the rage.  quarter-note pulse, heartbeat below (sfx).
    for k in range(10):
        sched(stab, I.stabs, 264 + k * 9, .42, 50, .5 + .03 * k, pan=.15, seed=41 + k)
    for k in range(10):
        sched_x(drum, I.taiko(1., .8, .8, seed=40 + k), 264 + k * 9)
    for k in range(10):
        sched_x(bass, I.bass(38, .5, .7, seed=42 + k), 264 + k * 9)
    sched(viol, I.viol, 300, 1., 69, .6, pan=.15, seed=50)
    sched(viol, I.viol, 312, 1., 70, .65, pan=-.15, seed=51)
    sched(viol, I.viol, 324, 3., 69, .7, pan=.1, seed=52)
    sched(choir, I.choir, 288, 8., 50, .5, vowel='e', seed=53)

    # ---- 360-432: the gear.  the pulse goes to 8ths, snare lifts it.
    eighths(360, .7, stab, DM8, 60)
    for k in range(8):
        sched_x(drum, I.taiko(1., .8, .9, seed=61 + k), 360 + k * 4.5 if k % 2 == 0 else 360 + k * 4)
    for k in range(4):
        sched_x(drum, I.snare(.5, seed=62 + k), 369 + k * 18)
        sched_x(drum, I.ride(.5, seed=63 + k), 360 + k * 18)
    for k in range(8):
        sched_x(bass, I.bass(38, .5, .75, seed=65 + k), 360 + k * 9)
    sched(horn, I.horn, 396, 1., 50, .7, pan=.2, seed=70)
    sched(choir, I.choir, 360, 6., 45, .55, vowel='a', seed=71)

    # ---- 432-528: the swing.  8th ostinato, violin climbing, horn answering.
    eighths(432, .8, stab, DM8, 80)
    eighths(468, .85, stab, BB8, 81)
    eighths(504, .9, stab, DM8, 82)
    for fr in (432, 468, 504):
        for k in range(4):
            sched_x(drum, I.taiko(1., .8, .9, seed=83 + fr + k), fr + k * 9)
            sched_x(drum, I.snare(.6, seed=84 + fr + k), fr + 9 + k * 18 if k % 2 else fr + k * 18)
    for k, (m, d) in enumerate(((62, 1.), (65, 1.), (69, 1.), (70, 1.), (69, 2.), (65, 2.), (62, 2.))):
        sched(viol, I.viol, 432 + [0, 9, 18, 27, 36, 54, 72][k], d, m, .8, pan=.12, seed=90 + k)
    sched(horn, I.horn, 468, 2., 50, .8, pan=-.2, seed=98)
    sched(horn, I.horn, 486, 2., 53, .8, pan=.2, seed=99)
    sched(choir, I.choir, 432, 8., 50, .6, vowel='a', seed=100)
    for k in range(12):
        sched_x(bass, I.bass(38, .5, .8, seed=86 + k), 432 + k * 9)

    # ---- 528-624: the titan fight.  everything, 8ths, horn calls, high violins.
    eighths(528, .9, stab, DM8, 110)
    eighths(564, .95, stab, BB8, 111)
    eighths(600, 1.0, stab, DM8, 112)
    for fr in (528, 564, 600):
        for k in range(8):
            sched_x(drum, I.taiko(1., .7, .95 if k % 2 == 0 else .7, seed=113 + fr + k), fr + k * 4.5)
        sched_x(drum, I.snare(.8, seed=114 + fr), fr + 9)
        sched_x(drum, I.snare(.8, seed=115 + fr), fr + 27)
        sched_x(drum, I.ride(.6, seed=116 + fr), fr)
    for k, (m, d, fr) in enumerate(((38, 1., 528), (45, 1., 546), (46, 1., 564), (45, 1., 582), (50, 2., 600))):
        sched(horn, I.horn, fr, d, m, .9, pan=-.25 + .1 * k, seed=120 + k)
    sched(viol, I.viol, 564, 2., 74, .6, pan=.2, seed=126)
    sched(viol, I.viol, 582, 2., 73, .6, pan=-.2, seed=127)
    sched(choir, I.choir, 528, 8., 50, .8, vowel='a', seed=128)
    for k in range(10):
        sched_x(bass, I.bass(38, .5, .9, seed=122 + k), 528 + k * 9)

    # ---- 624-696: the kill.  one blow, then a cello lament.
    sched_x(drum, I.taiko(1., 1., 1.2, seed=130, big=True), 624)
    sched(cello, I.cello, 630, 3., 43, .8, pan=.05, seed=131)
    sched(cello, I.cello, 654, 3., 46, .75, pan=-.05, seed=132)
    sched(cello, I.cello, 678, 4., 50, .7, seed=133)
    sched(choir, I.choir, 630, 6., 45, .45, vowel='m', seed=134)
    sched(str_, I.strings, 624, 6., 50, .35, pan=-.15, seed=135)
    sched(str_, I.strings, 624, 6., 57, .3, pan=.2, seed=136)
    sched_x(drum, I.taiko(1., .9, .6, seed=137), 660)

    # ---- 696-792: the transformation.  chromatic swell, roll, the flash, brass.
    for k, m in enumerate((45, 46, 47, 48, 49, 50)):
        sched(stab, I.stabs, 700 + k * 4, .42, m, .5 + .06 * k, pan=.2 - .08 * k, seed=145 + k)
    for k in range(14):
        sched_x(drum, I.taiko(1., .6, .4 + .05 * k, seed=140 + k), 700 + k * 3)
    sched(choir, I.choir, 700, 8., 50, .4, vowel='a', seed=150)
    sched(choir, I.choir, 730, 6., 50, .9, vowel='a', seed=151)
    sched_x(drum, I.taiko(1., 1., 1.3, seed=152, big=True), 744)
    sched_x(drum, I.kick(1., seed=153), 744)
    sched(horn, I.horn, 756, 3., 38, 1.0, pan=-.2, seed=154)
    sched(horn, I.horn, 756, 3., 45, .8, pan=.2, seed=155)
    sched(str_, I.strings, 756, 6., 50, .6, pan=-.15, seed=156)
    sched(str_, I.strings, 756, 6., 57, .5, pan=.15, seed=157)
    sched(str_, I.strings, 756, 6., 62, .4, pan=0., seed=158)
    sched(choir, I.choir, 756, 6., 38, .7, vowel='o', seed=159)
    sched(bass, I.bass, 720, 8., 38, .8)

    # ---- 792-864: the Colossal.  brass calls, 8ths, choir at full weight.
    sched_x(drum, I.taiko(1., 1., 1.1, seed=160, big=True), 792)
    sched_x(drum, I.taiko(1., 1., 1.1, seed=161, big=True), 828)
    for k in range(8):
        sched_x(drum, I.taiko(1., .7, .9, seed=162 + k), 792 + k * 9)
        sched(stab, I.stabs, 792 + [0, 4, 9, 13, 18, 22, 27, 31][k], .42, DM8[k % 8], .9, pan=.15, seed=170 + k)
    for k, (m, fr) in enumerate(((38, 792), (45, 810), (46, 828), (45, 846))):
        sched(horn, I.horn, fr, 2., m, 1.0, pan=-.2 + .13 * k, seed=180 + k)
    sched(choir, I.choir, 792, 8., 50, .9, vowel='a', seed=190)
    sched(choir, I.choir, 792, 8., 38, .6, vowel='a', seed=191)
    sched(str_, I.strings, 792, 8., 50, .6, pan=-.15, seed=192)
    sched(str_, I.strings, 792, 8., 57, .5, pan=.15, seed=193)
    sched(str_, I.strings, 792, 8., 62, .4, pan=0., seed=194)
    for k in range(8):
        sched_x(bass, I.bass(38, .5, 1.0, seed=182 + k), 792 + k * 9)

    # ---- 864-960: the charge.  fastest ostinato, violin on top, into the last blow.
    eighths(864, 1.0, stab, DM8, 200)
    eighths(900, 1.0, stab, BB8, 201)
    eighths(936, 1.0, stab, DM8, 202)
    for fr in (864, 900, 936):
        for k in range(8):
            sched_x(drum, I.taiko(1., .6, 1.0 if k % 2 == 0 else .8, seed=203 + fr + k), fr + k * 4.5)
        sched_x(drum, I.snare(.7, seed=204 + fr), fr + 4.5)
        sched_x(drum, I.snare(.7, seed=205 + fr), fr + 22.5)
        sched_x(drum, I.ride(.6, seed=206 + fr), fr)
    for k, (m, d, fr) in enumerate(((74, 1., 864), (74, 1., 873), (77, 1., 882), (74, 1., 891),
                                    (70, 1., 900), (72, 1., 909), (74, 2., 918), (77, 2., 936))):
        sched(viol, I.viol, fr, d, m, .8, pan=.12 - .06 * (k % 3), seed=210 + k)
    for k, (m, fr) in enumerate(((50, 864), (57, 882), (62, 900), (57, 918))):
        sched(horn, I.horn, fr, 2., m, .9, pan=-.2 + .13 * k, seed=220 + k)
    sched(choir, I.choir, 864, 8., 50, .9, vowel='a', seed=230)
    for k in range(10):
        sched_x(bass, I.bass(38, .5, 1.0, seed=205 + k), 864 + k * 9)
    sched_x(drum, I.taiko(1., 1., 1.2, seed=240, big=True), 954)

    # ---- 960-1056: the end card.  a last chord, one cello, a fade.
    sched_x(drum, I.taiko(1., 1., 1.2, seed=241, big=True), 960)
    sched(choir, I.choir, 960, 8., 50, .6, vowel='o', seed=242)
    sched(bass, I.bass, 960, 9., 38, .6)
    sched(str_, I.strings, 996, 4., 57, .35, pan=-.15, seed=243)
    sched(str_, I.strings, 996, 4., 62, .3, pan=.15, seed=244)
    sched(cello, I.cello, 966, 4., 50, .7, seed=245)
    sched(cello, I.cello, 1014, 6., 50, .6, seed=246)
    sched(viol, I.viol, 996, 3., 69, .5, pan=.1, seed=247)
    sched(viol, I.viol, 1014, 3., 65, .45, pan=-.1, seed=248)
    sched(choir, I.choir, 1008, 6., 45, .35, vowel='m', seed=249)
    return dict(bass=bass, str=str_, stab=stab, viol=viol, cello=cello, horn=horn, choir=choir, drum=drum)
