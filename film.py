"""進撃: 24 fps, 160 BPM, 9 frames a beat, 36 frames a bar.  (id, first frame, frames)"""
SHOTS = [('a1', 0, 96), ('a2', 96, 96), ('a3', 192, 72), ('b1', 264, 96), ('b2', 360, 72),
         ('b3', 432, 96), ('c1', 528, 96), ('c2', 624, 72), ('d1', 696, 96), ('d2', 792, 72),
         ('e1', 864, 96), ('g1', 960, 96)]
START = {s: a for s, a, n in SHOTS}
LEN = {s: n for s, a, n in SHOTS}
N = 1056
assert all(a + n == b for (_, a, n), (_, b, _) in zip(SHOTS, SHOTS[1:])) and SHOTS[-1][1] + SHOTS[-1][2] == N
