"""Render the score and effects, add room tone/reverb, EQ, compression, limiter, write out/soundtrack.wav."""
import numpy as np, os, time
from .dsp import SR, norm, write_wav, reverb, ir_make, filt, SPF
from . import score, sfx

N = 1056 * (SR // 24)
LEVELS = dict(bass=.85, str=.60, stab=.75, viol=.80, cello=.80, horn=.85, choir=.90, drum=.95)


def compress(x, thr=.55, ratio=3.5, knee=.12):
    a = np.abs(x); knee_lo = thr - knee
    t_ = (a - knee_lo) / (2 * knee + 1e-9)
    g = np.where((a > knee_lo) & (a < thr), 1 - (1 - 1 / ratio) * t_ * t_, 1.)
    g = np.where(a >= thr, (thr + (a - thr) / ratio) / (a + 1e-9), g)
    return x * g


def limiter(x, ceiling=.97):
    a = np.abs(x).max()
    if a > ceiling: x = x * (ceiling / a)
    return np.tanh(x * 1.05) / np.tanh(1.05)


def build():
    t0 = time.time(); B = score.render(); S = sfx.render()
    print('score/sfx %.1fs' % (time.time() - t0), flush=True)
    ir = ir_make(2.4, seed=3, decay=2.6, predelay=.016, brightness=.5)
    ir2 = ir_make(1.2, seed=5, decay=3.6, predelay=.008, brightness=.7)
    mix = np.zeros((N, 2), np.float32); send = np.zeros((N, 2), np.float32)
    for name, b in B.items():
        lv = LEVELS.get(name, .8); mix += b.buf * lv; send += b.buf * lv * .42
    print('reverb %.1fs' % (time.time() - t0), flush=True)
    wet = reverb(send, ir); mix = mix * .78 + wet * .60
    mix += S.buf * .75; wet2 = reverb(S.buf * .30, ir2); mix += wet2 * .55
    mix = filt(mix, 26, 'hp'); mix = filt(mix, 16000, 'lp')
    # head and tail fades
    fi = np.clip(np.arange(N) / (0.35 * SR), 0, 1)[:, None]
    fo = np.clip((N - np.arange(N)) / (1.6 * SR), 0, 1)[:, None]
    mix = mix * fi * fo
    mix = compress(mix, thr=.52, ratio=3.0); mix = limiter(mix, .97); mix = norm(mix, .95)
    os.makedirs('out', exist_ok=True); write_wav('out/soundtrack.wav', mix)
    print('wrote out/soundtrack.wav %.1fs  peak %.2f rms %.3f' % (time.time() - t0, np.abs(mix).max(), np.sqrt(np.mean(mix ** 2))), flush=True)
    return mix


if __name__ == '__main__':
    build()
