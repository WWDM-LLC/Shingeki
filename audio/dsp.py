"""Zero-dependency DSP: oscillators, filters, envelopes, reverb, mixing.  48 kHz stereo float32."""
import numpy as np, math, os, wave, struct
from scipy.signal import butter, sosfilt, fftconvolve

SR = 48000
FPS = 24
SPF = SR // FPS          # samples per frame (2000)


def t(n):
    return np.arange(n, dtype=np.float32) / SR


def sine(f, n, ph=0.):
    return np.sin(2 * np.pi * f * t(n) + ph).astype(np.float32)


def saw(f, n, ph=0.):
    x = (f * t(n) + ph / (2 * np.pi)) % 1.
    return (2 * x - 1).astype(np.float32)


def square(f, n):
    return np.sign(saw(f, n)).astype(np.float32)


def noise(n, seed=0, kind='white'):
    r = np.random.default_rng(seed)
    x = r.standard_normal(n).astype(np.float32)
    if kind == 'pink':
        sos = butter(2, 400, btype='low', fs=SR, output='sos'); x = sosfilt(sos, x).astype(np.float32)
        x /= np.std(x) + 1e-9
    return x


def adsr(n, a=.02, d=.2, s=.7, r=.2, curve=2.0):
    t_ = np.arange(n) / SR
    A = np.clip(t_ / max(a, 1e-5), 0, 1) ** (1 / curve)
    D = np.exp(-np.maximum(t_ - a, 0) / max(d, 1e-5))
    R = np.clip((n / SR - t_) / max(r, 1e-5), 0, 1) ** curve
    return (A * (s + (1 - s) * D) * R).astype(np.float32)


def exp_env(n, tau, attack=.01):
    t_ = np.arange(n) / SR
    return (np.clip(t_ / attack, 0, 1) * np.exp(-t_ / tau)).astype(np.float32)


def filt(x, fc, kind='lp', q=0.7, order=2):
    btype = {'lp': 'lowpass', 'hp': 'highpass', 'bp': 'bandpass'}[kind]
    if kind == 'bp' and np.isscalar(fc): fc = [max(20., fc * .6), min(SR / 2 - 20., fc * 1.5)]
    sos = butter(order, fc, btype=btype, fs=SR, output='sos')
    return sosfilt(sos, x).astype(np.float32)


def formant(x, freqs, amps, bw=(90, 120, 160, 220)):
    """4-resonator formant filter (parallel), amps = gains"""
    out = np.zeros_like(x)
    for f, a, b in zip(freqs, amps, bw):
        sos = butter(2, [max(20, f - b), min(SR / 2 - 20, f + b)], btype='bandpass', fs=SR, output='sos')
        out += a * sosfilt(sos, x)
    return out.astype(np.float32)


def reverb(x, ir):
    if x.ndim == 1:
        y = fftconvolve(x, ir)[:len(x)]
        return y.astype(np.float32)
    out = np.stack([fftconvolve(x[:, c], ir)[:len(x)] for c in range(x.shape[1])], -1)
    return out.astype(np.float32)


def ir_make(sec=1.8, seed=1, decay=2.4, predelay=.012, brightness=.6):
    n = int(sec * SR); r = np.random.default_rng(seed)
    ir = r.standard_normal(n).astype(np.float32) * np.exp(-np.arange(n) / SR * decay)
    ir = filt(ir, 6000 * brightness + 800, 'lp')
    for k in range(6):
        i = int((predelay + k * .017) * SR)
        if i < n: ir[i] += (1 - k / 7) * .8
    ir[:int(predelay * SR)] *= .2
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    return ir


def pan_gain(p):
    p = np.clip(p, -1, 1)
    return np.sqrt((1 - p) / 2), np.sqrt((1 + p) / 2)


class Bus:
    def __init__(self, n, pan=0.0, gain=1.0, rev=0.0):
        self.buf = np.zeros((n, 2), np.float32); self.pan = pan; self.gain = gain; self.rev = rev

    def add(self, x, at, gain=1.0, pan=None):
        n = len(x); at = int(at)
        if at >= self.buf.shape[0]: return
        n = min(n, self.buf.shape[0] - at)
        p = self.pan if pan is None else pan
        gl, gr = pan_gain(p)
        self.buf[at:at + n, 0] += x[:n] * gl * gain * self.gain
        self.buf[at:at + n, 1] += x[:n] * gr * gain * self.gain

    def add_st(self, x, at, gain=1.0):
        n = len(x); at = int(at)
        if at >= self.buf.shape[0]: return
        n = min(n, self.buf.shape[0] - at)
        self.buf[at:at + n] += x[:n] * gain * self.gain


def norm(x, peak=1.0):
    m = np.max(np.abs(x)) + 1e-9
    return x * (peak / m)


def write_wav(path, x, sr=SR):
    x = np.clip(x, -1, 1)
    n = x.shape[0]
    data = (x * 32767).astype(np.int16).tobytes()
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes(data)
