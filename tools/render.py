"""python tools/render.py <shot> [--jobs 6] [--crf 18] [--out out/<shot>.mkv]
Renders every frame of a shot (1920x1080, 24 fps) to a near-lossless H.264 MKV, in parallel chunks."""
import sys, os, importlib, argparse, subprocess, time, tempfile, shutil
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
import imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe()
from aot import W, H, comp
import shots  # registers the Survey Corps and titan bodies into the engine


def chunk(args):
    shot, frames, path = args
    S = importlib.import_module('shots.' + shot).Shot(); S.setup()
    with open(path, 'wb') as fh:
        for f in frames:
            im = np.clip(S.frame(f), 0, 1)
            fh.write(comp.to8(im, f).tobytes())
    return path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('shot'); ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--crf', default='18'); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    m = importlib.import_module('shots.' + a.shot); n = m.Shot.n
    out = a.out or f'out/{a.shot}.mkv'; os.makedirs('out', exist_ok=True)
    j = max(1, min(a.jobs, n // 8 if n >= 8 else 1)); step = (n + j - 1) // j
    ranges = [(i, min(n, i + step)) for i in range(0, n, step)]
    tmp = tempfile.mkdtemp(prefix='shg_')
    t = time.time()
    with __import__('multiprocessing').Pool(j) as P:
        paths = P.map(chunk, [(a.shot, list(range(a0, a1)), os.path.join(tmp, f'{a.shot}_{k}.raw')) for k, (a0, a1) in enumerate(ranges)])
    with open(os.path.join(tmp, 'all.raw'), 'wb') as fh:
        for p in paths: fh.write(open(p, 'rb').read())
    cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '24', '-i', os.path.join(tmp, 'all.raw'),
           '-c:v', 'libx264', '-preset', 'slow', '-crf', a.crf, '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', out]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f'{a.shot}: {n} frames -> {out}  {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
