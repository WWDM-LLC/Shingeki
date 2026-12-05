"""python tools/film.py --assemble [--crf 18]
Renders missing shots, joins them with out/soundtrack.wav into dist/shingeki.mp4 (1920x1080, 24 fps, AAC 320k)."""
import sys, os, subprocess, argparse, time, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
import imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe()
import film as FM


def check():
    bad = []
    for s, a, n in FM.SHOTS:
        p = f'out/{s}.mkv'
        if not os.path.exists(p): bad.append((s, 'missing')); continue
        r = subprocess.run([FF, '-v', 'info', '-i', p, '-f', 'null', '-'], capture_output=True, text=True).stderr
        m = re.findall(r'frame=\s*(\d+)', r); r = m[-1] if m else ''
        if r != str(n): bad.append((s, r, n))
    return bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--assemble', action='store_true'); ap.add_argument('--crf', default='18')
    ap.add_argument('--jobs', type=int, default=6); ap.add_argument('--out', default='dist/shingeki.mp4'); ap.add_argument('--only')
    a = ap.parse_args()
    ids = a.only.split(',') if a.only else [s for s, _, _ in FM.SHOTS]
    if not a.assemble or a.only:
        for s in ids:
            t = time.time(); r = subprocess.run([sys.executable, 'tools/render.py', s, '--jobs', str(a.jobs), '--crf', a.crf], capture_output=True, text=True)
            print(s, 'ok' if r.returncode == 0 else 'FAIL ' + r.stderr[-500:], '%.0fs' % (time.time() - t), flush=True)
    if a.assemble:
        bad = check(); print('check', bad or 'all shots complete', flush=True)
        if bad: sys.exit(1)
        os.makedirs('dist', exist_ok=True)
        open('out/list.txt', 'w').write(''.join(f"file '{os.path.abspath('out/' + s + '.mkv')}'\n" for s, _, _ in FM.SHOTS))
        cmd = [FF, '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-r', '24', '-i', 'out/list.txt', '-i', 'out/soundtrack.wav',
               '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'slow', '-crf', a.crf, '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '320k', '-shortest',
               '-movflags', '+faststart', a.out]
        rc = subprocess.run(cmd).returncode; print('rc', rc, a.out, '%.1f MB' % (os.path.getsize(a.out) / 1e6))
