"""python tools/still.py <shot> <frame>... [--sheet] [--strip a:b:step] [--scale s]
Finished stills -> qa/<shot>/fNNNN.jpg.  --sheet makes a contact sheet of the frames."""
import sys, os, importlib, argparse, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, cv2
cv2.setNumThreads(4)
import shots
from aot import comp
ap = argparse.ArgumentParser(); ap.add_argument('shot'); ap.add_argument('frames', nargs='*', type=int)
ap.add_argument('--sheet', action='store_true'); ap.add_argument('--strip'); ap.add_argument('--scale', type=float, default=1.0)
ap.add_argument('--out', default=None); ap.add_argument('--cols', type=int, default=3)
a = ap.parse_args()
fr = list(a.frames)
if a.strip: fr += list(range(*[int(v) for v in a.strip.split(':')])); a.sheet = True
m = importlib.import_module('shots.' + a.shot); S = m.Shot(); t = time.time(); S.setup(); print('setup %.1fs' % (time.time() - t))
d = a.out or f'qa/{a.shot}'; os.makedirs(d, exist_ok=True); ims = []
for f in fr:
    t = time.time(); im = S.frame(f); print(f, '%.2fs' % (time.time() - t))
    im8 = comp.to8(np.clip(im, 0, 1), f)
    if a.sheet:
        s = cv2.resize(im8, (640, 360), interpolation=cv2.INTER_AREA); cv2.putText(s, str(f), (8, 350), 0, .6, (255, 255, 0), 2); ims.append(s)
    else:
        comp.save(f'{d}/f{f:04d}.jpg', im8, 92)
if a.sheet:
    n = a.cols; rows = [np.hstack((ims[i:i+n] + [np.zeros_like(ims[0])] * n)[:n]) for i in range(0, len(ims), n)]
    comp.save(f'{d}/sheet.jpg', np.vstack(rows), 88); print(f'{d}/sheet.jpg')
