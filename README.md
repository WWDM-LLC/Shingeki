Original inspiration, source info, and skill(s) belongs to both Chetaslua (GitHub.com/ChetasLua) (Twitter/X Profile: @chetaslua) and Gokaygokay (GitHub.com/gokayfam) (Twitter/X Profile: @gokayfam)

# 進撃 — SHINGEKI

A short anime film drawn **entirely in code**.  Every frame is geometry, ink and light
computed from nothing but Python — no images, no fonts, no recordings, nothing extracted
from any official production.  The soundtrack is a synthesised score: oscillators,
formant filters and noise, mixed frame-locked to the picture.

**44 seconds · 1056 frames · 1920×1080 @ 24 fps · cut to 160 BPM (9 frames a beat).**
An unofficial, non-commercial fan homage to *Attack on Titan* (see disclaimer below).

## Requirements

- Python 3.10 or newer (3.11 / 3.12 recommended)
- A machine with several cores and a few GB of RAM; a full render takes roughly
  5–15 minutes depending on CPU
- ffmpeg is not needed separately: the `imageio-ffmpeg` wheel ships a binary
- Python packages: see `requirements.txt`

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

`tools/py` is a thin wrapper that runs `.venv/bin/python` when it exists and
`python3` otherwise, so every command below works with either.

## Running it

    tools/py -m audio.build               # synthesise the soundtrack  -> out/soundtrack.wav
    tools/py tools/render.py c1 --jobs 6  # render one shot            -> out/c1.mkv
    tools/py tools/film.py --assemble     # render all + join score    -> dist/shingeki.mp4

`tools/render.py` renders every frame of a shot in parallel chunks and pipes raw
video into libx264 (crf 18, bt709).  `tools/film.py --assemble` checks that every
shot is complete, then concatenates the twelve MKVs with the soundtrack into the
final MP4 (AAC 320k).  Use `--only a,b,c` to render a subset, `--jobs N` to set
the worker count.

## The shots

| id  | frames | what happens |
|-----|--------|--------------|
| a1  | 96  | title: the Wings of Freedom over a dark field, 進撃, a slash of light |
| a2  | 96  | Shiganshina at dawn, the unbreached Wall; mist and dust over the roofs |
| a3  | 72  | the breach: the Colossal's foot comes down; steam, rubble, shock |
| b1  | 96  | Eren, small in front of the ruin; breathing, the head rising, the rage |
| b2  | 72  | the ODM gear: crouch, canisters, gas, the launch |
| b3  | 96  | the swing and **the spin attack**: wire, rotation, blades out, ghosts |
| c1  | 96  | the titan fight: swings, cuts, staggers, smears |
| c2  | 72  | the kill: the titan tumbles and lands; Eren kneels and watches |
| d1  | 96  | the transformation: convulsion, flash, the titan rising from the steam |
| d2  | 72  | the Colossal Titan walking, heavy steps, steam rolling off the hide |
| e1  | 96  | the charge: three soldiers on full sprint cycles, cloaks streaming |
| g1  | 96  | end card: wings, 進撃, SHINGEKI, embers |

## Layout

    aot/      the engine: Skia-backed ink/cel layers, an SDF figure pipeline
              (skeletons, poses, muscles, cloth, heads), gouache paint, compositing
              and finishing, a 3-D camera, world plates, effects, hand-lettered type
    audio/    the score: DSP bus, instruments, frame-synced score, SFX, master chain
    chars/    Eren, Mikasa, Levi and the titans: proportions, costumes, palettes
    shots/    the twelve shots; each is a class with setup() and frame(f)
    tools/    render.py, film.py, still.py, and the py wrapper
    film.py   the timeline: shot ids, start frames, lengths

Characters are animated, not posed: `Fig.anim()` drives pose sequences, tracked
paths, sprint/walk cycles, breathing, head turns and grip; cloaks and hair lag
behind the motion on their own; strikes leave swept-limb smears; the spin attack
stacks afterimage ghosts.

## QA

    tools/py tools/still.py c1 0 24 48 72 --sheet

writes contact sheets of finished frames to `qa/<shot>/` — the quickest way to
see what the engine is doing without rendering a whole shot.

## Disclaimer

This is an unofficial fan work.  Attack on Titan (進撃の巨人) and its characters
belong to Hajime Isayama / Kodansha / MAPPA-Wit.  This project is non-commercial,
contains no assets extracted from any official production, and exists purely as an
exercise in code-as-animation.  The code is provided as-is, for study and enjoyment.
