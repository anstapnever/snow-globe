<p align="center">
  <img src="docs/stills/hero.jpg" alt="Snow Globe: a tiny creature looks up at his own giant face behind a snowy town">
</p>

<h1 align="center">SNOW GLOBE</h1>

<p align="center">
  A 30-second animated film about a tiny creature who wants to touch real snow.<br>
  Every shot, every move and every sound is made with code. No video model, no image model.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/made_with-Opus_5.6-D97757?style=for-the-badge" alt="Made with Opus 5.6">
  <img src="https://img.shields.io/badge/Blender-5.2_Cycles-1f3a5f?style=for-the-badge&logo=blender&logoColor=white" alt="Blender 5.2 Cycles">
  <img src="https://img.shields.io/badge/Python-3.11+-e0a030?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/frames-720-b3261e?style=for-the-badge" alt="720 frames">
</p>

<p align="center">
  <b><a href="PROMPT.md">The prompt</a></b> ·
  <a href="film/snow-globe.mp4">Watch the film</a> ·
  <a href="docs/MAKING.md">How it was made</a> ·
  <a href="#use-the-prompt">Use the prompt</a> ·
  <a href="#run-it">Run it</a>
</p>

---

<p align="center"><img src="docs/preview.webp" alt="Preview of the film" width="100%"></p>

## The story

| | |
|---|---|
| ![His face at the glass](docs/stills/poster.jpg) | ![The globe on the desk](docs/stills/desk.jpg) |
| Outside, real snow is falling. | Inside his snow globe there is none. |
| ![The globe rolls](docs/stills/roll.jpg) | ![Out of the window](docs/stills/window.jpg) |
| Two failed tries. Then he runs until the whole globe rolls... | ...along the desk and out of the window. |
| ![The fall](docs/stills/fall.jpg) | ![The first snowflake](docs/stills/flake.jpg) |
| A long way down, into a deep snowdrift. | The first real snowflake of his life. |
| ![The town](docs/stills/town.jpg) | ![The last picture](docs/stills/last.jpg) |
| He climbs a hill and finds a whole town. | And the town is inside a snow globe too. |

## Use the prompt

1. Install [Blender 5.2](https://www.blender.org/download/), Python and [ffmpeg](https://ffmpeg.org/).
2. Open Opus 5.6 in Claude Code in an empty folder.
3. Paste **[PROMPT.md](PROMPT.md)**.

For your own film, change three parts of the prompt: **THE STORY**, **THE HERO** and **THE SHOTS**. The rest is about light,
camera, sound and checks, and it works for any story. You will get your own version of the film, not a copy of this one frame by frame.

## How it works

| Part | How it is made |
|---|---|
| The hero | about 240,000 real hairs per copy, posed by a function of time: squash, lean, brows, blinks, mouth ([`hero.py`](src/hero.py), [`play.py`](src/play.py)) |
| The room | desk, window, fireplace, bookcase, tree and more than 20 small things, all built from code ([`room.py`](src/room.py)) |
| The town | 38 houses in ten designs, a church, a square, a river and hills of firs ([`town.py`](src/town.py)) |
| The snow | point clouds, computed again for every frame, up to 86,000 points in the big burst ([`film.py`](src/film.py)) |
| The finale | one take of 10 seconds: the sky fades out, and the room from the first shot is standing behind it, 67 times bigger ([`act.py`](src/act.py)) |
| The sound | music box, strings, choir, bells and every step, synthesized with numpy ([`audio.py`](src/audio.py)) |

Everything is a pure function of time, so frames render in any order, and the render can stop and go on.

**Numbers:** 7 shots, 720 frames at 24 fps, 1920x1080, about 3,600 lines of Python, 6 hours of rendering on an RTX 3060 Ti.

## Run it

You need Blender 5.2, Python 3.11+, ffmpeg and a GPU.

```bash
pip install -r requirements.txt
python render.py --draft
python render.py
```

The first render is a quick draft in `prev/draft`. The second one makes the full film in `out/snow-globe.mp4`. If Blender is not on your PATH,
add `--blender "path/to/blender"`.

| Tool | What it does |
|---|---|
| `render.py` | soundtrack, frames and MP4, skips the frames that are already there |
| `tools/finish.py` | glow, vignette, dither, MP4 |
| `tools/sheet.py` | contact sheet of any frames |
| `tools/scan.py` | finds jumps, frozen frames and light pops |
| `tools/audio_check.py` | loudness, peaks, and every sound against its moment in the film |
| `tools/ballcheck.py` | the rolling globe against everything on the desk |

To test the hero against the glass and the trees: `blender -b --factory-startup -P src/film.py -- B --check`

## Layout

```
PROMPT.md      the full prompt
render.py      builds everything
src/           the film: timing, acting, hero, globe, room, town, sound
tools/         finishing and checks
film/          the finished film
docs/          stills and the story of how it was made
assets/        two textures
```

## License

MIT, see [LICENSE](LICENSE). The two textures (wall plaster and linen) are from [Poly Haven](https://polyhaven.com), CC0.
