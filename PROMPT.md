# SNOW GLOBE: the prompt

Paste everything below the line into Opus 5.6 in Claude Code. You need Blender 5.2, Python 3.11+ with `numpy`, `scipy` and
`opencv-python`, ffmpeg, and a GPU like an RTX 3060 Ti or better.

This is the production brief of the film, cleaned up into one piece. Want your own story? Keep the rules, and replace
**THE STORY**, **THE HERO** and **THE SHOTS**.

---

Make a 30-second animated story film, **SNOW GLOBE**, entirely in code. Blender Cycles for the picture, Python for the
animation, the music and every sound. No video model, no image model, no audio samples. There is no text in the frame, no
voice and no logo. A child must understand the story with the sound off.

Work on your own from start to finish. Make every creative decision yourself, look at your own frames, fix what is weak, then
render the final film and check it.

## WHAT TO DELIVER

1. **snow-globe.mp4**: 1920x1080, 24 fps, 30.0 s = 720 frames, H.264, yuv420p, BT.709, AAC 48 kHz.
2. **The source**: one command builds the soundtrack, the frames and the MP4.
3. All rendered frames stay on disk, so a fix never means rendering the whole film again.

## THE STORY

One hero, one wish, two failures, one decision, one reward, one twist.

A tiny furry creature lives inside a snow globe on a desk by an open window. Outside, real snow is falling. Inside, there is
none. He wants to touch it. He runs at the glass and bounces off. He runs again: the globe jumps off its stand, but it stops.
He shakes himself, gets angry, and runs for the third time. The globe rolls down the whole desk, out of the window, and drops
into a deep snowdrift. Silence. He pops out of the snow, and the first real snowflake of his life melts on his nose. He climbs
a hill and sees a snowy town full of lights. Then the sky fades away. Behind the town there is a giant face pressed to the
glass, and it is his own. The whole town stands inside a bigger snow globe on the same desk. He waves. The giant waves back.

## THE HERO

- 3 cm tall in the story. A round head bigger than the body, two short legs, two arms, a small tail.
- Honey-yellow fur with a cream muzzle and belly, orange cheeks. Real hair curves, about 240,000 of them, with clumps, a
  little tuft on top and short hair around the eyes.
- Big glossy black eyes with white highlights, a small nose, thin brows. Red earmuffs, red mittens, a knitted red scarf with one long end.
- He acts with the whole body: squash and stretch, lean, brows, eye direction, blinks, mouth shapes (flat, o, smile, open).
  Every move has a small wind-up before it and a settle after it.
- Keep strong red and yellow away from the background right behind him.

## THE SHOTS

| time | shot |
|---|---|
| 0.0 - 4.0 | **The face.** Close on him, palms and nose against the glass, looking at the snow. Frame 0 works as a poster. The camera flies back out of the open window: a tiny globe on a big desk, a warm room with a fireplace, snow in front of the lens. |
| 4.0 - 8.2 | **Two tries.** Side view of the globe. He backs up, runs, hits the glass at 5.25, lands on his bottom and shakes his head. He gets up angrier. The second hit at 7.05 throws the globe off its stand. It lands on the desk at 7.32, rolls a little, and stops at 8.0. |
| 8.2 - 9.4 | **The decision.** Closer. He shakes the snow off, his brows go down, he leans forward. |
| 9.4 - 12.6 | **The run.** He runs inside the ball like a hamster in a wheel. The camera tracks along the desk past wool, a mug, books and pine cones. The ball hops over a pencil at 11.33 and leaves the window sill at 12.3 in a burst of snow. |
| 12.6 - 15.2 | **The fall.** Low angle at the wall of the house, icicles, ivy, a lantern. The globe falls past the camera and lands in the drift at 14.25. A big soft cloud of snow, then almost nothing moves. |
| 15.2 - 19.7 | **The first snowflake.** Blue evening, a smooth bump in the snow, the broken globe out of focus behind it. He pops out at 15.95 and shakes his head. One big snowflake comes down and lands on his nose at 17.5. He goes cross-eyed. It melts at 18.3. Pure joy. |
| 19.7 - 30.0 | **The town and the twist, one take, no cut.** He takes three steps to the top of the hill. The town opens below him. From 22.0 to 23.5 the sky turns transparent and his own giant face stands behind it. The small one waves at 24.05, the giant waves back at 25.2. The camera flies back through the glass and stops at 28.5: a snow globe with a town inside, on a desk, and the giant hero behind it. Hold. |

The last picture must be good enough for a wallpaper.

## THE WORLD

Every place has three sizes of detail: big shapes, things, and wear on the things. Bevel every edge. No bare primitives, no plain
walls, no grid of copies.

- **The room.** A wooden desk by a sash window. On it: books, a mug, wool with needles, pine cones, candles, peeled
  tangerines, a gift, a clock, a pencil. Behind it: a fireplace with real light, a bookcase, an armchair, a lamp, a Christmas
  tree, string lights. Frost on the upper panes, snow on the sill, icicles outside.
- **The globe.** Real glass with thickness, a turned wooden stand, a snowy ground, a few pines, a small house with lit windows, a lamp post.
- **The town.** About 40 houses in ten different designs with crooked roofs, timber, balconies and dormers, a church with a clock,
  a square with a Christmas tree and market stalls, a frozen river with a bridge, lanterns, chimney smoke, hills of firs, layers of mountains.
  Houses never overlap each other, the streets or the river.

## LIGHT AND COLOUR

Blue hour outside against warm honey light inside. That contrast tells the story: warm is home, blue is the wish. It should look
like a frame from an animated feature: rich, clean and readable, soft but never muddy, never dark.

- Three lights on the hero in every shot: a key, a rim that cuts him off the background, a soft fill. Check that his face is
  always the first thing you see.
- Shallow depth of field in the close shots. The face stays sharp.
- AgX view transform. Glow only on lights that are both hot and warm. A light vignette. Fine dither, so the sky has no bands.

## THE ONE TECHNICAL IDEA

The ending is one real take, not a trick with two videos.

- The town set is a round piece of land inside a glass sphere 48 units in radius. The room is the same room model as in the first
  shot, scaled up until its small globe is exactly as big as that sphere.
- The sky dome fades from solid to transparent. The room has been standing behind it all the time.
- The camera distance grows on a logarithmic scale, from 1.3 to 222 units, so the pull-back feels even from a hero 3 cm tall
  to a whole desk.
- Light the two worlds separately with light linking. If the room suddenly throws a shadow on the town, the picture jumps.

## HOW TO BUILD IT

- **One clock.** One file, `act.py`, holds the shots, every story moment, the path of the ball and the camera. The animation, the
  sound and the checks all read this file.
- **Everything is a pure function of time.** No simulation, no hidden state. Any frame can be rendered alone, in any order.
- **One Blender process per shot.** Build the scene, bake a linear key on every frame, render only the frames that are missing.
  Bake each shot on its own, so motion blur never mixes two shots at a cut.
- **The ball rolls, it does not slide.** Rotation = distance / radius. The ground inside stays level and only rocks a little.
- **Snow is a point cloud** that is computed again for every frame. Dead particles are removed, not shrunk. Falling snow never
  covers the hero's face. The big burst at the end of the fall is about 86,000 points.
- **Stand-ins first.** Put a rough stand-in into every scene at the very start, so the room, the town and the hero can be built at the same time.
- If you can run agents, split the work by file: hero and acting, room, town, sound, direction.

## SOUND

All synthesized with numpy, no samples. About -15.5 LUFS, true peak under -1.5 dBTP.

- One simple tune in D major. It starts as a music box inside the globe and ends as a full orchestra with a choir over the town.
- Inside the globe everything sounds small and closed. When he comes out, the sound opens.
- Every step, bump, roll, landing and snow crunch sits on its picture frame.
- The sound starts on frame 0. Right after the fall there is real silence. The snowflake gets one tiny bell.

## RULES

- Read the whole story with the sound off. If one moment is not clear, change the acting, not the sound.
- Nothing goes through anything else. Before the final render, test the hero against the glass, the trees and the house on every
  frame with BVH trees, and the rolling ball against everything on the desk.
- Look at your own frames all the time, as small contact sheets, then at full size.
- Draft the whole film first at 960x540, every second frame. Fix the story and the timing there.
- Render the final from coarse to fine: every 16th frame of a shot first, then the ones between. You see a mistake in the first
  minutes, not after an hour.
- Final quality: 1920x1080, 96 samples with a noise threshold of .02 (64 and .03 for the last shot), OpenImageDenoise with albedo and normal, motion blur 0.5.
- Only one render at a time on the GPU. If Blender crashes, start it again and go on from the missing frames.
- Check the finished file with numbers: 720 frames, 30.0 s, no black or frozen frames, no brightness jumps except at cuts, loudness,
  and every sound on its frame. Say honestly what you could not check.
