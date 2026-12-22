# How SNOW GLOBE was made

The film was made in Claude Code with Opus 5.6. A person set the quality bar, picked one idea from a list and went to sleep. Seven hours later the
film was finished. There were no notes on stills and no feedback rounds in between.

| when | what |
|---|---|
| 0:00 | The idea is picked: a creature in a snow globe who wants to touch real snow. |
| 0:00 - 1:00 | The brief, the timeline, the hero, the globe, the room, the town, the score, a full draft, the fixes. |
| 1:00 - 7:00 | The final render, one shot after another: 720 frames, 5 h 58 min of pure render time on an RTX 3060 Ti. |
| 7:00 | Glow, sound, MP4, final checks. |

The room and the town were built by two agents at the same time as the hero, the acting and the sound.

## What made it work

**One clock.** [`src/act.py`](../src/act.py) holds every moment of the film as a number. `flake=17.5` is the moment the snowflake touches
the nose, for the hero, the snowflake, the camera and the bell.

**Stand-ins.** The room was lit around an orange egg with red ears long before the real hero moved in.

| hero test | globe test | the stand-in |
|---|---|---|
| ![hero test](behind/hero-test.jpg) | ![globe test](behind/globe-test.jpg) | ![stand-in](behind/stand-in.jpg) |

**Coarse to fine.** Every shot renders its frames 16 apart first. After a few minutes the whole shot is there as a flip book, and a
mistake costs minutes.

**Checks before pictures.** BVH trees test the hero against the glass, the trees and the house on every frame. The first check found the tip of
the scarf touching the glass by 0.3 mm.

## What went wrong on the way

- **The snowdrift looked like a puddle.** The bump he pops out of is now a soft gaussian mound, and a rim of snow comes up from under it.
- **The snowflake sank into his nose.** It is now placed on the exact surface of the nose and turned to face the camera.
- **The light jumped in the big finale.** When the room appeared behind the sky, it threw a shadow on the whole town in one frame. The
  town now has its own light that the room can not block.
- **The trees outside the window went flat.** Their fog was measured in world units, and in the finale the room is 67 times bigger.
- **One frame took a minute instead of four seconds.** The globe under the snow was shrunk to almost zero, and its fur became thousands of
  broken hairs. It is hidden now, not shrunk.
