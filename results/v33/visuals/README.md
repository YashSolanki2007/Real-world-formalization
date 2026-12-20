# V33 simulation replays

These half-speed MuJoCo replays use the saved trial settings. The [renderer](../../../v33/visuals.py) checks the simulated outcomes against the original records before exporting each clip.

## Slide and stack

[Watch the 14-second replay](slide-and-stack.mp4)

The robot pushes the orange block, lets it coast to a stop, then lifts it onto the green support. Both stages run in one continuous scene. The earlier calibration tap is outside the clip. This is trial `extra-17-6-slide` in [the combined task results](../joined.json).

![Four moments from the slide and stack replay](sequence.png)

## Fixed grip and slip feedback

[Watch the 8-second comparison](slip-feedback.mp4)

Both runs use the same 497 g block and pad friction. The fixed grip drops the block. The feedback controller tightens its grip three times with 0.5 mm sensor noise and 60 ms of added delay. This is trial `extra-379-1-carry` in [the sensor validation results](../noise.json).

![Side-by-side trial with fixed grip and slip feedback](comparison.png)

To render both clips from the repository root, install OpenCV with an H.264 encoder and Pillow alongside the [simulation dependencies](../../../v33/README.md). Run `python3 -B -m v33.visuals` with an available MuJoCo graphics context.
