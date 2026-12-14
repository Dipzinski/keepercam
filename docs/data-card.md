# Data card

## Footage
I film my own games and training from a fixed camera. The plan is to film from behind my goal, but everything so far is from a tripod in front of it.

- 60 fps, so one frame is 16.7 ms. Reaction time can't be measured finer than that.
- All four corners of the goal are in frame. The goal is 7.32 × 2.44 m, which gives real-world scale.
- GoPro footage uses the Linear lens mode to avoid fisheye distortion.

## Shot labels
[`eval/events.csv`](../eval/events.csv) has one row per shot faced, labeled by hand from the video.

| Column | Values |
|---|---|
| `session` | Session ID, such as `2026-12-12-a` |
| `t_shot_s` | Seconds from the start of the video to the shot |
| `outcome` | `goal`, `catch`, `parry`, `off_target` |
| `action` | What the keeper did: `set`, `step`, `dive_left`, `dive_right`, `smother` |
| `camera` | `phone-behind`, `gopro-behind`, `sideline` |

Left and right are the keeper's own.

## Privacy
- Recordings and names are never committed. Only session IDs, labels, and the short clip in the README are.
- The README clip isn't blurred.
- No footage of minors.

## Known limits
- One person does the labeling, so there is no check on label agreement.
- Most footage is of one keeper, so results may not carry over to others.
