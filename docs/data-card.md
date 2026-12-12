# Data card

## Footage
I film my own games and training from a fixed camera behind my goal.

- 60 fps, so one frame is 16.7 ms. Reaction time can't be measured finer than that.
- Centered behind the goal with all four corners in frame. The goal is 7.32 × 2.44 m, which gives real-world scale.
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
- Raw video, frames, venues, and names are never committed. Only session IDs and labels are.
- Published clips blur everyone who hasn't agreed to appear.
- No footage of minors.

## Known limits
- One person does the labeling, so there is no check on label agreement.
- Most footage is of one keeper, so results may not carry over to others.
