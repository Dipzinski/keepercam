<div align="center">

# KeeperCam

**Put a camera behind your goal and get a clip and a breakdown of every shot you faced.**

[![CI](https://github.com/Dipzinski/keepercam/actions/workflows/ci.yml/badge.svg)](https://github.com/Dipzinski/keepercam/actions/workflows/ci.yml)

[What works today](#what-works-today) · [The 18-pixel ball](#finding-an-18-pixel-ball) · [How it works](#how-it-works) · [Run it](#run-it) · [Roadmap](#roadmap)

<img src="docs/overlay.gif" width="900" alt="A goalkeeper dives for a shot. A box and skeleton follow the keeper, and a yellow line traces the ball.">

</div>

**Status: early.** It can follow the keeper, read their pose and trace the ball on a clip of one shot. This clip was filmed from in front of the goal. Behind-the-goal footage comes next.

## Why I'm building it
I'm a goalkeeper. Reviewing my own film means scrubbing through a full game to find a few shots, then guessing at things like how fast I reacted. I want that done for me from one fixed camera.

Filming from behind the goal makes it harder. The keeper has their back to the camera, the net is in front of the lens, and most public soccer footage is shot from the sideline.

## What works today
Give it a clip of one shot and the four corners of the goal.

- **It knows who the keeper is.** A goal is 7.32 × 2.44 m, so the corners give real-world scale. Anyone who isn't standing in the goal, or looks taller than it, is ruled out. ([keeper.py](keepercam/keeper.py))
- **It knows which ball matters.** Training sessions leave spare balls everywhere. The one in play is the one that travelled furthest. ([ball.py](keepercam/ball.py))
- **It reads the keeper's pose.** That's 17 body points, from the set position into the dive. ([pose.py](keepercam/pose.py))

On five shots that weren't used for tuning, checked by eye, it followed the keeper in all five and the ball in four. In the fifth it lost the ball at the kick.

**What it can't do yet:** find shots in a full recording, measure a save, or handle a moving camera. It can also lose the skeleton once the keeper is on the ground. It hasn't been tried from behind the goal or scored against hand labels.

## Finding an 18-pixel ball
By the time a shot reaches the goal, the ball is about 18 pixels wide in a 1920-pixel frame. The detector shrinks whatever it's given to 384 pixels, which leaves a ball less than 4 pixels wide, and it mostly misses.

So KeeperCam cuts the frame into overlapping 640-pixel crops and searches each one, which keeps the ball at about 11 pixels. It's the same pretrained model with no extra training.

<img src="docs/ball-search.svg" width="900" alt="Each square is one video frame between the kick and the keeper's touch. Searching the whole frame found the ball in 10 of 46 frames. Searching overlapping crops found it in 40 of 46.">

This is a count from one shot, not an accuracy score.

## How it works
Solid boxes are built. Dashed boxes are planned.

```mermaid
flowchart LR
    A[Clip and<br/>4 goal corners] --> B[Detect<br/>RF-DETR]
    B --> C[Follow the keeper<br/>ByteTrack]
    B --> D[Trace the ball]
    C --> E[Read the pose<br/>RTMPose]
    D --> F[Overlay video]
    E --> F
    D -.-> G[Find shots]
    E -.-> G
    G -.-> H[Clips and<br/>save metrics]
    classDef planned stroke-dasharray: 5 5
    class G,H planned
```

## How it will be evaluated
- **Split by session, not by frame.** Neighboring frames are nearly identical, so a random split would leak test data into training.
- **Simple baseline first.** A trained shot detector has to beat hand-written rules on the same held-out sessions. I'll report the result either way.

The [data card](docs/data-card.md) covers how footage is recorded and labeled, privacy, and known limits.

## Run it
You need [uv](https://docs.astral.sh/uv/). So far it has only been run on an Apple silicon Mac.

```bash
git clone https://github.com/Dipzinski/keepercam.git
cd keepercam
uv sync
uv run python -m keepercam.overlay clip.mp4 --goal 1324,373 1872,353 1868,540 1322,530
```

Swap in your own clip and the four inside corners of its goal, in pixels, clockwise from the top left. The camera has to stay still. The video is saved in `data/overlays/`, and the first run downloads the model weights.

To run the tests, use `uv run pytest`.

## Roadmap
- [x] Shot label format, checked on every push
- [x] Overlay video: keeper box, track, and skeleton from pretrained models
- [ ] Fine-tuned detector, compared with the pretrained one
- [ ] Reaction time, dive direction, and shot placement for each shot
- [ ] Shot detection: hand-written rules vs. a trained model
- [ ] Live demo

## How AI was used
Claude wrote the initial setup: packaging, CI, the label checker and its tests, and the first draft of these docs. For the vision pipeline I'm writing the code myself and using AI as a tutor.

## License
Copyright 2026 Kyle Dipzinski. No license yet, so all rights are reserved.
