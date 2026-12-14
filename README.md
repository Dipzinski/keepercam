# KeeperCam

[![CI](https://github.com/Dipzinski/keepercam/actions/workflows/ci.yml/badge.svg)](https://github.com/Dipzinski/keepercam/actions/workflows/ci.yml)

Put a camera behind your goal and get a clip and a breakdown of every shot you faced.

![KeeperCam following the keeper and the ball through a save](docs/overlay.gif)

**Status: early.** On a clip of one shot, it follows the keeper, reads their pose and traces the ball in play. This clip was filmed from in front of the goal. Behind-the-goal footage comes next, and nothing has been scored against hand labels yet.

## Problem
I'm a goalkeeper. Reviewing my own film means scrubbing through a full game to find a few shots, then guessing at things like how fast I reacted. I want that done for me from one fixed camera.

Filming from behind the goal makes it harder. The keeper has their back to the camera, the net is in front of the lens, and most public soccer footage is shot from the sideline. The first experiment is to measure how well a pretrained detector copes with that view, then how much fine-tuning helps.

## Planned pipeline
```mermaid
flowchart LR
    A[60 fps video] --> B[Detect<br/>RF-DETR]
    B --> C[Track<br/>ByteTrack]
    C --> D[Pose<br/>RTMPose]
    D --> E[Find shots]
    E --> F[Clips and<br/>save metrics]
    G[4 goal corners] --> F
```

## Roadmap
- [x] Shot label format, checked on every push
- [x] Overlay video: keeper box, track, and skeleton from pretrained models
- [ ] Fine-tuned detector, compared with the pretrained one
- [ ] Reaction time, dive direction, and shot placement for each shot
- [ ] Shot detection: hand-written rules vs. a trained model
- [ ] Live demo

## How it will be evaluated
- **Split by session, not by frame.** Neighboring frames are nearly identical, so a random split would leak test data into training.
- **Simple baseline first.** A trained shot detector has to beat hand-written rules on the same held-out sessions. I'll report the result either way.

The [data card](docs/data-card.md) covers how footage is recorded and labeled, privacy, and known limits.

## Run it
You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Dipzinski/keepercam.git
cd keepercam
uv sync
uv run python -m keepercam.labels   # check the shot labels and count them
uv run pytest
```

To draw the overlay on your own clip, give it the four inside corners of the goal in pixels, clockwise from the top left. The camera has to stay still, and the clip should show one shot.

```bash
uv run python -m keepercam.overlay clip.mp4 --goal 1324,373 1872,353 1868,540 1322,530
```

The video is saved in `data/overlays/`. The first run downloads the model weights.

## How AI was used
Claude wrote the initial setup: packaging, CI, the label checker and its tests, and the first draft of these docs. For the vision pipeline I'm writing the code myself and using AI as a tutor.

## License
Copyright 2026 Kyle Dipzinski. No license yet, so all rights are reserved.
