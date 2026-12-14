"""Follow everyone near the goal and work out which one is the goalkeeper."""

from dataclasses import dataclass, field

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from keepercam.geometry import GOAL_HEIGHT_M, GOAL_WIDTH_M, GoalPlane

# How far the keeper's feet can be from the goal mouth, in metres on the goal plane
SIDE_MARGIN_M = 1.0
GROUND_MARGIN_M = 0.5


@dataclass
class Keeper:
    """The keeper's track ID and their box in each frame they were seen."""

    track_id: int | None = None
    boxes: dict[int, np.ndarray] = field(default_factory=dict)


def could_be_keeper(box: np.ndarray, goal: GoalPlane) -> bool:
    """Check that a person stands in the goal mouth and is no taller than the goal.

    A shooter nearer the camera looks bigger than they are, so they fail on height.
    """
    x1, y1, x2, y2 = box
    middle = (x1 + x2) / 2
    right, feet = goal.to_metres(middle, y2)
    _, head = goal.to_metres(middle, y1)
    return (
        -SIDE_MARGIN_M <= right <= GOAL_WIDTH_M + SIDE_MARGIN_M
        and abs(feet) <= GROUND_MARGIN_M
        and head - feet <= GOAL_HEIGHT_M
    )


def find_keeper(people: list[sv.Detections], goal: GoalPlane, fps: float) -> Keeper:
    """Track everyone and return the one in goal.

    The tracker often gives the keeper a new ID when they land after a dive. Only one
    person keeps goal, so every track that stays in the goal mouth is joined up.
    """
    tracker = ByteTrackTracker(frame_rate=fps)
    tracks: dict[int, dict[int, np.ndarray]] = {}
    for frame, found in enumerate(people):
        tracked = tracker.update(found)
        for box, track_id in zip(tracked.xyxy, tracked.tracker_id, strict=True):
            if track_id >= 0:  # -1 means the tracker isn't sure yet
                tracks.setdefault(int(track_id), {})[frame] = box

    in_goal = {
        track_id: boxes
        for track_id, boxes in tracks.items()
        if sum(could_be_keeper(box, goal) for box in boxes.values()) > len(boxes) / 2
    }
    if not in_goal:
        return Keeper()

    # Shortest first, so where two tracks overlap the longest one wins
    joined: dict[int, np.ndarray] = {}
    for track_id in sorted(in_goal, key=lambda t: len(in_goal[t])):
        joined |= in_goal[track_id]
    return Keeper(track_id, joined)
