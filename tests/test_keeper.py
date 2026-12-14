import numpy as np
import supervision as sv

from keepercam.geometry import GoalPlane
from keepercam.keeper import find_keeper

GOAL = GoalPlane([(1000, 100), (1732, 100), (1732, 344), (1000, 344)])
KEEPER = (1300, 160, 1380, 344)
SHOOTER = (200, 100, 400, 600)


def people(*boxes):
    """Confident person detections for these boxes."""
    return sv.Detections(
        xyxy=np.array(boxes, dtype=float).reshape(-1, 4),
        confidence=np.full(len(boxes), 0.9),
        class_id=np.zeros(len(boxes), dtype=int),
    )


def test_picks_the_person_on_the_goal_line():
    keeper = find_keeper([people(SHOOTER, KEEPER)] * 10, GOAL, fps=60)
    assert len(keeper.boxes) >= 8
    assert all(box.tolist() == list(KEEPER) for box in keeper.boxes.values())


def test_no_keeper_when_everyone_is_away_from_goal():
    keeper = find_keeper([people(SHOOTER)] * 10, GOAL, fps=60)
    assert keeper.track_id is None
    assert keeper.boxes == {}


def test_keeps_following_after_the_tracker_changes_id():
    # The landing box doesn't touch the standing one, so it gets a new ID
    landed = (1050, 290, 1200, 344)
    frames = [people(KEEPER)] * 12 + [people(landed)] * 10
    keeper = find_keeper(frames, GOAL, fps=60)
    assert keeper.boxes[5].tolist() == list(KEEPER)
    assert keeper.boxes[21].tolist() == list(landed)


def test_ignores_a_shooter_crossing_in_front_of_the_goal():
    crossing = (1500, 40, 1640, 380)
    keeper = find_keeper([people(crossing)] * 10, GOAL, fps=60)
    assert keeper.boxes == {}
