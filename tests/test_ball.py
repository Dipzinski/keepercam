import numpy as np
import supervision as sv

from keepercam.ball import ball_in_play


def balls_at(*centers):
    """Detections for 20 px wide balls at these points."""
    boxes = [(x - 10, y - 10, x + 10, y + 10) for x, y in centers]
    return sv.Detections(xyxy=np.array(boxes, dtype=float).reshape(-1, 4))


def test_picks_the_moving_ball_over_a_spare():
    frames = [balls_at((500, 300), (100 + 30 * i, 200)) for i in range(5)]
    path = ball_in_play(frames)
    assert path.points == {i: (100 + 30 * i, 200) for i in range(5)}


def test_keeps_the_same_ball_after_missing_some_frames():
    # 30 px a frame for 5 frames is further than one jump, so this only works
    # if the path predicts where the ball should be by then
    frames = [balls_at((100 + 30 * i, 200)) for i in range(10)]
    frames[4:8] = [balls_at()] * 4
    assert sorted(ball_in_play(frames).points) == [0, 1, 2, 3, 8, 9]


def test_ignores_a_jump_no_ball_could_make():
    path = ball_in_play([balls_at((100, 200)), balls_at((900, 200))])
    assert len(path.points) == 1


def test_no_balls_gives_an_empty_path():
    assert ball_in_play([balls_at(), balls_at()]).points == {}
