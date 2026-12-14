import pytest

from keepercam.geometry import GoalPlane, area_around_goal

# A goal filmed from an angle, so the right post looks taller than the left
CORNERS = [(100, 120), (900, 80), (900, 420), (100, 380)]


@pytest.mark.parametrize(
    ("pixel", "metres"),
    [
        ((100, 120), (0, 2.44)),
        ((900, 80), (7.32, 2.44)),
        ((900, 420), (7.32, 0)),
        ((100, 380), (0, 0)),
    ],
)
def test_corners_match_the_real_goal(pixel, metres):
    assert GoalPlane(CORNERS).to_metres(*pixel) == pytest.approx(metres, abs=1e-4)


def test_center_is_where_the_diagonals_cross():
    # Perspective bends distances but keeps straight lines straight, so the goal's
    # center is where the diagonals cross, not halfway between the posts in pixels
    right, up = GoalPlane(CORNERS).to_metres(446.6667, 250)
    assert (right, up) == pytest.approx((3.66, 1.22), abs=1e-3)
    assert GoalPlane(CORNERS).to_metres(500, 250)[0] > 3.9


def test_area_around_goal_is_a_square_centered_on_it():
    corners = [(800, 400), (1200, 400), (1200, 540), (800, 540)]
    assert area_around_goal(corners, 1920, 1080) == (740, 210, 1260, 730)


def test_area_around_goal_stays_in_the_frame():
    corners = [(1500, 800), (1900, 800), (1900, 940), (1500, 940)]
    assert area_around_goal(corners, 1920, 1080) == (1400, 560, 1920, 1080)
