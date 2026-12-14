"""Turn pixel positions into metres on the goal, using its known size."""

import cv2
import numpy as np

GOAL_WIDTH_M = 7.32
GOAL_HEIGHT_M = 2.44

Corners = list[tuple[float, float]]


class GoalPlane:
    """Maps pixels to metres from the bottom-left corner of the goal in the image.

    Only points level with the goal mouth come out right. Anything nearer the camera
    looks bigger than it is, so it lands outside the goal.
    """

    def __init__(self, corners: Corners) -> None:
        """Take the inside corners clockwise in the image, starting at the top left."""
        metres = [
            (0, GOAL_HEIGHT_M),
            (GOAL_WIDTH_M, GOAL_HEIGHT_M),
            (GOAL_WIDTH_M, 0),
            (0, 0),
        ]
        self._to_metres = cv2.getPerspectiveTransform(
            np.array(corners, dtype=np.float32), np.array(metres, dtype=np.float32)
        )

    def to_metres(self, x: float, y: float) -> tuple[float, float]:
        """Return how far right of the left post and above the ground a pixel is."""
        point = np.array([[[x, y]]], dtype=np.float64)
        right, up = cv2.perspectiveTransform(point, self._to_metres)[0, 0]
        return float(right), float(up)


def area_around_goal(
    corners: Corners, width: int, height: int
) -> tuple[int, int, int, int]:
    """Return a square around the goal, with about a metre to spare on each side.

    It stays inside a frame of the given size. The result is left, top, right, bottom.
    """
    xs, ys = zip(*corners, strict=True)
    side = round(min((max(xs) - min(xs)) * 1.3, width, height))
    left = round((min(xs) + max(xs) - side) / 2)
    top = round((min(ys) + max(ys) - side) / 2)
    left = min(max(left, 0), width - side)
    top = min(max(top, 0), height - side)
    return left, top, left + side, top + side
