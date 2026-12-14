"""Pick the ball in play out of every ball the detector found."""

import math
from dataclasses import dataclass, field

import supervision as sv

# A 22 cm ball moving 3 widths per frame at 60 fps is doing about 40 m/s,
# which is faster than any shot
MAX_JUMP_WIDTHS = 3
MAX_GAP_FRAMES = 10


@dataclass
class BallPath:
    """One ball's centre in each frame it was seen."""

    points: dict[int, tuple[float, float]] = field(default_factory=dict)

    def predict(self, frame: int) -> tuple[float, float]:
        """Guess where the ball is now if it kept moving the way it was."""
        *earlier, last = self.points
        x, y = self.points[last]
        if not earlier:
            return x, y
        old_x, old_y = self.points[earlier[-1]]
        steps = (frame - last) / (last - earlier[-1])
        return x + (x - old_x) * steps, y + (y - old_y) * steps

    def travel(self) -> float:
        """Return how far, in pixels, the ball got from where it was first seen."""
        start, *rest = self.points.values()
        return max((math.dist(start, point) for point in rest), default=0.0)


def link_balls(balls: list[sv.Detections]) -> list[BallPath]:
    """Join the balls found in each frame into paths, closest match first."""
    paths: list[BallPath] = []
    for frame, found in enumerate(balls):
        centers = [((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in found.xyxy]
        reach = [(x2 - x1) * MAX_JUMP_WIDTHS for x1, _, x2, _ in found.xyxy]
        live = [p for p in paths if frame - max(p.points) <= MAX_GAP_FRAMES]

        matches = sorted(
            (math.dist(path.predict(frame), center), p, c)
            for p, path in enumerate(live)
            for c, center in enumerate(centers)
        )
        used_paths, used_centers = set(), set()
        for distance, p, c in matches:
            if p in used_paths or c in used_centers or distance > reach[c]:
                continue
            live[p].points[frame] = centers[c]
            used_paths.add(p)
            used_centers.add(c)

        for c, center in enumerate(centers):
            if c not in used_centers:
                paths.append(BallPath({frame: center}))
    return paths


def ball_in_play(balls: list[sv.Detections]) -> BallPath:
    """Return the ball that travelled furthest. Spare balls just sit there."""
    return max(link_balls(balls), key=BallPath.travel, default=BallPath())
