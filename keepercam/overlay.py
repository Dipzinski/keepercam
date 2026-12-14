"""Draw the keeper, their skeleton and the ball in play on a clip of one shot."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from rfdetr import RFDETRNano

from keepercam.ball import BallPath, ball_in_play
from keepercam.detect import find_balls, find_people
from keepercam.geometry import GoalPlane, area_around_goal
from keepercam.keeper import Keeper, find_keeper
from keepercam.pose import load_pose_model, read_pose

YELLOW = (0, 220, 255)  # OpenCV colors are BGR
WHITE = (255, 255, 255)
TRAIL_FRAMES = 30


def corner(text: str) -> tuple[float, float]:
    """Read a corner typed as x,y."""
    x, y = text.split(",")
    return float(x), float(y)


def draw_ball(image: np.ndarray, ball: BallPath, frame: int) -> None:
    """Circle the ball and trace where it has just been."""
    trail = [p for f, p in ball.points.items() if frame - TRAIL_FRAMES <= f <= frame]
    if trail:
        line = np.array(trail, dtype=np.int32)
        cv2.polylines(image, [line], False, YELLOW, 2, cv2.LINE_AA)
    if frame in ball.points:
        x, y = ball.points[frame]
        cv2.circle(image, (round(x), round(y)), 18, YELLOW, 2, cv2.LINE_AA)


def draw_keeper(
    image: np.ndarray, keeper: Keeper, frame: int, pose: sv.KeyPoints
) -> None:
    """Draw the keeper's box, track ID and skeleton."""
    x1, y1, x2, y2 = keeper.boxes[frame].astype(int)
    cv2.rectangle(image, (x1, y1), (x2, y2), WHITE, 2)
    label = f"Keeper #{keeper.track_id}"
    cv2.putText(image, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    sv.EdgeAnnotator(thickness=2).annotate(image, pose)
    sv.VertexAnnotator(radius=3).annotate(image, pose)


def main() -> None:
    """Write the overlay video for the clip given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--goal",
        type=corner,
        nargs=4,
        required=True,
        metavar="X,Y",
        help="inside corners of the goal in pixels, clockwise from the top left",
    )
    args = parser.parse_args()

    info = sv.VideoInfo.from_video_path(str(args.video))
    detector = RFDETRNano()
    near_goal = area_around_goal(args.goal, info.width, info.height)
    people, balls = [], []
    for frame in sv.get_video_frames_generator(str(args.video)):
        people.append(find_people(detector, frame, near_goal))
        balls.append(find_balls(detector, frame))
    keeper = find_keeper(people, GoalPlane(args.goal), info.fps)
    ball = ball_in_play(balls)

    out = Path("data/overlays") / f"{args.video.stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    pose_model = load_pose_model()
    with sv.VideoSink(str(out), info, codec="avc1") as sink:
        for i, frame in enumerate(sv.get_video_frames_generator(str(args.video))):
            box = keeper.boxes.get(i)
            image = frame.copy()
            cv2.polylines(image, [np.array(args.goal, np.int32)], True, WHITE, 1)
            if box is not None:
                draw_keeper(image, keeper, i, read_pose(pose_model, frame, box))
            draw_ball(image, ball, i)
            sink.write_frame(image)

    print(f"{len(people)} frames, saved to {out}")
    print(f"keeper in {len(keeper.boxes)}, ball in play in {len(ball.points)}")


if __name__ == "__main__":
    main()
