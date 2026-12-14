"""Find the people and balls in a video frame with a pretrained detector."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from rfdetr import RFDETRNano

# Low on purpose: the tracker can use faint boxes to follow a keeper on the ground
PEOPLE_THRESHOLD = 0.2
BALL_THRESHOLD = 0.3

# The detector shrinks its input to 384 px, which leaves a far-off ball only a few
# pixels wide. Searching smaller crops keeps it big enough to find.
CROP_PX = 640
OVERLAP_PX = 100


def read_frame(video: Path, index: int) -> np.ndarray:
    """Return one frame of a video in OpenCV's BGR order, counting from 0."""
    return next(sv.get_video_frames_generator(str(video), start=index, end=index + 1))


def find(
    model: RFDETRNano, image: np.ndarray, name: str, threshold: float
) -> sv.Detections:
    """Return every object of one class in a BGR image."""
    rgb = image[:, :, ::-1].copy()  # the detector was trained on RGB
    found = model.predict(rgb, threshold=threshold, include_source_image=False)
    return found[found.data["class_name"] == name]


def find_people(
    model: RFDETRNano, frame: np.ndarray, area: tuple[int, int, int, int]
) -> sv.Detections:
    """Find people inside one area, given as left, top, right, bottom."""
    left, top, right, bottom = area
    found = find(model, frame[top:bottom, left:right], "person", PEOPLE_THRESHOLD)
    found.xyxy = found.xyxy + np.array([left, top, left, top])
    return found


def find_balls(model: RFDETRNano, frame: np.ndarray) -> sv.Detections:
    """Find balls by searching overlapping crops of the frame."""
    slicer = sv.InferenceSlicer(
        callback=lambda crop: find(model, crop, "sports ball", BALL_THRESHOLD),
        slice_wh=CROP_PX,
        overlap_wh=OVERLAP_PX,
    )
    return slicer(frame)


def main() -> None:
    """Draw every person and ball in the frame given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    frame = read_frame(args.video, args.frame)
    model = RFDETRNano()
    height, width = frame.shape[:2]
    people = find_people(model, frame, (0, 0, width, height))
    found = sv.Detections.merge([people, find_balls(model, frame)])
    found = found[found.confidence >= args.threshold]

    out = Path("data/detections") / f"{args.video.stem}-frame{args.frame}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sv.BoxAnnotator().annotate(frame.copy(), found))
    print(f"{len(found)} people and balls, saved to {out}")


if __name__ == "__main__":
    main()
