"""Read the keeper's body position with a pretrained pose model."""

import numpy as np
import supervision as sv
from rtmlib import RTMPose

POSE_MODEL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip"
)
MIN_SCORE = 0.3


def load_pose_model() -> RTMPose:
    """Load RTMPose, downloading its weights the first time."""
    return RTMPose(POSE_MODEL, model_input_size=(192, 256))


def read_pose(model: RTMPose, frame: np.ndarray, box: np.ndarray) -> sv.KeyPoints:
    """Return the 17 COCO body points of the person in the box."""
    points, scores = model(frame, [box])
    return sv.KeyPoints(
        xy=points.astype(np.float32),
        keypoint_confidence=scores.astype(np.float32),
        visible=scores >= MIN_SCORE,
    )
