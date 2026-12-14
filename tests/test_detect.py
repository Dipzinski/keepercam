from types import SimpleNamespace

import numpy as np
import pytest
import supervision as sv

from keepercam.detect import find, find_people, read_frame


@pytest.fixture
def red_then_blue(tmp_path):
    """A two-frame video. Frames are BGR, so red is (0, 0, 255)."""
    path = tmp_path / "clip.mp4"
    with sv.VideoSink(str(path), sv.VideoInfo(width=64, height=64, fps=60)) as sink:
        for bgr in [(0, 0, 255), (255, 0, 0)]:
            sink.write_frame(np.full((64, 64, 3), bgr, dtype=np.uint8))
    return path


def test_reads_the_requested_frame(red_then_blue):
    # Compression shifts colors slightly, so check which channel is strongest
    assert read_frame(red_then_blue, 0)[32, 32].argmax() == 2
    assert read_frame(red_then_blue, 1)[32, 32].argmax() == 0


def test_find_sends_rgb_and_keeps_one_class():
    seen = []

    def predict(image, **_):
        seen.append(image)
        return sv.Detections(
            xyxy=np.array([[0, 0, 9, 9], [5, 5, 9, 9]], dtype=float),
            data={"class_name": np.array(["person", "car"])},
        )

    red_bgr = np.full((10, 10, 3), (0, 0, 255), dtype=np.uint8)
    found = find(SimpleNamespace(predict=predict), red_bgr, "person", 0.5)

    assert seen[0][0, 0].tolist() == [255, 0, 0]
    assert found.xyxy.tolist() == [[0, 0, 9, 9]]


def test_people_found_in_an_area_get_full_frame_positions():
    found = sv.Detections(
        xyxy=np.array([[1, 2, 3, 4]], dtype=float),
        data={"class_name": np.array(["person"])},
    )
    model = SimpleNamespace(predict=lambda image, **_: found)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    people = find_people(model, frame, (50, 20, 90, 60))
    assert people.xyxy.tolist() == [[51, 22, 53, 24]]
