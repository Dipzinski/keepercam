from pathlib import Path

import pytest

from keepercam.labels import Shot, load_shots

HEADER = "session,t_shot_s,outcome,action,camera\n"


@pytest.fixture
def label_file(tmp_path):
    def write(text, encoding="utf-8"):
        path = tmp_path / "events.csv"
        path.write_text(text, encoding=encoding)
        return path

    return write


def test_loads_a_shot(label_file):
    path = label_file(HEADER + "s1,12.5,parry,dive_left,phone-behind\n")
    assert load_shots(path) == [Shot("s1", 12.5, "parry", "dive_left", "phone-behind")]


def test_accepts_a_file_saved_by_excel(label_file):
    text = HEADER + "s1,3,goal,set,sideline\n"
    assert len(load_shots(label_file(text, encoding="utf-8-sig"))) == 1


@pytest.mark.parametrize(
    "row, problem",
    [
        (",3,goal,set,sideline", "session is empty"),
        ("s1,1:05,goal,set,sideline", "t_shot_s"),
        ("s1,-3,goal,set,sideline", "t_shot_s"),
        ("s1,nan,goal,set,sideline", "t_shot_s"),
        ("s1,3,saved,set,sideline", "outcome 'saved'"),
        ("s1,3,goal,dive,sideline", "action 'dive'"),
        ("s1,3,goal,set,drone", "camera 'drone'"),
        ("s1", "t_shot_s"),
    ],
)
def test_bad_row_names_the_line_and_the_problem(label_file, row, problem):
    good = "s1,1,catch,set,sideline\n"
    with pytest.raises(ValueError, match=f"line 3: {problem}"):
        load_shots(label_file(HEADER + good + row + "\n"))


def test_missing_column(label_file):
    with pytest.raises(ValueError, match="missing columns.*camera"):
        load_shots(label_file("session,t_shot_s,outcome,action\n"))


def test_published_labels_are_valid():
    load_shots(Path(__file__).parents[1] / "eval/events.csv")
