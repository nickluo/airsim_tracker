import ast
from pathlib import Path

import numpy as np
import pytest


def load_is_box_jump():
    """Extract is_box_jump from the node source without importing the GPU pipeline."""
    source = Path(__file__).parents[1] / "airsim_tracker/airsim_tracker_node.py"
    tree = ast.parse(source.read_text())
    node_class = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "AirSimTrackerNode")
    method = next(item for item in node_class.body if isinstance(item, ast.FunctionDef) and item.name == "is_box_jump")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["is_box_jump"]


def box(cx, cy, w, h):
    """(x, y, w, h) box with its centre at (cx, cy)."""
    return (cx - w / 2, cy - h / 2, w, h)


@pytest.fixture
def is_box_jump():
    return load_is_box_jump()


# (x, y, w, h) pairs logged by the tracker on a close pass (balloon ~600-760 px in the
# image). Every one of them was flagged as a "Box jump" by the fixed 150 px threshold;
# three in a row -> "Persistent jump" -> tracker re-initialised on something else -> lost.
CLOSE_PASS_JUMPS = [
    ((519, 51, 604, 673), (901, 75, 604, 693)),    # centres 384 px apart
    ((727, 238, 728, 685), (713, -4, 763, 647)),   # 261 px
    ((727, 238, 728, 685), (762, 17, 757, 651)),   # 243 px
    ((727, 238, 728, 685), (759, 104, 759, 664)),  # 152 px
]


@pytest.mark.parametrize("prev_box, curr_box", CLOSE_PASS_JUMPS)
def test_jump_smaller_than_the_target_size_is_not_a_jump(is_box_jump, prev_box, curr_box):
    assert not is_box_jump(None, prev_box, curr_box, 150.0, 2.0, 1.0)


def test_fixed_threshold_would_have_flagged_them(is_box_jump):
    # size_ratio=0 keeps the legacy absolute-pixel rule
    for prev_box, curr_box in CLOSE_PASS_JUMPS:
        assert is_box_jump(None, prev_box, curr_box, 150.0, 2.0, 0.0)


def test_small_target_keeps_the_absolute_threshold(is_box_jump):
    # 40 px target: 215 px away is five target sizes off -> jump; 100 px is not
    assert is_box_jump(None, box(120, 120, 40, 40), box(320, 200, 40, 40), 150.0, 2.0, 1.0)
    assert not is_box_jump(None, box(120, 120, 40, 40), box(220, 120, 40, 40), 150.0, 2.0, 1.0)


def test_threshold_is_the_longer_side_of_the_target(is_box_jump):
    prev_box = box(150, 100, 300, 200)   # longer side 300 px
    assert not is_box_jump(None, prev_box, box(400, 100, 300, 200), 150.0, 2.0, 1.0)   # 300 px: not beyond
    assert is_box_jump(None, prev_box, box(461, 100, 300, 200), 150.0, 2.0, 1.0)      # 311 px: beyond


def test_larger_of_the_two_boxes_sets_the_scale(is_box_jump):
    # 350 px between centres: accepted while one box is 400 px (e.g. the other is clipped by the image
    # border), a jump when both are 200 px
    assert not is_box_jump(None, box(200, 200, 400, 400), box(550, 200, 200, 200), 150.0, 2.0, 1.0)
    assert not is_box_jump(None, box(100, 100, 200, 200), box(450, 100, 400, 400), 150.0, 2.0, 1.0)
    assert is_box_jump(None, box(100, 100, 200, 200), box(450, 100, 200, 200), 150.0, 2.0, 1.0)


def test_size_jump_rule_is_unchanged(is_box_jump):
    # centres only 100 px apart, but the box grows 2.5x -> still a jump
    assert is_box_jump(None, box(100, 100, 200, 200), box(200, 100, 500, 500), 150.0, 2.0, 1.0)


def test_size_ratio_parameter_scales_the_exemption(is_box_jump):
    prev_box, curr_box = box(150, 150, 300, 300), box(500, 150, 300, 300)   # 350 px apart
    assert not is_box_jump(None, prev_box, curr_box, 150.0, 2.0, 2.0)
    assert is_box_jump(None, prev_box, curr_box, 150.0, 2.0, 1.0)


def test_missing_box_is_never_a_jump(is_box_jump):
    assert not is_box_jump(None, None, (0, 0, 10, 10), 150.0, 2.0, 1.0)
    assert not is_box_jump(None, (0, 0, 10, 10), None, 150.0, 2.0, 1.0)
