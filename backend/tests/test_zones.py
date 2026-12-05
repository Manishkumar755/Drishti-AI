import pytest

from cv_engine.events.zones import ZoneTracker, bbox_center, point_in_polygon

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


def test_point_inside_square():
    assert point_in_polygon((5, 5), SQUARE)


def test_point_outside_square():
    assert not point_in_polygon((15, 5), SQUARE)


def test_concave_polygon_notch_is_outside():
    l_shape = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    assert point_in_polygon((2, 2), l_shape)
    assert not point_in_polygon((7, 7), l_shape)


def test_bbox_center():
    assert bbox_center(0, 0, 10, 20) == (5, 10)


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        point_in_polygon((0, 0), [(0, 0), (1, 1)])


def test_tracker_counts_one_entry_and_one_exit():
    t = ZoneTracker(SQUARE, min_frames=1)
    t.update(1, (-5, 5))
    t.update(1, (5, 5))
    t.update(1, (5, 6))
    t.update(1, (15, 5))
    assert t.entries == 1
    assert t.exits == 1


def test_tracker_objects_are_independent():
    t = ZoneTracker(SQUARE, min_frames=1)
    t.update(1, (-5, 5))
    t.update(1, (5, 5))
    t.update(2, (-5, 5))
    t.update(2, (5, 5))
    assert t.entries == 2


def test_first_sighting_inside_is_not_entry():
    t = ZoneTracker(SQUARE, min_frames=1)
    t.update(1, (5, 5))
    assert t.entries == 0


def test_flicker_on_edge_is_not_counted():
    t = ZoneTracker(SQUARE, min_frames=3)
    t.update(1, (5, 5))
    t.update(1, (15, 5))
    t.update(1, (5, 5))
    t.update(1, (15, 5))
    t.update(1, (5, 5))
    assert t.entries == 0
    assert t.exits == 0


def test_exit_without_observed_entry_is_not_counted():
    t = ZoneTracker(SQUARE, min_frames=1)
    t.update(1, (5, 5))
    t.update(1, (15, 5))
    assert t.exits == 0