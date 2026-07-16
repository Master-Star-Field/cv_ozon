import numpy as np
from shapely.geometry import Polygon

from simcv.geometry import regular_polygon
from simcv.interval_bnb import search_intervals


def test_accepts_interval_of_circles_without_all_exact_leaves():
    polys = [Polygon(regular_polygon(128, radius=r)) for r in (1, 2, 3, 4)]
    result = search_intervals(polys)
    assert result.passed.all()
    assert result.accepted_intervals >= 1
    assert result.exact_leaves < len(polys)


def test_rejects_interval_of_squares():
    polys = [Polygon(regular_polygon(4, radius=r)) for r in (1, 2, 3, 4)]
    result = search_intervals(polys)
    assert not result.passed.any()
    assert np.all(result.values <= 0.8)
