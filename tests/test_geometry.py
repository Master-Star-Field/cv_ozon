"""Юнит-тесты критерия K = r/R на синтетических фигурах."""
import numpy as np
from shapely.geometry import Polygon

from simcv import geometry as g


def _K(points):
    return g.circularity_of_polygon(Polygon(points)).K


def test_circle_K_near_one():
    K = _K(g.regular_polygon(256, radius=1.0))
    assert K > 0.99, K


def test_square_K_is_cos45():
    # квадрат с описанной окружностью R=1: r/R = cos(45°) ≈ 0.707
    K = _K(g.regular_polygon(4, radius=1.0))
    assert abs(K - np.cos(np.pi / 4)) < 0.02, K
    assert K < g.K_THRESHOLD  # квадрат НЕ круглый


def test_hexagon_K_is_cos30():
    K = _K(g.regular_polygon(6, radius=1.0))
    assert abs(K - np.cos(np.pi / 6)) < 0.02, K  # ≈0.866
    assert K > g.K_THRESHOLD  # правильный шестиугольник уже «круглый»


def test_star_not_round():
    K = _K(g.star_polygon(5, r_out=1.0, r_in=0.4))
    assert K < g.K_THRESHOLD, K


def test_squircle_near_threshold():
    # скруглённый квадрат — около границы 0.8
    K = _K(g.squircle(r=1.0, power=4.0, n=400))
    assert 0.75 <= K <= 0.9, K


def test_min_enclosing_circle_of_circle():
    pts = g.regular_polygon(128, radius=2.5)
    _, R = g.min_enclosing_circle(pts)
    assert abs(R - 2.5) < 0.02, R


def test_shared_center_is_strict_lower_bound():
    poly = Polygon(g.squircle(r=1.0, power=4.0, n=400))
    lower, _ = g.shared_center_lower_bound(poly)
    exact = g.circularity_of_polygon(poly)
    assert lower <= exact.K + 0.02


def test_fast_certificates_avoid_raster():
    circle = g.circularity_of_polygon(Polygon(g.regular_polygon(256)))
    square = g.circularity_of_polygon(Polygon(g.regular_polygon(4)))
    assert circle.method == "lower_certificate"
    assert circle.lower_bound > g.K_THRESHOLD
    assert square.method == "upper_certificate"
    assert square.upper_bound <= g.K_THRESHOLD
