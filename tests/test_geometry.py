"""Юнит-тесты критерия K = r/R на синтетических фигурах."""
import numpy as np
import pytest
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


def test_concave_decomposition_preserves_exact_area_and_convexity():
    l_shape = np.array([
        [0.0, 0.0], [3.0, 0.0], [3.0, 1.0],
        [1.0, 1.0], [1.0, 3.0], [0.0, 3.0],
    ])
    parts = g.convex_decomposition_2d(l_shape)
    assert len(parts) >= 2
    assert sum(Polygon(part).area for part in parts) == pytest.approx(
        Polygon(l_shape).area, rel=1e-10, abs=1e-12,
    )
    assert all(Polygon(part).equals(Polygon(part).convex_hull) for part in parts)


def test_decomposition_limit_fails_instead_of_dropping_geometry():
    l_shape = np.array([
        [0.0, 0.0], [3.0, 0.0], [3.0, 1.0],
        [1.0, 1.0], [1.0, 3.0], [0.0, 3.0],
    ])
    with pytest.raises(ValueError, match="точного разбиения"):
        g.convex_decomposition_2d(l_shape, max_pieces=1)


def test_self_intersecting_polygon_is_rejected():
    bow_tie = np.array([
        [0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0],
    ])
    with pytest.raises(ValueError, match="самопересечений"):
        g.convex_decomposition_2d(bow_tie)


def test_mesh_silhouette_unions_triangle_projections_without_convex_fill():
    # Три квадрата образуют ту же невыпуклую L-фигуру; каждый квадрат задан
    # двумя треугольниками, как в реальном STL.
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0],
        [0, 1, 0], [1, 1, 0], [1, 2, 0], [0, 2, 0],
    ], dtype=float)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [8, 9, 10], [8, 10, 11],
    ])
    silhouette = g.silhouette_from_mesh_2d(
        vertices, faces, simplify_tol_m=0.0,
    )
    assert Polygon(silhouette).area == pytest.approx(3.0)
    assert Polygon(silhouette).area < Polygon(silhouette).convex_hull.area
