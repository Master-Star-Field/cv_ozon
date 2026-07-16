"""Тесты brute-force поиска круглых сечений (sweep_sections.py).

Проверяем на СИНТЕТИЧЕСКИХ телах, что перебор ориентаций находит круг в
сечении у тел вращения под произвольным углом и не находит у коробки.
"""
import numpy as np
import trimesh

from scripts.analysis import sweep_sections as sw


def _analyze(mesh, **kw):
    return sw.analyze(mesh, step_deg=20.0, name="synthetic", **kw)


def test_cylinder_is_round():
    m = trimesh.creation.cylinder(radius=25.0, height=200.0, sections=64)
    res = _analyze(m)
    assert res.is_round
    assert res.category == "D"
    assert res.max_K > 0.9


def test_cylinder_round_when_tilted():
    # тот же цилиндр, повёрнутый так, что ось НЕ совпадает с осями bbox
    m = trimesh.creation.cylinder(radius=25.0, height=200.0, sections=64)
    R = trimesh.transformations.rotation_matrix(np.deg2rad(37), [1, 1, 0])
    m.apply_transform(R)
    res = _analyze(m)
    assert res.is_round, res.max_K
    assert res.category == "D"


def test_box_is_not_round():
    m = trimesh.creation.box(extents=[120.0, 90.0, 60.0])
    res = _analyze(m)
    assert not res.is_round
    assert res.category == "B"


def test_sphere_is_round():
    m = trimesh.creation.icosphere(subdivisions=3, radius=60.0)
    res = _analyze(m)
    assert res.is_round
    assert res.category == "D"


def test_oversize_short_circuits_to_C():
    # негабаритный (>450) круглый цилиндр -> C по приоритету габаритов, без сканирования
    m = trimesh.creation.cylinder(radius=60.0, height=600.0, sections=64)
    res = _analyze(m)
    assert res.category == "C"
    assert res.n_sections == 0  # короткое замыкание: форму не считали
