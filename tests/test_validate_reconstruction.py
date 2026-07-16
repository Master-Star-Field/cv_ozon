import numpy as np

from scripts.benchmarks.reconstruction_quality import f_score


def test_f_score_uses_both_accuracy_and_completeness():
    accuracy = np.array([0.1, 0.2, 5.0, 5.0])
    completeness = np.array([0.1, 5.0, 5.0, 5.0])

    precision, recall, score = f_score(accuracy, completeness, 1.0)

    assert precision == 0.5
    assert recall == 0.25
    assert abs(score - 1.0 / 3.0) < 1e-12
