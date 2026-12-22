import numpy as np
from robustness import allocation_effects, bootstrap_best, comparison_rows, select_control


def test_control_selection_after_aggregation():
    # Columns are proposed minus alternative. One control must serve every domain.
    margins = [np.array([[.4, .1]]), np.array([[0., .4], [0., .4]])]
    assert select_control(margins) == (0, .2)
    assert select_control(margins, equal_groups=True) == (0, .4 / 3)
    assert select_control(margins[:1]) == (1, .1)


def test_bootstrap_retains_pairing_and_reselects():
    # With two groups and opposite advantages the minimum is 0 or 0.5.
    draws = bootstrap_best([np.array([[1., 0.], [0., 1.]])], repeats=100)
    assert set(draws) == {0., .5}


def test_eligibility_and_group_weights():
    values = np.array([[[1.], [0.]], [[0.], [8.]], [[5.], [5.]]])
    mask = np.array([[True, True], [True, False], [False, False]])
    row, = comparison_rows("demo", 20, ["example"], [values], [mask])
    assert row["draws"] == 3 and row["groups"] == 3
    assert row["eligible_groups"] == 2 and row["positive_groups"] == 1
    assert row["min_group"] == 0 and row["max_group"] == .5
    np.testing.assert_allclose(row["gain"], 1 / 3)


def test_difference_of_differences():
    # Changing acquisition improves the residual classifier by more.
    values = allocation_effects(np.array(.7), np.array(.6), np.array(.6), np.array(.4))
    np.testing.assert_allclose(values, [.1, .2, .1, -.1])
