import numpy as np
from recsys.evaluation.ab_test import bootstrap_ci, compare
from recsys.serving.ab import ABRouter


def test_ab_router_is_deterministic():
    router = ABRouter("exp1")
    assert router.assign(42) == router.assign(42)


def test_ab_router_splits_traffic():
    router = ABRouter("exp1", control_weight=0.5)
    arms = [router.assign(u) for u in range(2000)]
    share = arms.count("control") / len(arms)
    assert 0.4 < share < 0.6


def test_compare_detects_lift():
    rng = np.random.default_rng(0)
    control = rng.normal(0.35, 0.05, 2000)
    treatment = rng.normal(0.41, 0.05, 2000)
    res = compare(control, treatment, "recall@10")
    assert res.treatment_mean > res.control_mean
    assert res.lift_pct > 0
    assert res.significant


def test_bootstrap_ci_brackets_mean():
    rng = np.random.default_rng(1)
    values = rng.normal(0.4, 0.05, 1000)
    lo, hi = bootstrap_ci(values)
    assert lo < values.mean() < hi
