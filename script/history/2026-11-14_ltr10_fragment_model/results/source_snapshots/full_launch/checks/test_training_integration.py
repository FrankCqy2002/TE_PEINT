"""Runtime limits and the actual sampler's declared weighting contract."""

import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from common import EXPERIMENT, Config
from runtime_budget import BudgetExceeded, CampaignBudget, Deadline
from training_data import BalancedSampler


def test_deadline_stops_with_cleanup_time_remaining():
    with pytest.raises(BudgetExceeded):
        Deadline(time.time() + 30, reserve_seconds=60).check()
    Deadline(time.time() + 120, reserve_seconds=60).check()


def test_campaign_is_shared_and_cannot_restart_budget(tmp_path):
    config = Config(EXPERIMENT / "config/workflow.yaml")
    config.values["paths"]["results"] = str(tmp_path)
    first = CampaignBudget(config).load_or_start()
    second = CampaignBudget(config).load_or_start()
    assert first == second
    assert first["deadline_unix"] - first["start_unix"] == 12 * 3600
    assert first["limits"]["pilot_budget_minutes"] == 30
    assert first["limits"]["pilot_budget_bound"] == "exclusive"
    config.values["decisions"]["compute_budget_wall_hours"] = 13
    with pytest.raises(ValueError, match="Cannot reset"):
        CampaignBudget(config).load_or_start()


def test_length_bucketing_preserves_weighted_sampling():
    weights = np.array([0.1, 0.2, 0.7])
    dataset = SimpleNamespace(
        weights=weights,
        config=SimpleNamespace(values={"train": {"length_bucket_size": 64}}),
        examples=[
            SimpleNamespace(source="A" * n, target="C" * n) for n in [200, 400, 900]
        ],
    )
    sampler = BalancedSampler(dataset, 17)
    counts = Counter(i for _ in range(5000) for i in sampler.draw(4))
    np.testing.assert_allclose(
        [counts[i] / 20000 for i in range(3)], weights, atol=0.015, rtol=0
    )
