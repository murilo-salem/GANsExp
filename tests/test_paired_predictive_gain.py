import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from milho_experiment.pipeline.stage_10_analysis.paired_predictive_gain import (
    BASELINE, CANDIDATE, pair_predictions, summarize,
)


def predictions():
    rows = []
    for horizon in ("V13", "R5"):
        for target in ("Biomassa", "Produtividade"):
            for fid in range(24):
                for seed in (7, 11, 23):
                    for scenario, error in ((BASELINE, 2), (CANDIDATE, 1)):
                        rows.append(dict(horizon=horizon, target=target, fid=fid,
                                         outer_block=fid // 6 + 1, seed=seed,
                                         rs_mode="rs_puro", scenario=scenario,
                                         y=float(fid), prediction=float(fid + error)))
    return pd.DataFrame(rows)


def test_contributions_reproduce_r2_gain_and_ignore_target_units():
    paired = pair_predictions(predictions(), "rs_puro")
    contributions, summary, folds = summarize(paired, n_bootstrap=30)
    assert len(contributions) == 96  # Seeds are not independent plots.
    for key, group in contributions.groupby(["horizon", "target"]):
        delta = r2_score(group.y, group[CANDIDATE]) - r2_score(group.y, group[BASELINE])
        assert group.contribution_delta_r2.sum() == pytest.approx(delta)
        assert group.scaled_contribution_delta_r2.mean() == pytest.approx(delta)
        assert group.paired_error_reduction.gt(0).all()
    shifted = paired.copy()
    shifted[["y", BASELINE, CANDIDATE]] = 1000 * shifted[["y", BASELINE, CANDIDATE]] + 500
    changed, other, _ = summarize(shifted, n_bootstrap=30)
    np.testing.assert_allclose(contributions.scaled_contribution_delta_r2,
                               changed.scaled_contribution_delta_r2)
    np.testing.assert_allclose(summary[["delta_r2", "ci95_low", "ci95_high"]],
                               other[["delta_r2", "ci95_low", "ci95_high"]])
    assert len(folds) == 16


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "label", "block"])
def test_invalid_pairing_is_rejected(corruption):
    frame = predictions()
    if corruption == "missing":
        frame = frame.iloc[1:]
    elif corruption == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]])
    elif corruption == "label":
        frame.loc[frame.scenario.eq(CANDIDATE) & frame.fid.eq(0), "y"] = 99
    else:
        frame.loc[0, "outer_block"] = 2
    with pytest.raises(ValueError):
        pair_predictions(frame, "rs_puro")
