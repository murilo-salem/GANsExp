from pathlib import Path
import itertools
import json

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from milho_experiment.temporal import TemporalRecord
from milho_experiment.pipeline.stage_08_scenarios import strict_gan_regression as strict


def test_local_ssim_is_one_for_identical_multispectral_image():
    rng = np.random.default_rng(7)
    image = rng.random((32, 32, 3)).astype(np.float32)
    mask = np.ones((32, 32), dtype=bool)
    assert strict.ssim_11(image, image, mask) == pytest.approx(1.0, abs=1e-8)


def records():
    return [TemporalRecord(fid, fid // 2 + 1, 0, ("V6", "V8", "V13", "R2"),
                           "R5", (), Path("unused"), float(fid * fid + 1), 1.)
            for fid in range(6)]


class SpyFeatures:
    crossfit = strict.FoldFeatures.crossfit

    def __init__(self):
        self.calls = []
        self.audit = []

    def evaluation(self, train, validation):
        self.calls.append(({r.fid for r in train}, {r.fid for r in validation}))
        self.audit.append({"train_fids": sorted(r.fid for r in train),
                           "evaluation_fids": sorted(r.fid for r in validation)})
        return {r.fid: {"H": np.array([r.fid]), "T": np.array([r.fid + 1.]),
                        "S": np.array([sum(t.fid for t in train)])} for r in validation}


@pytest.mark.parametrize("scenario, multiplier", [("augment_real", 1), ("augment_synthetic", 1), ("augment_hybrid", 2)])
def test_all_gans_exclude_entire_regression_validation_block(scenario, multiplier):
    features = SpyFeatures()
    audit = []
    folds = strict.strict_folds(records(), features, scenario, "Biomassa", audit)
    assert len(folds) == 3 and len(features.calls) == 9
    for index, ((x_train, y_train, x_val, y_val), entry) in enumerate(zip(folds, audit)):
        forbidden = set(entry["validation_fids"])
        allowed = set(entry["regression_train_fids"])
        for gan_train, evaluated in features.calls[index * 3:index * 3 + 3]:
            assert gan_train <= allowed
            assert not gan_train & forbidden
            assert not gan_train & evaluated
        assert len(y_train) == 4 * multiplier
        assert len(y_val) == 2 * multiplier


def test_manual_search_matches_existing_gridsearch_for_identical_features(monkeypatch):
    def searches(seed, n_features, n_samples):
        return (("ridge", make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [.01, 1., 10.]}),)

    monkeypatch.setattr(strict.original, "_model_searches", searches)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(18, 4))
    y = 3 * x[:, 0] + x[:, 1] + rng.normal(size=18)
    groups = np.repeat([1, 2, 3], 6)
    test = rng.normal(size=(6, 4))
    folds = [(x[tr], y[tr], x[va], y[va]) for tr, va in GroupKFold(3).split(x, y, groups)]
    fitted, details = strict.select_regression(x, y, folds, seed=7, n_jobs=1)
    expected, model = strict.original.fit_predict(x, y, groups, test, seed=7, n_jobs=1)
    np.testing.assert_allclose(fitted.predict(test), expected)
    assert details["model"] == model


def test_crossfit_refuses_single_training_block():
    with pytest.raises(ValueError, match="dois blocos"):
        SpyFeatures().crossfit(records()[:2])


def test_upstream_identity_outside_inner_training_is_rejected():
    class BadFeatures(SpyFeatures):
        def evaluation(self, train, validation):
            result = super().evaluation(train, validation)
            self.audit[-1]["train_fids"].append(999)
            return result

    with pytest.raises(AssertionError, match="fora do treino"):
        strict.strict_folds(records(), BadFeatures(), "augment_hybrid", "Biomassa", [])


def test_persisted_audit_distinguishes_old_and_strict_memberships(tmp_path):
    (tmp_path / "features").mkdir()
    (tmp_path / "experiment.json").write_text(json.dumps({"epochs": 2000}))
    for size in (1, 2, 3):
        for blocks in itertools.combinations(range(1, 5), size):
            fids = [fid for fid in range(8) if fid // 2 + 1 in blocks]
            prefix = tmp_path / "features" / ("blocks" + "-".join(map(str, blocks)) + "_s7_e2000")
            prefix.with_suffix(".json").write_text(json.dumps({"train_fids": fids, "train_blocks": blocks}))
            np.savez(prefix.with_suffix(".npz"), fids=np.array([]))
    (tmp_path / "split_audit_augment_hybrid_o4_s7.json").write_text(json.dumps([
        {"regression_train_fids": [2, 3, 4, 5], "validation_fids": [0, 1], "validation_block": 1,
         "gan_sources": [{"cache_key": "blocks2_s7_e2000", "train_fids": [2, 3]},
                         {"cache_key": "blocks3_s7_e2000", "train_fids": [4, 5]},
                         {"cache_key": "blocks2-3_s7_e2000", "train_fids": [2, 3, 4, 5]}]}]))
    (tmp_path / "selection_strict_augment_hybrid_o4_s7.json").write_text(json.dumps(
        {"model": "ridge", "params": {}, "inner_r2": .5}))
    audit, internal = strict.verify_isolation(tmp_path)
    counts = audit.set_index("arm").n_validation_plots_in_upstream_gan_training
    assert counts["legacy"] == 2
    assert counts["strict"] == 0
    assert len(internal) == 1
    bad_path = tmp_path / "features/blocks2_s7_e2000.json"
    bad = json.loads(bad_path.read_text())
    bad["train_fids"].append(0)
    bad_path.write_text(json.dumps(bad))
    with pytest.raises(AssertionError):
        strict.verify_isolation(tmp_path)


@pytest.mark.parametrize("epochs", [200, 2000])
def test_checkpoint_audit_requires_2000_completed_epochs(tmp_path, epochs):
    torch = pytest.importorskip("torch")
    directory = tmp_path / "features"
    directory.mkdir()
    metadata = {"train_fids": [1, 2], "epochs": epochs, "seed": 7, "aux_names": []}
    (directory / "blocks1_s7_e2000.json").write_text(json.dumps(metadata))
    torch.save(metadata, directory / "blocks1_s7_e2000.pth")
    if epochs == 200:
        with pytest.raises(AssertionError, match="2.000 épocas"):
            strict.verify_completed_gans(tmp_path)
    else:
        audit = strict.verify_completed_gans(tmp_path)
        assert audit.epochs.tolist() == [2000]
        assert len(audit.sha256.iloc[0]) == 64


def test_productivity_uses_productivity_labels_in_both_real_and_synthetic_rows():
    cohort = records()
    bundle = SpyFeatures().evaluation([], cohort)
    _, y, _ = strict.training_matrix(cohort, bundle, "augment_hybrid", "Produtividade")
    expected = np.tile([r.productivity for r in cohort], 2)
    np.testing.assert_array_equal(y, expected)
    assert not np.array_equal(y, np.tile([r.biomass for r in cohort], 2))


@pytest.mark.parametrize("changed_key", ["input_sha256", "table_sha256", "epochs", "aux_names"])
def test_reuse_rejects_changed_images_or_gan_configuration(tmp_path, changed_key):
    source = tmp_path / "source"
    source.mkdir()
    identity = {"input_sha256": {"image.npy": "a"}, "table_sha256": "b", "horizon": "R5",
                "aux_names": [], "epochs": 2000, "seeds": [7, 11, 23], "batch_size": 4,
                "target": "Biomassa"}
    (source / "experiment.json").write_text(json.dumps(identity))
    (source / "completion.json").write_text('{}')
    requested = {**identity, "target": "Produtividade", changed_key: "incompatible"}
    with pytest.raises(ValueError, match=changed_key):
        strict.reuse_gan_features(source, tmp_path / "new", requested)
