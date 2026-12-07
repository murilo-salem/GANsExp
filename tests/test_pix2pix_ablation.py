import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_pix2pix_ablation.py"
spec = importlib.util.spec_from_file_location("run_pix2pix_ablation", SCRIPT)
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def _score(path, outer, value):
    path.mkdir(parents=True, exist_ok=True)
    for seed in (7, 11, 23):
        (path / f"selection_strict_augment_hybrid_o{outer}_s{seed}.json").write_text(
            json.dumps({"inner_r2": value}))


def test_staged_selection_uses_only_internal_scores(tmp_path):
    args = SimpleNamespace(out=tmp_path / "variants", baseline_biomass=tmp_path / "baseline",
                           baseline_productivity=tmp_path / "baseline_productivity")
    target, outer = "Biomassa", 4
    _score(args.baseline_biomass, outer, .2)
    _score(ablation.run_path(args.out, "robust", target), outer, .3)
    _score(ablation.run_path(args.out, "hinge", target), outer, .5)
    _score(ablation.run_path(args.out, "lsgan", target), outer, .4)
    multi = ablation.run_path(args.out, "multiscale_hinge", target)
    _score(multi, outer, .6)
    (multi / "completion.json").write_text("{}")
    assert ablation.choose_for_outer(args, target, outer, stage="robust") == "robust"
    assert ablation.choose_for_outer(args, target, outer, stage="loss") == "hinge"
    assert ablation.choose_for_outer(args, target, outer, stage="multiscale") == "multiscale_hinge"


def test_baseline_winner_skips_later_stages(tmp_path):
    args = SimpleNamespace(out=tmp_path / "variants", baseline_biomass=tmp_path / "baseline",
                           baseline_productivity=tmp_path / "baseline_productivity")
    _score(args.baseline_biomass, 2, .5)
    _score(ablation.run_path(args.out, "robust", "Biomassa"), 2, .3)
    assert ablation.choose_for_outer(args, "Biomassa", 2, stage="multiscale") == "baseline"
