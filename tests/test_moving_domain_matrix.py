"""Integration test of the real A/B/C/D experiment entry points on a tiny fixture."""
from pathlib import Path

import numpy as np

from scripts import build_experiment_results as results
from spherical_blast_pinn.contact_air import cli, experiment_cli as runner, experiment_protocol as ex
from spherical_blast_pinn.contact_air.data import load_case, save_case
from spherical_blast_pinn.contact_air.testing import synthetic_case_for

ROOT = Path(__file__).resolve().parents[1]


def test_twelve_moving_domain_jobs_with_one_common_test_set(tmp_path, monkeypatch):
    case = synthetic_case_for(0.05, case_id="r50_full", n_frames=41, n_radial=1600)
    # Nonconstant synthetic labels exercise train-only Z-score statistics at every budget.
    obs = case.observations
    trend = np.linspace(0.0, 1.0, obs.size)
    obs.density = 1.0 + trend
    obs.velocity = 2.0 + trend
    obs.pressure = 3.0 + trend
    cache = tmp_path / "fixture.npz"
    save_case(case, cache)
    # Only the test harness can supply a synthetic case to the formal CLI.
    restored = load_case(cache)
    assert restored.event_alignment["mode"] == "first_resolved_post_cj_frame"
    monkeypatch.setattr(runner, "_load_cases", lambda *args, **kw: [restored])
    config = cli.load_config(ROOT / "configs/contact_air/experiments/controlled.yaml")
    section = config.values["contact_air"]
    out = tmp_path / "matrix"
    section["cases"][0].update(case_id=case.case_id, cache=str(cache))
    section["experiments"].update(output_root=str(out), block_frames=1,
                                   validation_max_points_per_case=64,
                                   test_max_points_per_case=256)
    section["experiments"]["gap"]["physical_interval_m"] = [0.15, 0.24]
    path = config.save(tmp_path / "controlled.yaml")
    args = ["--config", str(path)]
    assert cli.main(["build-split", *args]) == 0
    manifest_path = out / "split/split_manifest.npz"
    manifest = ex.load_manifest(manifest_path)
    args.extend(["--manifest", str(manifest_path)])
    assert cli.main(["check-split", *args]) == 0
    assert cli.main(["plan-experiments", *args]) == 0
    plan, specs = results._load_plan(out / "matrix_plan_v4.json")
    assert plan["manifest_path"] == str(manifest_path)
    assert len(specs) == 12
    test_rows = manifest.case_array(case.case_id, "air_test_rows")
    assert test_rows.size > 0
    for condition in "ABCD":
        train = ex.training_case(
            restored, manifest, budget=ex.CONDITION_FRACTIONS[condition],
            gap=condition == "D",
        )
        assert train.t0 == case.t0
        assert train.precursor == restored.precursor
        assert not np.intersect1d(train.observations.origin_index, test_rows).size
