"""Integration test of the real A/B/C/D experiment entry points on a tiny fixture."""
import csv
import json
from pathlib import Path

import numpy as np

from scripts import build_experiment_results as results
from spherical_blast_pinn.contact_air import cli, experiment_cli as runner, experiments as ex
from spherical_blast_pinn.contact_air.data import save_case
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
    monkeypatch.setattr(runner, "_load_cases", lambda *args, **kw: [case])
    monkeypatch.setattr(results, "FORMAL_LOOPS", 2)
    plans = []
    for gap in (False, True):
        name = "r50_gap" if gap else "r50_controlled"
        config = cli.load_config(ROOT / f"configs/contact_air/experiments/{name}.yaml")
        section = config.values["contact_air"]
        out = tmp_path / name
        section["cases"][0]["cache"] = str(cache)
        section["networks"]["device"] = "cpu"
        for net in ("contact", "air"):
            section["networks"][net].update(width=8, depth=1)
        section["training"].update(loops=2, first_stage_loops=1, validate_every=1,
                                   checkpoint_every=1, log_every=1, lr_decay_loops=2)
        section["sampling"].update(n_pde=8, n_ic=4, n_right=4, n_data=16, n_contact=8)
        section["experiments"].update(output_root=str(out), block_frames=1,
                                      validation_max_points_per_case=64,
                                      test_max_points_per_case=256)
        path = config.save(tmp_path / f"{name}.yaml")
        args = ["--config", str(path)]
        assert cli.main(["build-split", *args]) == 0
        manifest_path = out / "split/split_manifest.npz"
        manifest = ex.load_manifest(manifest_path)
        args += ["--manifest", str(manifest_path)]
        assert cli.main(["check-split", *args]) == 0
        assert cli.main(["plan-experiments", *args]) == 0
        plan_path = out / ("matrix_plan_gap_final.json" if gap else "matrix_plan_final.json")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        assert len(plan["official"]) == (3 if gap else 9)
        plans.append(str(plan_path))
        if gap:
            assert plan["gap_zeta_range"] == [0.45, 0.55]
            zeta = manifest.case_array(case.case_id, "air_test_eval_zeta")
            ids = manifest.case_array(case.case_id, "air_test_eval_rows")
            np.testing.assert_array_equal(
                ids[(zeta >= .45 - 1e-12) & (zeta <= .55 + 1e-12)],
                manifest.case_array(case.case_id, "gap_test_rows"),
            )
        for spec in plan["official"]:
            command = runner._spec_command(plan, spec, max_loops=None, resume=False)
            assert cli.main(command[3:]) == 0
            run = Path(spec["output_dir"])
            assert runner._run_health(run, spec)["complete"]
            for split in (["validation", "test", "gap"] if gap else ["validation", "test"]):
                target = out / "evaluations" / "final_epoch" / split / (spec["experiment_id"] + ".json")
                assert cli.main(["evaluate-split", *args, "--experiment-dir", str(run),
                                 "--split", split, "--output", str(target)]) == 0

    dest = tmp_path / "report"
    assert results.main(["--main-plan", plans[0], "--gap-plan", plans[1],
                         "--output-dir", str(dest)]) == 0
    report = json.loads((dest / "experiment_results.json").read_text(encoding="utf-8"))
    assert len(report["runs"]) == 12
    assert report["relative_gap"]["zeta_range"] == [.45, .55]
    with (dest / "sampling_per_frame.csv").open(encoding="utf-8-sig") as stream:
        counts = list(csv.DictReader(stream))
    assert len(counts) == report["sampling"]["A"]["frames"]
    for row in counts:
        a, b, c, d, removed = (int(row[k]) for k in ("A", "B", "C", "D", "D_removed"))
        assert (b, c) == ((a + 1) // 2, max(1, (a + 5) // 10))
        assert d + removed == a and d > 0
