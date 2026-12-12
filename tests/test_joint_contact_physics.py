"""Gradient paths for the joint objective, using synthetic data only."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from spherical_blast_pinn.contact_air import cli
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer, TermPlan, TrainingError, seed_everything,
)


def _joint(tmp_path, mode="full", **overrides):
    path = Path(__file__).resolve().parents[1] / "configs/contact_air/r50_joint.yaml"
    section = cli._section(cli.load_config(path))
    config = cli._train_config(section, loops=2)
    assert config.training_mode == "joint" and config.joint_contact_physics
    config = replace(config, n_pde=8, n_data=16, n_contact=6, n_ic=4, n_right=4)
    seed_everything(11)
    contact, air = cli._networks(section)
    return AlternatingTrainer(
        cases=[synthetic_case_for(0.05, case_id="fixture", n_frames=11, n_radial=1600)],
        contact_net=contact, air_net=air, config=replace(config, **overrides),
        output_dir=tmp_path, term_plan=TermPlan.for_mode(mode),
    )


def _gradient(loss, net):
    gradients = torch.autograd.grad(
        loss, tuple(net.parameters()), allow_unused=True, retain_graph=True
    )
    return torch.cat([g.flatten() for g in gradients if g is not None])


def test_full_joint_shares_one_pde_and_keeps_other_flow_terms_isolated(tmp_path):
    trainer = _joint(tmp_path)
    case, batch = trainer._batches()[0]
    flow, contact = trainer._joint_terms(case, batch, lambda_pde=0.4, lambda_data=0.6)
    baseline, _ = trainer._joint_terms(case, batch, lambda_pde=0, lambda_data=0.6)
    residual = sum(flow.parts[f"pde_{key}_normalised"] for key in ("mass", "momentum", "energy"))
    assert float((flow.total - baseline.total).detach()) == pytest.approx(0.4 * residual)
    assert contact.total.item() == pytest.approx(
        contact.parts["contact_data"] + contact.parts["contact_ic"]
    )
    assert _gradient(baseline.total, trainer.contact_net).count_nonzero() == 0
    for net in (trainer.air_net, trainer.contact_net):
        grad = _gradient(flow.total - baseline.total, net)
        assert torch.isfinite(grad).all() and grad.count_nonzero() > 0


def test_initial_position_is_independent_of_interval_data_and_pde(tmp_path):
    trainer = _joint(tmp_path, "no_pde", contact_data_weight=0.0)
    case, batch = trainer._batches()[0]
    flow, contact = trainer._joint_terms(case, batch, lambda_pde=0.4, lambda_data=0.6)
    assert "pde_points" not in flow.counts
    assert contact.counts["contact_ic"] == 1
    assert contact.total.item() == pytest.approx(contact.parts["contact_ic"])
    grad = _gradient(contact.total, trainer.contact_net)
    assert torch.isfinite(grad).all() and grad.count_nonzero() > 0
    assert all(g is None for g in torch.autograd.grad(
        flow.total, tuple(trainer.contact_net.parameters()), allow_unused=True
    ))


@pytest.mark.parametrize("mode,physics", [("data_only", "full"), ("full", "data_only")])
def test_joint_data_only_has_no_physics(tmp_path, mode, physics):
    record = _joint(tmp_path, mode, physics_terms=physics).step()
    assert not record["shared_pde"]
    assert "contact_ic" not in record["contact_parts"]
    assert "air.pde_points" not in record["counts"]


def test_joint_checkpoint_preserves_objective_and_rejects_mismatch(tmp_path):
    trainer = _joint(tmp_path)
    record = trainer.step()
    assert record["shared_pde"] and record["counts"]["contact.contact_ic"] == 1
    assert record["total_loss"] == pytest.approx(record["air_loss"] + record["contact_loss"])
    path = trainer.save(tmp_path / "joint.pt")
    resumed = _joint(tmp_path)
    resumed.load(path)
    assert resumed.step()["total_loss"] == pytest.approx(trainer.step()["total_loss"])
    old = _joint(tmp_path, joint_contact_physics=False)
    with pytest.raises(TrainingError, match="joint_contact_physics"):
        old.load(path)
    legacy = torch.load(path, weights_only=False)
    del legacy["config"]["joint_contact_physics"]
    torch.save(legacy, path)
    with pytest.raises(TrainingError, match="joint_contact_physics"):
        resumed.load(path)
