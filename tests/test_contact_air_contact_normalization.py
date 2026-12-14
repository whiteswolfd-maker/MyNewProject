"""Closed interval constraints with R0 normalization."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spherical_blast_pinn.contact_air.losses import (
    contact_data_loss,
    contact_violation_cells_rmse,
    contact_violation_rmse,
)
from spherical_blast_pinn.contact_air.models import ContactFields
from spherical_blast_pinn.contact_air.sampling import CaseBatch
from spherical_blast_pinn.contact_air.trainer import TrainConfig, TrainingError
from spherical_blast_pinn.contact_air.cli import CommandError, _train_config


def _case(low, up, *, length_scale=0.1, charge_radius_m=0.05):
    return SimpleNamespace(
        contact=SimpleNamespace(
            low=np.asarray(low, dtype=np.float64),
            up=np.asarray(up, dtype=np.float64),
        ),
        length_scale=float(length_scale),
        charge_radius_m=float(charge_radius_m),
    )


def _batch(t_contact, low, up):
    empty = torch.zeros(0, dtype=torch.float64)
    empty_bool = empty.bool()
    return CaseBatch(
        case_id="c", t_pde=empty, zeta_pde=empty, t_ic=empty,
        zeta_ic=empty, t_right=empty, t_data=empty, radius_data=empty,
        rho_data=empty, u_data=empty, p_data=empty,
        valid_rho=empty_bool, valid_u=empty_bool, valid_p=empty_bool,
        t_contact=torch.as_tensor(t_contact, dtype=torch.float64),
        low_contact=torch.as_tensor(low, dtype=torch.float64),
        up_contact=torch.as_tensor(up, dtype=torch.float64),
    )


def _fields(radius):
    values = torch.as_tensor(radius, dtype=torch.float64).reshape(-1, 1)
    zeros = torch.zeros_like(values)
    return ContactFields(
        radius=values, speed=zeros, sigmoid=zeros, raw=zeros,
        pressure=zeros, relative_volume=zeros,
    )


@pytest.mark.parametrize("radius", [1.0, 1.01, 1.05, 1.09, 1.1])
def test_entire_closed_interval_has_zero_loss_and_gradient(radius):
    fields = _fields([radius])
    fields.radius.requires_grad_()
    result = contact_data_loss(fields, _batch([0.0], [1.0], [1.1]), _case([1.0], [1.1]))
    result.total.backward()
    assert result.total.item() == 0.0
    assert fields.radius.grad.item() == 0.0


def test_outside_errors_are_quadratic_on_both_sides_and_averaged_over_all_labels():
    low, up = [1.0] * 4, [1.1, 1.1, 1.1, 1.0]
    fields = _fields([0.9, 1.3, 1.08, 1.05])
    fields.radius.requires_grad_()
    batch = _batch([0., 1., 2., 3.], low, up)
    batch.contact_reference = torch.tensor(low)
    result = contact_data_loss(fields, batch, _case(low, up, charge_radius_m=0.05))
    assert result.total.item() == pytest.approx((4 + 16 + 0 + 1) / 4)
    assert result.parts == {"contact_data": pytest.approx(5.25)}
    result.total.backward()
    assert fields.radius.grad.flatten().tolist() == pytest.approx([-20., 40., 0., 10.])


def test_width_has_no_effect_on_equal_violations():
    low, up = [1.0] * 3, [1., 1.01, 1.1]
    fields = _fields([1.02, 1.03, 1.12])
    batch = _batch([0., 1., 2.], low, up)
    result = contact_data_loss(fields, batch, _case(low, up))
    assert result.total.item() == pytest.approx((0.02 / 0.05)**2)


def test_cell_rmse_matches_the_contact_violation_in_cells():
    case = _case([1.0], [1.001])
    batch = _batch([0.0], [1.0], [1.001])
    fields = _fields([1.002])
    cells, count = contact_violation_cells_rmse(fields, batch, case)
    assert count == 1
    assert cells == pytest.approx(1.0)
    old, old_count = contact_violation_rmse(fields, batch, case)
    assert old_count == 1
    assert old == pytest.approx(0.01)  # 1 mm / R_sep=0.1 m


@pytest.mark.parametrize("key", ["contact_loss_beta", "contact_smooth_l1_delta"])
def test_old_loss_options_fail_explicitly(key):
    with pytest.raises(CommandError, match=key):
        _train_config({"training": {key: 0.1}}, loops=2)


def test_train_config_only_accepts_squared_interval_loss():
    with pytest.raises(TrainingError, match="contact_normalization"):
        TrainConfig(contact_normalization="interval_width")
    with pytest.raises(TrainingError, match="contact_loss_shape"):
        TrainConfig(contact_loss_shape="smooth_l1")
