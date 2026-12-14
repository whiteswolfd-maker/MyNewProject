"""Optional reference metadata is independent of interval supervision."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from spherical_blast_pinn.contact_air.data import load_case, save_case
from spherical_blast_pinn.contact_air.geometry import (
    ContactIntervalTable,
    GeometryError,
)
from spherical_blast_pinn.contact_air.sampling import sample_case_batch
from spherical_blast_pinn.contact_air.testing import synthetic_case_for


def test_contact_table_rejects_reference_outside_the_interval():
    with pytest.raises(GeometryError, match="reference outside"):
        ContactIntervalTable(
            case_id="c", times=np.array([0.0]), low=np.array([1.0]),
            up=np.array([1.001]), valid=np.array([True]),
            reference=np.array([1.002]),
        )


def test_contact_table_accepts_zero_width_reference_at_the_boundary():
    table = ContactIntervalTable(
        case_id="c", times=np.array([0.0, 1.0]), low=np.array([1.0, 1.0]),
        up=np.array([1.0, 1.001]), valid=np.array([True, True]),
        reference=np.array([1.0, 1.0005]),
        reference_source=np.array(["shared_boundary", "mixed_cell_spherical"]),
    )
    assert table.reference is not None
    assert table.as_dict()["reference_source_counts"] == {
        "shared_boundary": 1, "mixed_cell_spherical": 1,
    }


def test_sample_batch_carries_the_reference_and_save_load_roundtrips(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=7, n_radial=800)
    n = case.contact.times.size
    reference = np.array(case.contact.low, copy=True)
    source = np.full(n, "shared_boundary", dtype="<U24")
    case.contact = ContactIntervalTable(
        case_id=case.contact.case_id, times=case.contact.times,
        low=case.contact.low, up=case.contact.up, valid=case.contact.valid,
        reasons=list(case.contact.reasons),
        reference=reference, reference_source=source,
    )
    batch = sample_case_batch(
        case, n_pde=1, n_ic=1, n_right=1, n_data=1, n_contact=3,
        generator=torch.Generator().manual_seed(3),
    )
    assert batch.contact_reference is not None
    assert batch.contact_reference.numel() == batch.t_contact.numel()

    path = save_case(case, tmp_path / "point_cache.npz")
    loaded = load_case(path, role="train")
    assert loaded.contact.reference is not None
    assert np.allclose(loaded.contact.reference, reference)
    assert loaded.contact.reference_source is not None
    assert np.all(loaded.contact.reference_source == "shared_boundary")
