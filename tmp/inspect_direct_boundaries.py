from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spherical_blast_pinn.contact_air import cli as air_cli  # noqa: E402
from spherical_blast_pinn.contact_air.data import load_case  # noqa: E402
from spherical_blast_pinn.contact_air.models import TimeInput  # noqa: E402


run_dir = ROOT / sys.argv[1]
expanded = yaml.safe_load(
    (run_dir / "expanded_config.yaml").read_text(encoding="utf-8")
)
section = expanded["contact_air"]
contact, _air = air_cli._networks(section)
shock = air_cli._shock_network(section)
payload = torch.load(
    run_dir / "last.pt", map_location="cpu", weights_only=False
)
contact.load_state_dict(payload["contact_net"])
shock.load_state_dict(payload["shock_net"])
case = load_case(
    ROOT / "outputs/fullframes/cache/r50_full.npz", role="train"
)
times = torch.linspace(
    float(case.t0), float(case.t_end), 5000, dtype=torch.float64
).reshape(-1, 1)
r0 = torch.full_like(times, float(case.charge_radius_m))
time_input = TimeInput(
    float(case.t0),
    float(case.time_scale),
    window=float(case.t_end - case.t0),
)
shock_fields = shock(
    times, r0, t0=float(case.t0),
    c_inf=float(np.sqrt(
        case.gamma_air * case.ambient_pressure / case.ambient_density
    )),
    time_input=time_input,
)
from spherical_blast_pinn.contact_air.models import closure_from_precursor  # noqa: E402

closure = closure_from_precursor(case.precursor, like=times)
contact_fields = contact(
    times, r0, shock_fields.radius.detach(),
    shock_fields.speed.detach(), closure,
    time_input=time_input, create_graph=False,
)
gap = (shock_fields.radius - contact_fields.radius).detach().reshape(-1)
print("checkpoint_loop", payload["loop"])
print("min_gap_mm", float(gap.min()) * 1000.0)
index = int(torch.argmin(gap))
print(
    "min_gap_time_s",
    float(times[index]),
    "Rc_mm",
    float(contact_fields.radius[index]) * 1000.0,
    "Rs_mm",
    float(shock_fields.radius[index]) * 1000.0,
)
print("negative_fraction", float((gap <= 0).float().mean()))
print("contact_range_m", float(contact_fields.radius.min()),
      float(contact_fields.radius.max()))
print("shock_range_m", float(shock_fields.radius.min()),
      float(shock_fields.radius.max()))
print("shock_speed_range_m_s",
      float(shock_fields.speed.min()), float(shock_fields.speed.max()))
