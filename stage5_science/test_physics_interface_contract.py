"""Unit & Integration Test Suite for ``physics_interface_contract.py`` and Verified Welding Seam Fixes.

Tests (0 CU, CPU-only, runnable via ``pytest`` or ``python3 test_physics_interface_contract.py``):
  1. Affine unit conversions (K <-> degC, m <-> mm, Pa <-> MPa <-> GPa, rad <-> deg) & SI-only blindness.
  2. Z3 QF_LRA vs pure-Python exact rational Fourier-Motzkin backend parity across all seams & faults.
  3. Seam (a): ThermoForge [K, m] -> Stage 4D [degC, mm, MPa] + live Stage 4D alpha_th & Kelvin guard tests.
  4. Seam (b): orig96 (analytical_goldak_ellipsoid) vs 1800 MPM (warp_3d_stefan_crop) provenance contract.
  5. Seam (c): Al-2219 solidus/liquidus in K & degC + live audit of WeldingTwins ``material.hpp`` headers.
  6. Seam (d): DVS-0937 exact fillet throat vs ``wp_d3`` isosceles area-proxy contract + live MPM extractor check.
  7. Orthogonal fault-injection control matrix (3 controls pass, 7 faults caught, 0 FP, 0 misses) + no eval().
"""

from __future__ import annotations

import ast
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import multipass_alloy_warp_solver as maws
import physics_interface_contract as pic
import warp_mpm_welding_solver as wmpm
import wp_c3_c4_stage4d_elastoplastic as s4d

WELDING_TWINS_ROOT = Path(os.environ.get("WELDING_TWINS_ROOT", str(Path(__file__).resolve().parent.parent / "external/fem-solver")))


def _available_backends() -> list[str]:
    detected = pic.detect_qflra_backend()
    if detected == "python_fallback":
        return ["python_fallback"]
    return [detected, "python_fallback"]


# ---------------------------------------------------------------------------
# 1. Affine Units, Scale Prefixes & Pure-SI Blindness
# ---------------------------------------------------------------------------
def test_affine_unit_conversions_and_dim_guard():
    assert math.isclose(pic.convert_affine(293.15, pic.UNITS["K"], pic.UNITS["degC"]), 20.0, abs_tol=1e-9)
    assert math.isclose(pic.convert_affine(543.0, pic.UNITS["degC"], pic.UNITS["K"]), 816.15, abs_tol=1e-9)
    assert math.isclose(pic.convert_affine(643.0, pic.UNITS["degC"], pic.UNITS["K"]), 916.15, abs_tol=1e-9)
    assert math.isclose(pic.convert_affine(0.002, pic.UNITS["m"], pic.UNITS["mm"]), 2.0, abs_tol=1e-12)
    assert math.isclose(pic.convert_affine(210.0, pic.UNITS["GPa"], pic.UNITS["MPa"]), 210000.0, abs_tol=1e-6)
    assert math.isclose(pic.convert_affine(355.0, pic.UNITS["MPa"], pic.UNITS["Pa"]), 3.55e8, abs_tol=1e-3)
    assert math.isclose(pic.convert_affine(math.pi / 2.0, pic.UNITS["rad"], pic.UNITS["deg"]), 90.0, abs_tol=1e-9)

    with pytest.raises(ValueError, match="Incompatible SI dimensions"):
        pic.convert_affine(1.0, pic.UNITS["m"], pic.UNITS["K"])


def test_scale_prefix_mixups_pa_mpa_and_rad_deg():
    src_pa = pic.PortSignature("sigma_y", "stress", pic.UNITS["Pa"], "scalar_alloy", "ec3", bounds=(3.55e8, 1.04e9))
    dst_mpa = pic.PortSignature("sigma_y", "stress", pic.UNITS["MPa"], "scalar_alloy", "ec3", bounds=(200.0, 1500.0))
    res_stress = pic.verify_port_connection("pa_to_mpa_raw", src_pa, dst_mpa)
    assert res_stress.gates["si_dimension"].passed  # Pure SI is blind to Pa vs MPa!
    assert not res_stress.gates["affine_scale_unit"].passed
    assert not res_stress.gates["z3_qflra_domain"].passed

    ad_stress = pic.AffineAdapter("Pa_to_MPa", pic.UNITS["Pa"], pic.UNITS["MPa"])
    res_stress_ok = pic.verify_port_connection("pa_to_mpa_adapted", src_pa, dst_mpa, adapter=ad_stress)
    assert res_stress_ok.passed

    src_rad = pic.PortSignature("flange_angle", "angle", pic.UNITS["rad"], "scalar_readout", "fem", bounds=(0.01, 0.08))
    dst_deg = pic.PortSignature("flange_angle", "angle", pic.UNITS["deg"], "scalar_readout", "fem", bounds=(0.5, 5.0))
    res_ang = pic.verify_port_connection("rad_to_deg_raw", src_rad, dst_deg)
    assert res_ang.gates["si_dimension"].passed  # Pure SI is blind to rad vs deg!
    assert not res_ang.gates["affine_scale_unit"].passed
    assert not res_ang.gates["z3_qflra_domain"].passed

    ad_ang = pic.AffineAdapter("rad_to_deg", pic.UNITS["rad"], pic.UNITS["deg"])
    assert pic.verify_port_connection("rad_to_deg_adapted", src_rad, dst_deg, adapter=ad_ang).passed


# ---------------------------------------------------------------------------
# 2. Seam (a): ThermoForge [K, m] -> Stage 4D [degC, mm, MPa] + Live Stage 4D Fix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", _available_backends())
def test_seam_a_thermoforge_to_stage4d(backend: str):
    # Raw unadapted connection fails affine_scale_unit, carrier_provenance, z3_qflra_domain (SI passes!)
    raw = pic.verify_thermoforge_to_stage4d_seam(backend=backend)
    assert not raw.passed
    assert raw.gates["si_dimension"].passed
    assert not raw.gates["affine_scale_unit"].passed
    assert not raw.gates["z3_qflra_domain"].passed

    # Properly adapted connection passes all 5 gates
    temp_ad, len_ad = pic.make_canonical_thermoforge_to_stage4d_adapters()
    ok = pic.verify_thermoforge_to_stage4d_seam(temp_adapter=temp_ad, length_adapter=len_ad, backend=backend)
    assert ok.passed

    # Hardcoded 1.22e-5 across alloys fails constitutive_law
    hardcoded = pic.verify_thermoforge_to_stage4d_seam(
        temp_adapter=temp_ad,
        length_adapter=len_ad,
        alpha_th_by_alloy={"S355": 1.22e-5, "S960QL": 1.22e-5},
        backend=backend,
    )
    assert not hardcoded.passed
    assert hardcoded.failed_gates() == ["constitutive_law"]


def test_live_stage4d_alloy_alpha_th_and_celsius_boundary():
    # Live constants match contract
    assert math.isclose(s4d.MECH_ALLOYS["S355"].alpha_th, 1.25e-5, rel_tol=1e-12)
    assert math.isclose(s4d.MECH_ALLOYS["S960QL"].alpha_th, 1.20e-5, rel_tol=1e-12)
    assert s4d.TEMP_UNIT == "degC"

    dev = torch.device("cpu")
    fem = s4d.Batched3DHex8J2FEM(dev)

    # Identical heat/geometry/yield/E inputs differing ONLY in alloy_id -> alpha_th ratio must be 1.25 / 1.20!
    base_params = {
        "alloy_id": torch.tensor([0.0, 1.0], dtype=torch.float32, device=dev),
        "plate_t_mm": torch.tensor([6.0, 6.0], dtype=torch.float64, device=dev),
        "heat_input_kJ_mm": torch.tensor([1.05, 1.05], dtype=torch.float64, device=dev),
        "n_segments": torch.tensor([1.0, 1.0], dtype=torch.float64, device=dev),
        "backstep_frac": torch.tensor([0.0, 0.0], dtype=torch.float64, device=dev),
        "stagger_frac": torch.tensor([0.0, 0.0], dtype=torch.float64, device=dev),
        "clamp_dist_mm": torch.tensor([36.0, 36.0], dtype=torch.float64, device=dev),
        "clamp_stiffness": torch.tensor([0.4, 0.4], dtype=torch.float64, device=dev),
        # Set yield=0 so eps_pl_mag = alpha_th * (T_peak - 25) cleanly isolates alpha_th!
        "sigma_y_25_MPa": torch.tensor([0.0, 0.0], dtype=torch.float64, device=dev),
        "E_25_MPa": torch.tensor([210000.0, 210000.0], dtype=torch.float64, device=dev),
    }
    e_mask, _ = fem.build_tjoint_geometry(base_params["plate_t_mm"])
    eps_inh, T_peak_C, _ = fem.build_thermal_inherent_strain(e_mask, base_params)

    # Pick an unsaturated active HAZ voxel where 0 < |eps_xx| < 0.85 * 0.016
    exx_0 = eps_inh[0, ..., 0]
    exx_1 = eps_inh[1, ..., 0]
    unsat = (e_mask[0] > 0.5) & (exx_0.abs() > 1e-4) & (exx_0.abs() < 0.010)
    assert bool(unsat.any()), "Expected unsaturated HAZ voxels"
    ratio = (exx_0[unsat] / exx_1[unsat]).mean().item()
    assert math.isclose(ratio, 1.25e-5 / 1.20e-5, rel_tol=1e-6), f"Expected 1.25/1.20 ratio, got {ratio}"

    # Raw Kelvin field from ThermoForge ambient (293.15 K) MUST be rejected by Stage 4D
    T_peak_K = T_peak_C + 273.15
    assert float(T_peak_K.min().item()) >= maws.T_AMB_K
    with pytest.raises(ValueError, match="raw Kelvin"):
        fem.build_thermal_inherent_strain(e_mask, base_params, T_peak_C_override=T_peak_K)
    with pytest.raises(ValueError, match="requires temp_unit='degC'"):
        fem.build_thermal_inherent_strain(e_mask, base_params, temp_unit="K")

    # Explicit kelvin_to_celsius adapter reproduces identical inherent strain
    T_conv = s4d.kelvin_to_celsius(T_peak_K)
    eps_conv, _, _ = fem.build_thermal_inherent_strain(e_mask, base_params, T_peak_C_override=T_conv)
    assert torch.allclose(eps_inh, eps_conv, atol=1e-12)

    # Double-converting an already-degC field is rejected
    with pytest.raises(ValueError, match="double-conversion"):
        s4d.kelvin_to_celsius(T_peak_C)

    # pack_surrogate_inputs rejects raw Kelvin sol
    rng = np.random.default_rng(6301)
    bp = s4d.sample_case_params(2, rng, dev, mode="mixed")
    sol = fem.solve_batch(bp, max_cg_iter=650)
    assert sol["temp_unit"] == "degC"
    x_in, cond = s4d.pack_surrogate_inputs(sol, bp)
    assert x_in.shape == (2, 9, s4d.NX, s4d.NY, s4d.NZ) and cond.shape == (2, 7)

    sol_k = dict(sol)
    sol_k["T_peak_node"] = sol["T_peak_node"] + 273.15
    with pytest.raises(ValueError, match="raw Kelvin"):
        s4d.pack_surrogate_inputs(sol_k, bp)

    # Reference BAM Gleeble / EC3 curve helpers work in degC
    assert math.isclose(s4d.MECH_ALLOYS["S960QL"].eval_E_MPa(600.0), 160000.0, rel_tol=1e-9)
    assert math.isclose(s4d.MECH_ALLOYS["S960QL"].eval_sy_MPa(600.0), 582.0, rel_tol=1e-9)
    assert math.isclose(s4d.MECH_ALLOYS["S355"].eval_sy_MPa(700.0), 82.0, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 3. Seam (b): orig96 (analytical_goldak_ellipsoid) vs 1800 MPM (warp_3d_stefan_crop)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", _available_backends())
def test_seam_b_orig96_vs_mpm1800_provenance(backend: str):
    leak = pic.verify_orig96_vs_mpm1800_seam(
        producer_provenance="analytical_goldak_ellipsoid",
        consumer_provenance="warp_3d_stefan_crop",
        backend=backend,
    )
    assert not leak.passed
    assert leak.gates["si_dimension"].passed
    assert leak.gates["affine_scale_unit"].passed
    assert leak.gates["z3_qflra_domain"].passed
    assert not leak.gates["carrier_provenance"].passed
    assert leak.failed_gates() == ["carrier_provenance"]

    # Same-domain warp_3d_stefan_crop passes
    same = pic.verify_orig96_vs_mpm1800_seam(
        producer_provenance="warp_3d_stefan_crop",
        consumer_provenance="warp_3d_stefan_crop",
        backend=backend,
    )
    assert same.passed

    # Explicit cross-domain evaluation adapter passes intentionally
    eval_ad = pic.AffineAdapter(
        name="orig96_zero_shot_eval_bridge",
        src_unit=pic.UNITS["K"],
        dst_unit=pic.UNITS["K"],
        src_carrier="voxel_crop_12x10x8",
        dst_carrier="voxel_crop_12x10x8",
        src_provenance="analytical_goldak_ellipsoid",
        dst_provenance="warp_3d_stefan_crop",
    )
    bridged = pic.verify_orig96_vs_mpm1800_seam(
        producer_provenance="analytical_goldak_ellipsoid",
        consumer_provenance="warp_3d_stefan_crop",
        adapter=eval_ad,
        backend=backend,
    )
    assert bridged.passed


# ---------------------------------------------------------------------------
# 4. Seam (c): Al-2219 Phase-Change Range (K & degC) + Live C++ material.hpp Audit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", _available_backends())
def test_seam_c_al2219_phase_change_and_live_headers(backend: str):
    # Pre-fix bug: 821 / 857 °C (Kelvin values mislabeled as °C)
    buggy = pic.verify_al2219_phase_change_seam(
        T_solidus=821.0, T_liquidus=857.0, declared_unit=pic.UNITS["degC"], backend=backend
    )
    assert not buggy.passed
    assert not buggy.gates["z3_qflra_domain"].passed

    # Inverted solidus/liquidus caught
    inverted = pic.verify_al2219_phase_change_seam(
        T_solidus=643.0, T_liquidus=543.0, declared_unit=pic.UNITS["degC"], backend=backend
    )
    assert not inverted.passed

    # Valid Al-2219 in degC (543 / 643 °C) and in Kelvin (multipass_alloy_warp_solver.py)
    ok_c = pic.verify_al2219_phase_change_seam(
        T_solidus=543.0, T_liquidus=643.0, declared_unit=pic.UNITS["degC"], backend=backend
    )
    assert ok_c.passed

    al_spec = maws.ALLOYS["Al2219"]
    ok_k = pic.verify_al2219_phase_change_seam(
        T_solidus=al_spec.T_solidus_K,
        T_liquidus=al_spec.T_liquidus_K,
        declared_unit=pic.UNITS["K"],
        source_name="multipass_alloy_warp_solver",
        backend=backend,
    )
    assert ok_k.passed

    # Live audit of WeldingTwins C++ headers (phase3-physics & phase4-advanced)
    for rel in ("phase3-physics/include/material.hpp", "phase4-advanced/include/material.hpp"):
        hdr = WELDING_TWINS_ROOT / rel
        if hdr.exists():
            res_hdr = pic.audit_material_hpp_file(hdr, backend=backend)
            assert res_hdr.passed, f"{hdr} failed Al-2219 contract: {res_hdr.to_dict()}"
            assert math.isclose(float(res_hdr.diagnostics["T_solidus"]), 543.0)
            assert math.isclose(float(res_hdr.diagnostics["T_liquidus"]), 643.0)


# ---------------------------------------------------------------------------
# 5. Seam (d): DVS-0937 Fillet Throat Exact Law vs wp_d3 Area Proxy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", _available_backends())
def test_seam_d_dvs0937_exact_vs_proxy(backend: str):
    # Asymmetric sagging bead: floor=7.0 mm, wall=3.2 mm
    lf, lw = 7.0, 3.2
    exact_a = min(lf, lw) / math.sqrt(2.0)  # 2.2627 mm
    proxy_a = math.sqrt(0.5 * lf * lw)      # 3.3466 mm (+47.9% overestimate!)

    # Exact DVS-0937 passes
    res_exact = pic.verify_dvs0937_throat_seam(
        leg_floor_mm=lf, leg_wall_mm=lw, reported_throat_mm=exact_a, backend=backend
    )
    assert res_exact.passed

    # wp_d3 area proxy rejected by exact DVS-0937 consumer unless allow_proxy=True
    res_proxy_blocked = pic.verify_dvs0937_throat_seam(
        leg_floor_mm=lf,
        leg_wall_mm=lw,
        reported_throat_mm=proxy_a,
        producer_formula_tag="dvs0937_isosceles_area_proxy",
        consumer_formula_tag="dvs0937_min_leg_over_sqrt2",
        allow_proxy=False,
        backend=backend,
    )
    assert not res_proxy_blocked.passed
    assert "carrier_provenance" in res_proxy_blocked.failed_gates()
    assert "z3_qflra_domain" in res_proxy_blocked.failed_gates()
    assert "constitutive_law" in res_proxy_blocked.failed_gates()

    # Explicitly acknowledged proxy passes
    res_proxy_optin = pic.verify_dvs0937_throat_seam(
        leg_floor_mm=lf,
        leg_wall_mm=lw,
        reported_throat_mm=proxy_a,
        producer_formula_tag="dvs0937_isosceles_area_proxy",
        consumer_formula_tag="dvs0937_min_leg_over_sqrt2",
        allow_proxy=True,
        backend=backend,
    )
    assert res_proxy_optin.passed

    # Live integration check with warp_mpm_welding_solver.extract_dvs_bead_metrics
    pts = wmpm._init_fillet_wedge_particles(leg0_mm=5.5, bulge0_mm=0.55, length_mm=20.0, voxel_size_mm=0.5)
    m = wmpm.extract_dvs_bead_metrics(pts, variant="medium_steel", V_peak_mm3=25.0, burn_through_ratio=0.1, voxel_size_mm=0.5)
    res_live = pic.verify_dvs0937_throat_seam(
        leg_floor_mm=m["leg_on_floor_mm"],
        leg_wall_mm=m["leg_on_wall_mm"],
        reported_throat_mm=m["throat_thickness_mm"],
        backend=backend,
    )
    assert res_live.passed


# ---------------------------------------------------------------------------
# 6. Orthogonal Fault-Injection Suite, Backend Parity & Zero eval()/exec() Hygiene
# ---------------------------------------------------------------------------
def test_fault_injection_matrix_and_z3_fallback_parity():
    backends = _available_backends()
    reports = {b: pic.run_fault_injection_suite(backend=b) for b in backends}

    for b, rep in reports.items():
        assert rep["all_controls_ok"], f"Control suite failed on {b}:\n{pic.format_detection_matrix(rep)}"
        assert rep["controls_passed"] == 3 and rep["false_positives"] == 0
        assert rep["faults_caught"] == 7 and rep["missed_faults"] == 0
        assert rep["pure_si_only_faults_caught"] == 0

        by_id = {row["case_id"]: row for row in rep["matrix"]}
        # Verify genuine gate orthogonality
        assert by_id["affine_unit_mismatch"]["failed_gates"] == ["affine_scale_unit", "z3_qflra_domain"]
        assert by_id["scale_mismatch"]["failed_gates"] == ["affine_scale_unit", "z3_qflra_domain"]
        assert by_id["provenance_mismatch"]["failed_gates"] == ["carrier_provenance"]
        assert by_id["alloy_constant_hardcode"]["failed_gates"] == ["constitutive_law"]
        assert by_id["sign_flip"]["failed_gates"] == ["z3_qflra_domain", "constitutive_law"]
        assert by_id["dvs_law_mismatch"]["failed_gates"] == [
            "carrier_provenance",
            "z3_qflra_domain",
            "constitutive_law",
        ]
        assert by_id["al2219_kelvin_as_celsius"]["failed_gates"] == ["z3_qflra_domain", "constitutive_law"]

    # Confirm 100% per-gate agreement between Z3 QF_LRA and pure-Python exact rational FM fallback
    if len(backends) > 1:
        r0 = reports[backends[0]]["matrix"]
        r1 = reports[backends[1]]["matrix"]
        for row0, row1 in zip(r0, r1, strict=True):
            assert row0["case_id"] == row1["case_id"]
            assert row0["gate_status"] == row1["gate_status"], f"Backend mismatch on {row0['case_id']}: {row0} vs {row1}"


def test_no_eval_or_exec_in_contract_module():
    src = (ROOT / "physics_interface_contract.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            forbidden_calls.append(node.func.id)
    assert not forbidden_calls, f"Forbidden dynamic execution calls found: {forbidden_calls}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
