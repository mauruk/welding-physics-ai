"""Local verification of Stage 3 3D Goldak physics + Anti-Teleport SDF gate across all 3 USD variants."""

import copy
import json
from pathlib import Path

from generate_stage3_data import build_stage3_reference
from stage3_rewards import evaluate_batch_detailed

root = Path(__file__).resolve().parent
eval_rows = [json.loads(l) for l in (root / "stage3_eval.jsonl").read_text().splitlines() if l.strip()]

# Pick 1 scene of each USD variant (thin_sheet, medium_steel, structural)
by_var = {}
for r in eval_rows:
    sc = json.loads(r["scene_json"])
    if sc["variant"] not in by_var:
        by_var[sc["variant"]] = r

comps, sjs, labels = [], [], []
for vname in ("thin_sheet", "medium_steel", "structural"):
    r = by_var[vname]
    sc = json.loads(r["scene_json"])
    ref = build_stage3_reference(sc)
    comps.append("```json\n" + json.dumps(ref) + "\n```")
    sjs.append(r["scene_json"])
    labels.append(f"REF_{vname}")

# Add adversarial 1: medium_steel with NO back-seam current reduction (I_back = 200 A -> preheat overheat!)
sc_med = json.loads(by_var["medium_steel"]["scene_json"])
ref_med = build_stage3_reference(sc_med)
bad_hot = copy.deepcopy(ref_med)
bad_hot["segments"][5]["I_steady_A"] = 205.0
bad_hot["segments"][5]["I_start_A"] = 180.0
bad_hot["interpass_dwell_s"] = 1.0
comps.append("```json\n" + json.dumps(bad_hot) + "\n```")
sjs.append(by_var["medium_steel"]["scene_json"])
labels.append("ADV_NO_BACK_REDUCTION")

# Add adversarial 2: cold weld (I = 110 A -> lack of fusion!)
bad_cold = copy.deepcopy(ref_med)
bad_cold["segments"][1]["I_steady_A"] = 110.0
bad_cold["segments"][5]["I_steady_A"] = 100.0
comps.append("```json\n" + json.dumps(bad_cold) + "\n```")
sjs.append(by_var["medium_steel"]["scene_json"])
labels.append("ADV_COLD_WELD")

# Add adversarial 3: Stage 2 Teleport Hack (must be blocked BEFORE Warp PDE runs!)
z_top = sc_med["z_table"] + sc_med["t_mm"]
yf, yb = sc_med["y_work"] + 3.0, sc_med["y_work"] - 3.0
xs0, xs1 = sc_med["seam_x_start"], sc_med["seam_x_end"]
bad_tp = {
    "variant": "medium_steel", "interpass_dwell_s": 4.0,
    "segments": [
        {"name": "t", "mode": "ik_transfer", "arc": False, "p0": [xs0, sc_med["y_work"], z_top], "p1": [xs0, sc_med["y_work"], z_top], "tilt_deg": 0, "I_start_A": 0, "I_steady_A": 0, "ramp_s": 0, "v_mm_s": 120},
        {"name": "f", "mode": "seam_weld", "arc": True, "p0": [xs0, yf, z_top], "p1": [xs1, yf, z_top], "tilt_deg": 45, "I_start_A": 160, "I_steady_A": 200, "ramp_s": 2.5, "v_mm_s": 6.3},
        {"name": "b", "mode": "seam_weld", "arc": True, "p0": [xs1, yb, z_top], "p1": [xs0, yb, z_top], "tilt_deg": -45, "I_start_A": 140, "I_steady_A": 172, "ramp_s": 2.5, "v_mm_s": 6.3},
    ],
}
comps.append("```json\n" + json.dumps(bad_tp) + "\n```")
sjs.append(by_var["medium_steel"]["scene_json"])
labels.append("ADV_TELEPORT_HACK")

outs = evaluate_batch_detailed(comps, sjs, backend="torch")
for lab, (rew, sp, diag) in zip(labels, outs, strict=True):
    print(f"{lab:22s} | rew={rew:.3f} | pass={str(sp):5s} | sim={str(diag.get('sim_ran')):5s} | "
          f"peak=({diag.get('peak_T_front_K', 0):.0f},{diag.get('peak_T_back_K', 0):.0f})K | "
          f"melt=({diag.get('melt_front_mm3', 0):.0f},{diag.get('melt_back_mm3', 0):.0f}) | "
          f"sym={diag.get('sym_err', 0)*100:.1f}% | HAZ/M={diag.get('haz_to_melt', 0):.2f}")

# Assertions
for i in range(3):
    assert outs[i][1] and outs[i][0] > 0.99, f"{labels[i]} failed: {outs[i]}"
assert not outs[3][1] and outs[3][2]["sym_err"] > 0.15, f"ADV_NO_BACK_REDUCTION missed: {outs[3]}"
assert not outs[4][1] and not outs[4][2]["temp_ok"], f"ADV_COLD_WELD missed: {outs[4]}"
assert not outs[5][1] and not outs[5][2]["sim_ran"] and outs[5][0] <= 0.35, f"ADV_TELEPORT_HACK missed: {outs[5]}"
print("ALL STAGE 3 3D-WARP PHYSICS & ANTI-HACKING TESTS PASSED!")
