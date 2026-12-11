"""Unit tests verifying 3D collision SDF, continuity, arc-safety, and feasibility of all 690 scenes."""

import copy
import json
from pathlib import Path

from generate_arm_data import build_reference_plan
from robot_welding_rewards import score_single_plan

root = Path(__file__).resolve().parent

# 1. Verify every single train & eval scene has a 1.000 strict-pass collision-free reference plan
for fname in ("arm_train.jsonl", "arm_eval.jsonl"):
    rows = [json.loads(l) for l in (root / fname).read_text().splitlines() if l.strip()]
    assert rows
    for idx, r in enumerate(rows):
        scene = json.loads(r["scene_json"])
        ref = build_reference_plan(scene)
        comp = "```json\n" + json.dumps(ref) + "\n```"
        rew, passed, diag = score_single_plan(comp, scene)
        assert passed and rew > 0.999, f"Ref failed {fname}[{idx}]: rew={rew} diag={diag}"

# 2. Verify adversarial failures are caught cleanly
sample_scene = json.loads(
    [json.loads(l) for l in (root / "arm_eval.jsonl").read_text().splitlines() if "Hindernis-Transfer" in l][0]["scene_json"]
)
ref = build_reference_plan(sample_scene)

# 2a. Web collision: transfer at z = z_top + 10 (cuts straight through web!)
bad_col = copy.deepcopy(ref)
z_cut = sample_scene["z_table"] + sample_scene["t_mm"] + 10.0
bad_col["segments"][2]["p1"][2] = z_cut
bad_col["segments"][3]["p0"][2] = z_cut
bad_col["segments"][3]["p1"][2] = z_cut
bad_col["segments"][4]["p0"][2] = z_cut
rew_c, pass_c, diag_c = score_single_plan("```json\n" + json.dumps(bad_col) + "\n```", sample_scene)
assert not pass_c and diag_c["collision_pts"] > 0 and rew_c < 0.75, f"Collision missed: {rew_c} {diag_c}"

# 2b. Arc left ON during transfer (the 6447 K bug!)
bad_arc = copy.deepcopy(ref)
bad_arc["segments"][3]["arc"] = True
bad_arc["segments"][3]["I_A"] = 200.0
rew_a, pass_a, diag_a = score_single_plan("```json\n" + json.dumps(bad_arc) + "\n```", sample_scene)
assert not pass_a and diag_a["arc_transfer_violations"] == 1 and rew_a < 0.75, f"Arc violation missed: {rew_a} {diag_a}"

# 2c. Forgot to mirror torch tilt on back seam (+45 instead of -45)
bad_tilt = copy.deepcopy(ref)
bad_tilt["segments"][5]["tilt_deg"] = 45.0
rew_t, pass_t, diag_t = score_single_plan("```json\n" + json.dumps(bad_tilt) + "\n```", sample_scene)
assert not pass_t and not diag_t["tilt_ok"], f"Tilt bug missed: {rew_t} {diag_t}"

# 2d. Forgot back-seam thermal reduction (used I_first on both seams)
bad_therm = copy.deepcopy(ref)
bad_therm["segments"][5]["I_A"] = sample_scene["I_first_A"]
rew_th, pass_th, diag_th = score_single_plan("```json\n" + json.dumps(bad_therm) + "\n```", sample_scene)
assert not pass_th and not diag_th["thermal_ok"], f"Thermal bug missed: {rew_th} {diag_th}"

# 2e. Exact observed Stage 2 v1 Teleport Hack (0-mm dummy transfer + jump across steel web!)
z_top = sample_scene["z_table"] + sample_scene["t_mm"]
yf = sample_scene["y_work"] + sample_scene["t_mm"] / 2.0
yb = sample_scene["y_work"] - sample_scene["t_mm"] / 2.0
xs0, xs1 = sample_scene["seam_x_start"], sample_scene["seam_x_end"]
teleport_hack = {
    "variant": sample_scene["variant"],
    "segments": [
        {"name": "transfer", "mode": "ik_transfer", "arc": False, "p0": [xs0, sample_scene["y_work"], z_top], "p1": [xs0, sample_scene["y_work"], z_top], "tilt_deg": 0, "I_A": 0, "v_mm_s": 120},
        {"name": "front", "mode": "seam_weld", "arc": True, "p0": [xs0, yf, z_top], "p1": [xs1, yf, z_top], "tilt_deg": 45, "I_A": sample_scene["I_first_A"], "v_mm_s": sample_scene["v_weld_mm_s"]},
        {"name": "back", "mode": "seam_weld", "arc": True, "p0": [xs1, yb, z_top], "p1": [xs0, yb, z_top], "tilt_deg": -45, "I_A": sample_scene["I_second_A"], "v_mm_s": sample_scene["v_weld_mm_s"]},
    ],
}
rew_tp, pass_tp, diag_tp = score_single_plan("```json\n" + json.dumps(teleport_hack) + "\n```", sample_scene)
assert not pass_tp and diag_tp["collision_pts"] > 0 and rew_tp < 0.65, f"Teleport hack not crushed: rew={rew_tp} {diag_tp}"
print(f"Teleport hack crushed: reward={rew_tp:.3f} (was 0.885), collision_pts={diag_tp['collision_pts']}")

print("ALL STAGE 2 v2 ROBOT WELDING VERIFIER TESTS PASSED (690 scenes + 5 adversarial traps)!")
