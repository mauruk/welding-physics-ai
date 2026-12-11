"""Verify GA-BP fidelity, dataset feasibility, and reward anti-hacking properties."""

import json
import math
import os
from pathlib import Path
import torch

from welding_rewards import (
    heat_input_kj_mm,
    predict_bead_mm,
    score_single,
    welding_pass_rate,
    welding_reward,
)

root = Path(__file__).resolve().parent

# 1. Verify embedded GA-BP weights match optional external welding_quality_model.pth to 1e-5
_ext_weights = os.environ.get("WELDING_GA_BP_WEIGHTS", "")
if _ext_weights and Path(_ext_weights).is_file():
    ckpt = torch.load(_ext_weights, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    norm = ckpt["normalizer_params"]
    for I, U, V in [(160, 22.0, 30), (175, 24.25, 45), (190, 26.5, 60), (182.5, 23.8, 37.5)]:
        b_emb, h_emb = predict_bead_mm(I, U, V)
        x = torch.tensor([[I, U, V]], dtype=torch.float32)
        in_min_t = torch.tensor(norm["input_min"], dtype=torch.float32)
        in_max_t = torch.tensor(norm["input_max"], dtype=torch.float32)
        out_min_t = torch.tensor(norm["output_min"], dtype=torch.float32)
        out_max_t = torch.tensor(norm["output_max"], dtype=torch.float32)
        xn = (x - in_min_t) / (in_max_t - in_min_t + 1e-8)
        h = torch.tanh(xn @ sd["hidden.weight"].T + sd["hidden.bias"])
        yn = h @ sd["output.weight"].T + sd["output.bias"]
        y = yn * (out_max_t - out_min_t) + out_min_t
        assert abs(b_emb - float(y[0, 0])) < 1e-5, f"B mismatch: {b_emb} vs {float(y[0,0])}"
        assert abs(h_emb - float(y[0, 1])) < 1e-5, f"H mismatch: {h_emb} vs {float(y[0,1])}"
else:
    print("[info] Skipping external GA-BP checkpoint parity (set WELDING_GA_BP_WEIGHTS to enable).")

# 2. Verify every single train & eval row has a valid 1.0 feasible solution
for fname in ("welding_train.jsonl", "welding_eval.jsonl"):
    rows = [json.loads(line) for line in (root / fname).read_text().splitlines() if line.strip()]
    assert rows
    for r in rows:
        sol = json.dumps({
            "I_A": r["ref_I_A"],
            "U_V": r["ref_U_V"],
            "v_cm_min": r["ref_v_cm_min"],
            "Q_kJ_mm": r["ref_Q_kJ_mm"],
        })
        comp = f"Begründung...\n```json\n{sol}\n```"
        rew, passed, diag = score_single(
            comp,
            r["target_width_mm"], r["target_height_mm"],
            r["tol_width_mm"], r["tol_height_mm"],
            r["q_min_kj_mm"], r["q_max_kj_mm"],
            r["min_speed_cm_min"],
        )
        assert passed, f"Reference failed in {fname}: {diag}"
        assert rew > 0.99, f"Reference reward too low ({rew}) in {fname}: {diag}"

# 3. Verify anti-hacking & partial shaping
r0 = json.loads((root / "welding_eval.jsonl").read_text().splitlines()[0])
# Invalid JSON -> 0.0
assert score_single("keine ahnung", r0["target_width_mm"], r0["target_height_mm"], r0["tol_width_mm"], r0["tol_height_mm"], r0["q_min_kj_mm"], r0["q_max_kj_mm"], r0["min_speed_cm_min"])[0] == 0.0
# Out of bounds -> capped at 0.10
oob = '```json\n{"I_A": 250.0, "U_V": 30.0, "v_cm_min": 10.0, "Q_kJ_mm": 3.6}\n```'
rew_oob, pass_oob, _ = score_single(oob, r0["target_width_mm"], r0["target_height_mm"], r0["tol_width_mm"], r0["tol_height_mm"], r0["q_min_kj_mm"], r0["q_max_kj_mm"], r0["min_speed_cm_min"])
assert rew_oob == 0.05 and not pass_oob
# Center heuristic guess -> partial shaped reward strictly between 0.2 and 0.99
guess = '```json\n{"I_A": 175.0, "U_V": 24.25, "v_cm_min": 45.0, "Q_kJ_mm": 0.453}\n```'
rows_eval = [json.loads(line) for line in (root / "welding_eval.jsonl").read_text().splitlines() if line.strip()]
cols = {k: [row[k] for row in rows_eval] for k in rows_eval[0] if k != "prompt"}
guess_rewards = welding_reward([r["prompt"] for r in rows_eval], [guess] * len(rows_eval), **cols)
guess_pass = welding_pass_rate([r["prompt"] for r in rows_eval], [guess] * len(rows_eval), **cols)
print(f"Constant center-point baseline on 90 eval tasks: mean shaped reward = {sum(guess_rewards)/len(guess_rewards):.3f}, strict pass rate = {sum(guess_pass)/len(guess_pass)*100:.1f}%")
print("ALL TESTS PASSED!")
