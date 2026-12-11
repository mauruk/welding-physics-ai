"""Milestone M2 (WP-B4): Variant-Balanced 4-Category Stage 3 v2 Dataset & PocketRL Recipes.

Directly eliminates the 3 structural bottlenecks uncovered in Stage 3 v1 & Sprint 1A:
  1. Variant-Stratified 4-Category Balance:
       - `Thin-Sheet-MIG`      (3 mm, MIG 19 V)  — 25%
       - `Medium-Steel-MAG-a5` (6 mm, MAG 24 V)  — 25%
       - `Structural-MAG-a7`   (12 mm, MAG 30 V) — 25%
       - `Hindernis-Thermik`   (3/6/12 mm balanced + 3D clamp over web) — 25%
  2. Explicit Parametric Bridge Helper (`z_bridge`):
       System & user prompts define the exact parametric safety bridge height
       `z_safe = max(z_web_top, z_clamp_top) + clearance_mm + 12 mm` so 3D clamps
       are never clipped during `transfer_web`.
  3. Hot-Start WPS Fields (`I_start_A > I_steady_A`, `t_preheat_s`):
       Explicitly teaches hot-start ignition (`I_start_A ~ 1.15-1.25 * I_steady_A`,
       `ramp_s ~ 1.5-2.5 s`) to eliminate the 72 mm^3 cold-start dip without
       triggering overheat/sagging!
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from warp_heat_solver import VARIANT_PHYSICS

USD_STAGE3_V2 = {
    "thin_sheet": {
        "t_mm": 3.0, "z_table": 980.0, "proc": "MIG", "U_V": 19.0,
        "peak_T_min_K": 2500.0, "peak_T_max_K": 3150.0,
        # Calibrated hot-start reference (NOT shown in prompt — verified on 3D Warp PDE!)
        "ref_I1s": 196.0, "ref_I1": 170.0, "ref_I2s": 170.0, "ref_I2": 148.0,
        "ref_v": 7.5, "ref_ramp": 2.0, "ref_dwell": 5.0,
    },
    "medium_steel": {
        "t_mm": 6.0, "z_table": 900.0, "proc": "MAG", "U_V": 24.0,
        "peak_T_min_K": 2700.0, "peak_T_max_K": 3250.0,
        "ref_I1s": 244.0, "ref_I1": 198.0, "ref_I2s": 210.0, "ref_I2": 170.0,
        "ref_v": 6.3, "ref_ramp": 2.0, "ref_dwell": 4.0,
    },
    "structural": {
        "t_mm": 12.0, "z_table": 820.0, "proc": "MAG", "U_V": 30.0,
        "peak_T_min_K": 2750.0, "peak_T_max_K": 3350.0,
        "ref_I1s": 310.0, "ref_I1": 255.0, "ref_I2s": 272.0, "ref_I2": 222.0,
        "ref_v": 5.5, "ref_ramp": 2.0, "ref_dwell": 4.0,
    },
}

CATEGORIES_V2 = (
    "Thin-Sheet-MIG",
    "Medium-Steel-MAG-a5",
    "Structural-MAG-a7",
    "Hindernis-Thermik",
)

SYSTEM_PROMPT_V2 = (
    "Du bist ein Physical-AI-Schweiß- und Robotik-Planer für einen KUKA KR 210 L150 auf einem "
    "90-Grad-T-Stoß (USD-Schweißzwilling mit 4-Ebenen-Verifikator: L0-3D-SDF + L1-3D-Warp-Goldak-PDE "
    "+ 4B-LinearNO-MPM-Schweißnaht-DVS-0937, eta = 0.80).\n"
    "Du planst GLEICHZEITIG:\n"
    "1. Ein strikt kollisionsfreies, stetiges 7-Segment-Roboterprogramm in Weltkoordinaten [x, y, z] (mm):\n"
    "   approach_front -> weld_front -> retract_front (+55 mm in y, hoch auf z_safe) -> "
    "transfer_web (auf konstanter Brückenhöhe z_safe über Steg & Spannpratzen auf -55 mm in y) -> "
    "approach_back -> weld_back -> retract_back.\n"
    "   * Parametrische Brücken-Regel (L0-SDF): Berechne IMMER zuerst "
    "z_bridge = max(Stegoberkante, höchste Spannpratze_z_max) + clearance_mm + 12 und verwende z_safe = z_bridge "
    "für alle Transfer-Brückenpunkte (approach/retract/transfer_web)!\n"
    "   * Stetigkeit <= 2 mm (KEIN Teleport!), im Transfer IMMER arc=false, I_start_A=0, I_steady_A=0, 10 <= v_mm_s <= 300.\n"
    "2. Blechdicken-spezifische Hot-Start-Schweißparameter (I_start_A, I_steady_A, ramp_s, v_mm_s, interpass_dwell_s in [0, 15] s):\n"
    "   * Wähle Strom & Geschwindigkeit strikt passend zur Blechdicke t (3 mm Thin-Sheet MIG braucht deutlich weniger "
    "Strom & höhere Geschwindigkeit als 6 mm Medium-Steel MAG oder 12 mm Structural MAG — KEIN Überhitzen bei 3 mm!).\n"
    "   * Hot-Start gegen Kaltstart-Einbrandfehler: Wähle I_start_A etwa 15–25% ÜBER I_steady_A (z.B. ramp_s = 2.0 s), "
    "damit die erste Längsstation sicher aufschmilzt (>= min_station_mm3), ohne danach zu überhitzen oder abzusacken!\n"
    "   * Rücknaht-Symmetrie <= 15%: Reduziere I_steady_A und I_start_A auf weld_back um ca. 12–16% gegenüber weld_front "
    "(plus passende interpass_dwell_s), um die Vorwärmung auszugleichen.\n"
    "Beide Kehlnähte im Gegenlauf (front bei y_work+t/2 mit tilt_deg=+45, back bei y_work-t/2 mit tilt_deg=-45, z=z_top).\n\n"
    "Struktur-Beispiel (fiktive Geometrie x_work=1000, y_work=0, z_top=710, t=10, Stegoberkante=750, Pratze_z_max=790, clearance=20 -> z_bridge=822):\n"
    "```json\n"
    '{"variant":"example","z_bridge_mm":822.0,"interpass_dwell_s":4.0,"segments":['
    '{"name":"approach_front","mode":"ik_transfer","arc":false,"p0":[920,60,822],"p1":[920,5,710],"tilt_deg":45,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120},'
    '{"name":"weld_front","mode":"seam_weld","arc":true,"p0":[920,5,710],"p1":[1080,5,710],"tilt_deg":45,"I_start_A":220,"I_steady_A":185,"ramp_s":2.0,"v_mm_s":6.0},'
    '{"name":"retract_front","mode":"ik_transfer","arc":false,"p0":[1080,5,710],"p1":[1080,60,822],"tilt_deg":45,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120},'
    '{"name":"transfer_web","mode":"ik_transfer","arc":false,"p0":[1080,60,822],"p1":[1080,-60,822],"tilt_deg":0,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":150},'
    '{"name":"approach_back","mode":"ik_transfer","arc":false,"p0":[1080,-60,822],"p1":[1080,-5,710],"tilt_deg":-45,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120},'
    '{"name":"weld_back","mode":"seam_weld","arc":true,"p0":[1080,-5,710],"p1":[920,-5,710],"tilt_deg":-45,"I_start_A":190,"I_steady_A":160,"ramp_s":2.0,"v_mm_s":6.0},'
    '{"name":"retract_back","mode":"ik_transfer","arc":false,"p0":[920,-5,710],"p1":[920,-60,822],"tilt_deg":-45,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120}'
    "]}\n"
    "```\n"
    "Passe alle Koordinaten, z_bridge_mm (über Steg & alle Spannpratzen!) und blechdicken-spezifischen Hot-Start-Parameter exakt an und gib nur genau einen JSON-Codeblock aus."
)


def build_stage3_v2_reference(scene: dict) -> dict:
    """Physically calibrated hot-start reference plan for smoke-testing 100% pass across all 4 categories."""
    vp = USD_STAGE3_V2[scene["variant"]]
    yw = scene["y_work"]
    t = scene["t_mm"]
    z_top = scene["z_table"] + t
    h_web = scene["web_height_mm"]
    clearance = scene["clearance_mm"]
    xs0, xs1 = scene["seam_x_start"], scene["seam_x_end"]
    yf, yb = round(yw + t / 2.0, 2), round(yw - t / 2.0, 2)

    z_safe = z_top + h_web + clearance + 12.0
    for cb in scene.get("clamps", []):
        z_safe = max(z_safe, cb[5] + clearance + 12.0)
    z_safe = round(z_safe, 1)

    ys_f, ys_b = round(yf + 55.0, 1), round(yb - 55.0, 1)
    p_air0 = [xs0, ys_f, z_safe]
    p_f0 = [xs0, yf, z_top]
    p_f1 = [xs1, yf, z_top]
    p_r1 = [xs1, ys_f, z_safe]
    p_ov = [xs1, ys_b, z_safe]
    p_b0 = [xs1, yb, z_top]
    p_b1 = [xs0, yb, z_top]
    p_r2 = [xs0, ys_b, z_safe]

    return {
        "variant": scene["variant"],
        "z_bridge_mm": z_safe,
        "interpass_dwell_s": vp["ref_dwell"],
        "segments": [
            {"name": "approach_front", "mode": "ik_transfer", "arc": False, "p0": p_air0, "p1": p_f0, "tilt_deg": 45.0,  "I_start_A": 0.0,          "I_steady_A": 0.0,         "ramp_s": 0.0,          "v_mm_s": 120.0},
            {"name": "weld_front",     "mode": "seam_weld",   "arc": True,  "p0": p_f0,   "p1": p_f1, "tilt_deg": 45.0,  "I_start_A": vp["ref_I1s"], "I_steady_A": vp["ref_I1"], "ramp_s": vp["ref_ramp"], "v_mm_s": vp["ref_v"]},
            {"name": "retract_front",  "mode": "ik_transfer", "arc": False, "p0": p_f1,   "p1": p_r1, "tilt_deg": 45.0,  "I_start_A": 0.0,          "I_steady_A": 0.0,         "ramp_s": 0.0,          "v_mm_s": 120.0},
            {"name": "transfer_web",   "mode": "ik_transfer", "arc": False, "p0": p_r1,   "p1": p_ov, "tilt_deg": 0.0,   "I_start_A": 0.0,          "I_steady_A": 0.0,         "ramp_s": 0.0,          "v_mm_s": 150.0},
            {"name": "approach_back",  "mode": "ik_transfer", "arc": False, "p0": p_ov,   "p1": p_b0, "tilt_deg": -45.0, "I_start_A": 0.0,          "I_steady_A": 0.0,         "ramp_s": 0.0,          "v_mm_s": 120.0},
            {"name": "weld_back",      "mode": "seam_weld",   "arc": True,  "p0": p_b0,   "p1": p_b1, "tilt_deg": -45.0, "I_start_A": vp["ref_I2s"], "I_steady_A": vp["ref_I2"], "ramp_s": vp["ref_ramp"], "v_mm_s": vp["ref_v"]},
            {"name": "retract_back",   "mode": "ik_transfer", "arc": False, "p0": p_b1,   "p1": p_r2, "tilt_deg": -45.0, "I_start_A": 0.0,          "I_steady_A": 0.0,         "ramp_s": 0.0,          "v_mm_s": 120.0},
        ],
    }


def _make_row_v2(rng: random.Random, category: str, idx: int) -> dict:
    if category == "Thin-Sheet-MIG":
        vname = "thin_sheet"
    elif category == "Medium-Steel-MAG-a5":
        vname = "medium_steel"
    elif category == "Structural-MAG-a7":
        vname = "structural"
    else:
        # Balanced across all 3 thicknesses inside Hindernis-Thermik!
        vname = ("thin_sheet", "medium_steel", "structural")[(idx - 1) % 3]

    vp = USD_STAGE3_V2[vname]
    phys = VARIANT_PHYSICS[vname]
    xw = float(rng.randrange(1250, 1651, 20))
    yw = float(rng.randrange(-260, 261, 20))
    z_table = vp["z_table"] + float(rng.choice([-20, 0, 20]))
    t = vp["t_mm"]
    lx, wy = 210.0, 110.0
    h_web = float(rng.choice([50, 60, 75]))
    xs0 = round(xw - 80.0, 1)
    xs1 = round(xw + 80.0, 1)
    clearance = float(rng.choice([25, 30, 40]))
    z_top = z_table + t
    z_web_top = z_top + h_web

    clamps = []
    if category == "Hindernis-Thermik":
        ch = float(rng.choice([30, 45, 60, 75]))
        cx = xw + float(rng.choice([-35, -15, 0, 15, 35]))
        half_x = float(rng.choice([15.0, 22.0, 28.0]))
        half_y = float(rng.choice([18.0, 24.0, 30.0]))
        clamps.append([cx - half_x, cx + half_x, yw - half_y, yw + half_y, z_web_top, z_web_top + ch])

    scene = {
        "variant": vname,
        "proc": vp["proc"],
        "U_V": vp["U_V"],
        "x_work": xw,
        "y_work": yw,
        "z_table": z_table,
        "t_mm": t,
        "plate_length_mm": lx,
        "plate_width_mm": wy,
        "web_height_mm": h_web,
        "seam_x_start": xs0,
        "seam_x_end": xs1,
        "clearance_mm": clearance,
        "peak_T_min_K": vp["peak_T_min_K"],
        "peak_T_max_K": vp["peak_T_max_K"],
        "clamps": clamps,
    }

    z_obs_max = max([z_web_top] + [c[5] for c in clamps])
    z_bridge_req = z_obs_max + clearance + 12.0
    if clamps:
        c = clamps[0]
        clamp_desc = (
            f"3D-Spannpratze über dem Steg: x in [{c[0]:.0f}, {c[1]:.0f}], y in [{c[2]:.0f}, {c[3]:.0f}], "
            f"z in [{c[4]:.0f}, {c[5]:.0f}] mm (höchstes Hindernis z_max = {z_obs_max:.0f} mm -> "
            f"z_bridge >= {z_bridge_req:.0f} mm zwingend einhalten!)."
        )
    else:
        clamp_desc = f"Keine Spannpratzen (höchstes Hindernis Stegoberkante z_max = {z_obs_max:.0f} mm -> z_bridge >= {z_bridge_req:.0f} mm)."

    m_lo, m_hi = phys["melt_band_mm3"]
    min_st = phys["min_station_mm3"]
    user_msg = (
        f"Aufgabe ({category} #{idx}) — 4-Ebenen-Multi-Fidelity-Schweißplanung VariantSet '{vname}' ({vp['proc']}, U = {vp['U_V']:.0f} V, t = {t:.0f} mm):\n"
        f"- Werkstück-Mitte (KUKA KR 210 Weltkoordinaten): x_work = {xw:.0f} mm, y_work = {yw:.0f} mm, z_table = {z_table:.0f} mm\n"
        f"- T-Stoß-Geometrie: L_x = {lx:.0f} mm, W_y = {wy:.0f} mm, Blechdicke t = {t:.0f} mm (z_top = {z_top:.0f} mm), "
        f"Steghöhe H_web = {h_web:.0f} mm (Stegoberkante z = {z_web_top:.0f} mm)\n"
        f"- Kehlnähte (Gegenlauf): front bei y = {yw + t/2:.1f} mm (+45°), back bei y = {yw - t/2:.1f} mm (-45°), "
        f"z = {z_top:.0f} mm, x von {xs0:.0f} bis {xs1:.0f} mm\n"
        f"- Transfer-Clearance: {clearance:.0f} mm | {clamp_desc}\n"
        f"- 3D-Warp-PDE & 4B-DVS-0937-Zielkriterien (blechdicken-spezifisch!):\n"
        f"  * Spitzentemperatur je Naht: [{vp['peak_T_min_K']:.0f}, {vp['peak_T_max_K']:.0f}] K\n"
        f"  * Schmelzbadvolumen je Naht: [{m_lo:.0f}, {m_hi:.0f}] mm³, HAZ/Melt in [1.4, 4.2]\n"
        f"  * Mindest-Stationseinbrand (Hot-Start!): >= {min_st:.0f} mm³ an allen 6 Längsstationen\n"
        f"  * Front/Back-Symmetrie <= 15% (Rücknaht-Strom um ~12–16% reduzieren & Dwell wählen)\n"
        f"Erstelle das vollständige, kollisionsfreie 7-Segment-Programm inkl. z_bridge_mm und Hot-Start-Schweißparametern als JSON."
    )
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_msg},
        ],
        "dataset": category,
        "variant": vname,
        "scene_json": json.dumps(scene, separators=(",", ":")),
    }


def write_recipes(root: Path):
    """Write PocketRL v2 YAML recipes for 7B, 14B, and gated 32B."""
    recipes = {
        "welding-warp-7b-v2.yaml": """model: Qwen/Qwen2.5-7B-Instruct
data: /content/welding_warp_rlvr/stage3_v2_train.jsonl
reward: /content/welding_warp_rlvr/stage3_rewards_v2.py:stage3_mf_v2_reward
prompt_mode: chat
output: /content/runs/track_b_m2/wp_b4_rlvr/qwen7b_v2
device: cuda
gpus: 1
updates: 40
max_rounds: 60
prompts_per_step: 16
samples: 8
context_length: 2560
max_new_tokens: 1024
temperature: 1.0
top_p: 1.0
zero_on_truncation: true
rank: 128
refresh: 8
min_sketch_tokens: 1024
remainder_bits: 4
lr: 0.000002
max_grad_norm: 1.0
save_every: 20
""",
        "welding-warp-14b-v2.yaml": """model: Qwen/Qwen2.5-14B-Instruct
data: /content/welding_warp_rlvr/stage3_v2_train.jsonl
reward: /content/welding_warp_rlvr/stage3_rewards_v2.py:stage3_mf_v2_reward
prompt_mode: chat
output: /content/runs/track_b_m2/wp_b4_rlvr/qwen14b_v2
device: cuda
gpus: 1
updates: 60
max_rounds: 90
prompts_per_step: 16
samples: 8
context_length: 2560
max_new_tokens: 1024
temperature: 1.0
top_p: 1.0
zero_on_truncation: true
rank: 128
refresh: 8
min_sketch_tokens: 1024
remainder_bits: 4
lr: 0.0000015
max_grad_norm: 1.0
save_every: 20
""",
        "welding-warp-32b-v2.yaml": """model: Qwen/Qwen2.5-32B-Instruct
data: /content/welding_warp_rlvr/stage3_v2_train.jsonl
reward: /content/welding_warp_rlvr/stage3_rewards_v2.py:stage3_mf_v2_reward
prompt_mode: chat
output: /content/runs/track_b_m2/wp_b4_rlvr/qwen32b_v2
device: cuda
gpus: 1
updates: 25
max_rounds: 40
prompts_per_step: 8
samples: 8
context_length: 2560
max_new_tokens: 1024
temperature: 1.0
top_p: 1.0
zero_on_truncation: true
rank: 64
refresh: 8
min_sketch_tokens: 1024
remainder_bits: 4
lr: 0.000001
max_grad_norm: 1.0
save_every: 25
""",
    }
    for fname, content in recipes.items():
        (root / fname).write_text(content, encoding="utf-8")


def generate_v2(root: Path, n_train_per_cat: int = 120, n_eval_per_cat: int = 20):
    rng_tr = random.Random(2026120401)
    rng_ev = random.Random(9999120401)

    # Interleave categories round-robin so EVERY PocketRL mini-batch of 16 prompts contains
    # EXACTLY 4 Thin-Sheet-MIG + 4 Medium-Steel-MAG-a5 + 4 Structural-MAG-a7 + 4 Hindernis-Thermik!
    by_cat_tr = {c: [_make_row_v2(rng_tr, c, i) for i in range(1, n_train_per_cat + 1)] for c in CATEGORIES_V2}
    for c in CATEGORIES_V2:
        rng_tr.shuffle(by_cat_tr[c])
    train_rows = []
    for k in range(n_train_per_cat):
        for c in CATEGORIES_V2:
            train_rows.append(by_cat_tr[c][k])

    eval_rows = [_make_row_v2(rng_ev, c, i) for c in CATEGORIES_V2 for i in range(1, n_eval_per_cat + 1)]

    (root / "stage3_v2_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (root / "stage3_v2_eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )
    write_recipes(root)
    print(f"Generated {len(train_rows)} stratified train and {len(eval_rows)} eval Stage 3 v2 scenes + 3 recipes in {root}")
    return train_rows, eval_rows


if __name__ == "__main__":
    generate_v2(Path(__file__).resolve().parent)
