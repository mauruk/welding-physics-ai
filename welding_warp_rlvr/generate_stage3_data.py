"""Generate Stage 3 USD T-joint scenes where the 7B LLM must solve BOTH 3D arm guidance AND 3D Warp PDE physics."""

import json
import random
from pathlib import Path

from warp_heat_solver import VARIANT_PHYSICS

USD_STAGE3 = {
    "thin_sheet": {
        "t_mm": 3.0, "z_table": 980.0, "proc": "MIG", "U_V": 19.0,
        "peak_T_min_K": 2500.0, "peak_T_max_K": 3150.0,
        # Reference solution (NOT given in prompt — LLM discovers via 3D Warp feedback!)
        "ref_I1": 175.0, "ref_I2": 152.0, "ref_v": 7.5, "ref_ramp": 2.0, "ref_dwell": 5.0,
    },
    "medium_steel": {
        "t_mm": 6.0, "z_table": 900.0, "proc": "MAG", "U_V": 24.0,
        "peak_T_min_K": 2700.0, "peak_T_max_K": 3250.0,
        "ref_I1": 200.0, "ref_I2": 172.0, "ref_v": 6.3, "ref_ramp": 2.5, "ref_dwell": 4.0,
    },
    "structural": {
        "t_mm": 12.0, "z_table": 820.0, "proc": "MAG", "U_V": 30.0,
        "peak_T_min_K": 2750.0, "peak_T_max_K": 3350.0,
        "ref_I1": 255.0, "ref_I2": 225.0, "ref_v": 5.5, "ref_ramp": 2.5, "ref_dwell": 4.0,
    },
}

SYSTEM_PROMPT = (
    "Du bist ein Physical-AI-Schweiß- und Robotik-Planer für einen KUKA KR 210 L150 auf einem "
    "90-Grad-T-Stoß (USD-Schweißzwilling mit gekoppeltem 3D-Goldak-Wärmesolver, eta = 0.80).\n"
    "Du planst GLEICHZEITIG:\n"
    "1. Ein kollisionsfreies, stetiges 7-Segment-Roboterprogramm in Weltkoordinaten [x, y, z] (mm): "
    "approach_front -> weld_front -> retract_front (schräg seitlich +55 mm in y und hoch auf z_safe) -> "
    "transfer_web (auf konstanter Sicherheitshöhe z_safe über Steg & Spannpratzen auf die Rückseite -55 mm in y) -> "
    "approach_back -> weld_back -> retract_back. "
    "Stetigkeit <= 2 mm (kein Teleport!), im Transfer arc=false, I_start_A=0, I_steady_A=0, 10 <= v_mm_s <= 300, "
    "z_safe >= max(Stegoberkante, höchste Spannpratze) + clearance_mm + 10.\n"
    "2. Die physikalisch optimalen Schweißparameter je Naht (I_start_A, I_steady_A, ramp_s, v_mm_s, interpass_dwell_s in [0, 15] s), "
    "damit der 3D-Wärmesolver für BEIDE Kehlnähte eine Spitzentemperatur im Zielband, ausreichendes Schmelzbadvolumen, "
    "HAZ/Melt-Verhältnis in [1.4, 4.2], saubere Durchschmelzung an allen 6 Längsstationen und symmetrische Front-/Back-Aufschmelzung "
    "(Abweichung <= 15%, also passende thermische Rücknaht-Stromabsenkung gegen Vorwärmung!) erreicht.\n"
    "Beide Kehlnähte im Gegenlauf fahren (front bei y_work+t/2 mit tilt_deg=+45, back bei y_work-t/2 mit tilt_deg=-45, z=z_top).\n\n"
    "Struktur-Beispiel für eine fiktive Geometrie (x_work=1000, y_work=0, z_top=710, t=10, Stegoberkante=750, clearance=20 -> z_safe=780, x=[920..1080]):\n"
    "```json\n"
    '{"variant":"example","interpass_dwell_s":3.0,"segments":['
    '{"name":"approach_front","mode":"ik_transfer","arc":false,"p0":[920,60,780],"p1":[920,5,710],"tilt_deg":45,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120},'
    '{"name":"weld_front","mode":"seam_weld","arc":true,"p0":[920,5,710],"p1":[1080,5,710],"tilt_deg":45,"I_start_A":140,"I_steady_A":180,"ramp_s":2.0,"v_mm_s":6.0},'
    '{"name":"retract_front","mode":"ik_transfer","arc":false,"p0":[1080,5,710],"p1":[1080,60,780],"tilt_deg":45,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120},'
    '{"name":"transfer_web","mode":"ik_transfer","arc":false,"p0":[1080,60,780],"p1":[1080,-60,780],"tilt_deg":0,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":150},'
    '{"name":"approach_back","mode":"ik_transfer","arc":false,"p0":[1080,-60,780],"p1":[1080,-5,710],"tilt_deg":-45,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120},'
    '{"name":"weld_back","mode":"seam_weld","arc":true,"p0":[1080,-5,710],"p1":[920,-5,710],"tilt_deg":-45,"I_start_A":120,"I_steady_A":155,"ramp_s":2.0,"v_mm_s":6.0},'
    '{"name":"retract_back","mode":"ik_transfer","arc":false,"p0":[920,-5,710],"p1":[920,-60,780],"tilt_deg":-45,"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120}'
    "]}\n"
    "```\n"
    "Passe alle Koordinaten, z_safe (über Steg & evtl. Spannpratzen!) und die Schweißparameter exakt an die aktuelle Aufgabe an und gib nur genau einen JSON-Codeblock aus."
)


def build_stage3_reference(scene: dict) -> dict:
    vp = USD_STAGE3[scene["variant"]]
    yw = scene["y_work"]
    t = scene["t_mm"]
    z_top = scene["z_table"] + t
    h_web = scene["web_height_mm"]
    clearance = scene["clearance_mm"]
    xs0, xs1 = scene["seam_x_start"], scene["seam_x_end"]
    yf, yb = round(yw + t / 2.0, 2), round(yw - t / 2.0, 2)

    z_safe = z_top + h_web + clearance + 10.0
    for cb in scene["clamps"]:
        z_safe = max(z_safe, cb[5] + clearance + 10.0)
    z_safe = round(z_safe, 1)

    ys_f, ys_b = round(yf + 55.0, 1), round(yb - 55.0, 1)
    i1, i2 = vp["ref_I1"], vp["ref_I2"]
    i1s, i2s = round(i1 * 0.80, 1), round(i2 * 0.80, 1)
    vw, rmp = vp["ref_v"], vp["ref_ramp"]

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
        "interpass_dwell_s": vp["ref_dwell"],
        "segments": [
            {"name": "approach_front", "mode": "ik_transfer", "arc": False, "p0": p_air0, "p1": p_f0, "tilt_deg": 45.0,  "I_start_A": 0.0, "I_steady_A": 0.0, "ramp_s": 0.0, "v_mm_s": 120.0},
            {"name": "weld_front",     "mode": "seam_weld",   "arc": True,  "p0": p_f0,   "p1": p_f1, "tilt_deg": 45.0,  "I_start_A": i1s, "I_steady_A": i1,  "ramp_s": rmp, "v_mm_s": vw},
            {"name": "retract_front",  "mode": "ik_transfer", "arc": False, "p0": p_f1,   "p1": p_r1, "tilt_deg": 45.0,  "I_start_A": 0.0, "I_steady_A": 0.0, "ramp_s": 0.0, "v_mm_s": 120.0},
            {"name": "transfer_web",   "mode": "ik_transfer", "arc": False, "p0": p_r1,   "p1": p_ov, "tilt_deg": 0.0,   "I_start_A": 0.0, "I_steady_A": 0.0, "ramp_s": 0.0, "v_mm_s": 150.0},
            {"name": "approach_back",  "mode": "ik_transfer", "arc": False, "p0": p_ov,   "p1": p_b0, "tilt_deg": -45.0, "I_start_A": 0.0, "I_steady_A": 0.0, "ramp_s": 0.0, "v_mm_s": 120.0},
            {"name": "weld_back",      "mode": "seam_weld",   "arc": True,  "p0": p_b0,   "p1": p_b1, "tilt_deg": -45.0, "I_start_A": i2s, "I_steady_A": i2,  "ramp_s": rmp, "v_mm_s": vw},
            {"name": "retract_back",   "mode": "ik_transfer", "arc": False, "p0": p_b1,   "p1": p_r2, "tilt_deg": -45.0, "I_start_A": 0.0, "I_steady_A": 0.0, "ramp_s": 0.0, "v_mm_s": 120.0},
        ],
    }


def _make_row(rng: random.Random, category: str, idx: int) -> dict:
    if category == "Thin-Sheet-MIG":
        vname = "thin_sheet"
    elif category == "Medium-Steel-MAG-a5":
        vname = "medium_steel"
    else:
        vname = rng.choice(["medium_steel", "structural"])

    vp = USD_STAGE3[vname]
    phys = VARIANT_PHYSICS[vname]
    xw = float(rng.randrange(1250, 1651, 20))
    yw = float(rng.randrange(-260, 261, 20))
    z_table = vp["z_table"] + float(rng.choice([-20, 0, 20]))
    t = vp["t_mm"]
    lx, wy = 210.0, 110.0
    h_web = float(rng.choice([50, 60, 75]))
    xs0 = round(xw - 80.0, 1)  # 160 mm seam matching 144k-Grid domain
    xs1 = round(xw + 80.0, 1)
    clearance = float(rng.choice([25, 30, 40]))
    z_top = z_table + t

    clamps = []
    if category == "Hindernis-Thermik":
        ch = float(rng.choice([30, 45, 60]))
        cx = xw + float(rng.choice([-25, 0, 25]))
        clamps.append([cx - 15.0, cx + 15.0, yw - 18.0, yw + 18.0, z_top + h_web, z_top + h_web + ch])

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

    clamp_desc = "Keine Spannpratzen über dem Steg."
    if clamps:
        c = clamps[0]
        clamp_desc = f"3D-Spannpratze über dem Steg: x in [{c[0]:.0f}, {c[1]:.0f}], y in [{c[2]:.0f}, {c[3]:.0f}], z in [{c[4]:.0f}, {c[5]:.0f}] mm (sicher überfahren!)."

    m_lo, m_hi = phys["melt_band_mm3"]
    user_msg = (
        f"Aufgabe ({category} #{idx}) — 3D-Physik-Schweißplanung VariantSet '{vname}' ({vp['proc']}, U = {vp['U_V']:.0f} V):\\n"
        f"- Werkstück-Mitte (KUKA KR 210 Weltkoordinaten): x_work = {xw:.0f} mm, y_work = {yw:.0f} mm, z_table = {z_table:.0f} mm\\n"
        f"- T-Stoß-Geometrie: L_x = {lx:.0f} mm, W_y = {wy:.0f} mm, Blechdicke t = {t:.0f} mm (z_top = {z_top:.0f} mm), "
        f"Steghöhe H_web = {h_web:.0f} mm (Stegoberkante z = {z_top + h_web:.0f} mm)\\n"
        f"- Kehlnähte (Gegenlauf): front bei y = {yw + t/2:.1f} mm (+45°), back bei y = {yw - t/2:.1f} mm (-45°), "
        f"z = {z_top:.0f} mm, x von {xs0:.0f} bis {xs1:.0f} mm\\n"
        f"- Transfer-Clearance: {clearance:.0f} mm | {clamp_desc}\\n"
        f"- 3D-Wärmesolver-Zielkriterien (Strom, Start-Rampe, Geschwindigkeit & Abkühlpause selbst wählen!):\\n"
        f"  * Spitzentemperatur auf beiden Nähten: [{vp['peak_T_min_K']:.0f}, {vp['peak_T_max_K']:.0f}] K\\n"
        f"  * Schmelzbadvolumen je Naht: [{m_lo:.0f}, {m_hi:.0f}] mm³, HAZ/Melt in [1.4, 4.2]\\n"
        f"  * Front/Back-Symmetrie <= 15% (Wärmestau auf 2. Naht durch reduzierte Stromstärke / Dwell ausgleichen!)\\n"
        f"Erstelle das vollständige, kollisionsfreie 7-Segment-Programm inkl. Schweißparametern als JSON."
    )
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "dataset": category,
        "scene_json": json.dumps(scene, separators=(",", ":")),
    }


def generate(root: Path, n_train_per_cat: int = 120, n_eval_per_cat: int = 20):
    cats = ("Thin-Sheet-MIG", "Medium-Steel-MAG-a5", "Hindernis-Thermik")
    rng_tr = random.Random(2026120203)
    rng_ev = random.Random(9999120203)

    train_rows = [_make_row(rng_tr, c, i) for c in cats for i in range(1, n_train_per_cat + 1)]
    rng_tr.shuffle(train_rows)
    eval_rows = [_make_row(rng_ev, c, i) for c in cats for i in range(1, n_eval_per_cat + 1)]

    (root / "stage3_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (root / "stage3_eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(train_rows)} train and {len(eval_rows)} eval Stage 3 Warp scenes in {root}")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent)
