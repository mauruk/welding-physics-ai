"""Generate Stage 2 KUKA KR 210 USD T-joint welding & transfer planning datasets."""

import json
import random
from pathlib import Path

# Real USD VariantSet presets from Christoph Maurer's welding-twin.html & newton_warp artifacts
USD_VARIANTS = {
    "thin_sheet": {
        "t_mm": 3.0, "leg_mm": 3.5, "z_table": 980.0, "proc": "MIG",
        "I_first_A": 130.0, "U_V": 19.0, "v_weld_mm_s": 9.2,  # 55 cm/min
    },
    "medium_steel": {
        "t_mm": 6.0, "leg_mm": 5.0, "z_table": 900.0, "proc": "MAG",
        "I_first_A": 200.0, "U_V": 24.0, "v_weld_mm_s": 6.3,  # 37.8 cm/min (a5 MAG ref)
    },
    "structural": {
        "t_mm": 12.0, "leg_mm": 8.0, "z_table": 820.0, "proc": "MAG",
        "I_first_A": 290.0, "U_V": 30.0, "v_weld_mm_s": 5.3,  # 32 cm/min
    },
}

SYSTEM_PROMPT = (
    "Du bist ein Robotik- & Schweißplanungs-Assistent für einen KUKA KR 210 L150 auf einem "
    "90-Grad-T-Stoß (USD-Schweißzwilling). Du erzeugst ein kollisionsfreies, stetiges "
    "Hybrid-Bewegungsprogramm (ik_transfer mit Brenner AUS + seam_weld mit Brenner AN) in Weltkoordinaten [x, y, z] in mm.\n"
    "Verbindliche Regeln:\n"
    "1. Arbeitsraum KUKA KR 210: 600 <= sqrt(x^2 + y^2) <= 2700 mm, z >= z_table.\n"
    "2. Stetigkeit: Jedes Segment beginnt exakt am Endpunkt p1 des vorherigen Segments (Abstand <= 2 mm).\n"
    "3. Sicherheit im Transfer (mode='ik_transfer'): arc=false, I_A=0, 10 <= v_mm_s <= 300. "
    "Beim Überqueren des Stegblechs (y-Vorzeichenwechsel über y_work) muss z >= z_top + H_web + clearance_mm "
    "(und über ggf. genannten Spannpratzen + clearance_mm) liegen. Keine Kollision mit Grundplatte, Stegblech oder Spannpratzen (Düsenradius 8 mm)!\n"
    "4. Kehlnähte (mode='seam_weld', arc=true): Beide Nähte exakt abfahren: front bei y = y_work + t/2 (tilt_deg = +45), "
    "back bei y = y_work - t/2 (tilt_deg = -45), jeweils auf z = z_top = z_table + t von x_start bis x_end.\n"
    "5. Thermik & Verzug: 1. Naht mit I_first_A, 2. Naht mit vorgegebener Rücknaht-Absenkung I_second_A; "
    "bei gefordertem Gegenlauf verläuft die 2. Naht entgegengesetzt zur 1. Naht (z. B. x_start->x_end, dann x_end->x_start).\n"
    "Antworte direkt und kompakt mit genau einem JSON-Codeblock im Schema:\n"
    '```json\n{"variant":"...","segments":[{"name":"...","mode":"ik_transfer|seam_weld","arc":false,"p0":[x,y,z],"p1":[x,y,z],"tilt_deg":45,"I_A":0,"v_mm_s":120}]}\n```'
)


def build_reference_plan(scene: dict) -> dict:
    """Construct a guaranteed-feasible 7-segment reference plan for verification."""
    xw = scene["x_work"]
    yw = scene["y_work"]
    z_top = scene["z_table"] + scene["t_mm"]
    t = scene["t_mm"]
    h_web = scene["web_height_mm"]
    clearance = scene["clearance_mm"]
    xs0, xs1 = scene["seam_x_start"], scene["seam_x_end"]
    y_front = yw + t / 2.0
    y_back = yw - t / 2.0

    # Safe z height clearing web AND any clamps over the transfer corridor
    z_safe = z_top + h_web + clearance + 10.0
    for cb in scene["clamps"]:
        z_safe = max(z_safe, cb[5] + clearance + 10.0)
    z_safe = round(z_safe, 1)

    y_standoff_f = round(y_front + 55.0, 1)
    y_standoff_b = round(y_back - 55.0, 1)
    v_w = scene["v_weld_mm_s"]

    # Seam 1: front xs0 -> xs1, Seam 2: back xs1 -> xs0 (opposite direction for anti-distortion!)
    p_start_air = [xs0, y_standoff_f, z_safe]
    p_f0 = [xs0, round(y_front, 2), round(z_top, 2)]
    p_f1 = [xs1, round(y_front, 2), round(z_top, 2)]
    p_ret1 = [xs1, y_standoff_f, z_safe]
    p_over = [xs1, y_standoff_b, z_safe]
    p_b0 = [xs1, round(y_back, 2), round(z_top, 2)]
    p_b1 = [xs0, round(y_back, 2), round(z_top, 2)]
    p_ret2 = [xs0, y_standoff_b, z_safe]

    return {
        "variant": scene["variant"],
        "segments": [
            {"name": "approach_front", "mode": "ik_transfer", "arc": False, "p0": p_start_air, "p1": p_f0, "tilt_deg": 45.0, "I_A": 0.0, "v_mm_s": 120.0},
            {"name": "weld_front",     "mode": "seam_weld",   "arc": True,  "p0": p_f0,        "p1": p_f1, "tilt_deg": 45.0, "I_A": scene["I_first_A"], "v_mm_s": v_w},
            {"name": "retract_front",  "mode": "ik_transfer", "arc": False, "p0": p_f1,        "p1": p_ret1, "tilt_deg": 45.0, "I_A": 0.0, "v_mm_s": 120.0},
            {"name": "transfer_web",   "mode": "ik_transfer", "arc": False, "p0": p_ret1,      "p1": p_over, "tilt_deg": 0.0,  "I_A": 0.0, "v_mm_s": 150.0},
            {"name": "approach_back",  "mode": "ik_transfer", "arc": False, "p0": p_over,      "p1": p_b0, "tilt_deg": -45.0, "I_A": 0.0, "v_mm_s": 120.0},
            {"name": "weld_back",      "mode": "seam_weld",   "arc": True,  "p0": p_b0,        "p1": p_b1, "tilt_deg": -45.0, "I_A": scene["I_second_A"], "v_mm_s": v_w},
            {"name": "retract_back",   "mode": "ik_transfer", "arc": False, "p0": p_b1,        "p1": p_ret2, "tilt_deg": -45.0, "I_A": 0.0, "v_mm_s": 120.0},
        ],
    }


def _make_scene(rng: random.Random, category: str, idx: int) -> dict:
    vname = rng.choice(list(USD_VARIANTS.keys()))
    vp = USD_VARIANTS[vname]
    xw = float(rng.randrange(1200, 1701, 20))
    yw = float(rng.randrange(-300, 301, 20))
    z_table = vp["z_table"] + float(rng.choice([-20, 0, 20]))
    t = vp["t_mm"]
    lx = float(rng.choice([180, 200, 210, 240]))
    wy = float(rng.choice([100, 110, 120]))
    h_web = float(rng.choice([50, 60, 80, 100]))
    margin_x = float(rng.choice([15, 20]))
    xs0 = round(xw - lx / 2.0 + margin_x, 1)
    xs1 = round(xw + lx / 2.0 - margin_x, 1)
    clearance = float(rng.choice([25, 30, 40]))
    red_pct = rng.choice([10, 15, 20]) if category == "Thermik-Gegenlauf" else 15
    i_first = vp["I_first_A"]
    i_second = round(i_first * (1.0 - red_pct / 100.0), 1)
    z_top = z_table + t

    clamps = []
    if category == "Hindernis-Transfer":
        # Add a tall top clamping bridge across the center of the web plate (must clear above clamp!)
        clamp_h = float(rng.choice([30, 45, 60]))
        cx = xw + float(rng.choice([-30, 0, 30]))
        clamps.append([
            cx - 15.0, cx + 15.0,
            yw - 20.0, yw + 20.0,
            z_top + h_web, z_top + h_web + clamp_h,
        ])
        # Optionally add a second end-clamp on the side away from the seam ends
        if rng.random() < 0.5:
            # Second clamping bridge on the opposite side of center along the web
            c2x = xw + (35.0 if cx <= xw else -35.0)
            clamps.append([
                c2x - 15.0, c2x + 15.0,
                yw - 15.0, yw + 15.0,
                z_top + h_web, z_top + h_web + float(rng.choice([25, 45, 65])),
            ])

    scene = {
        "variant": vname,
        "proc": vp["proc"],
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
        "I_first_A": i_first,
        "I_second_A": i_second,
        "back_reduction_pct": red_pct,
        "v_weld_mm_s": vp["v_weld_mm_s"],
        "require_opposite_direction": True,
        "clamps": clamps,
    }

    clamp_desc = "Keine zusätzlichen Spannpratzen über dem Steg."
    if clamps:
        lines = [
            f"  - Spannpratze {k+1}: x in [{c[0]:.0f}, {c[1]:.0f}], y in [{c[2]:.0f}, {c[3]:.0f}], z in [{c[4]:.0f}, {c[5]:.0f}] mm"
            for k, c in enumerate(clamps)
        ]
        clamp_desc = "Zusätzliche 3D-Spannpratzen (strikt kollisionsfrei überfahren!):\n" + "\n".join(lines)

    user_msg = (
        f"Aufgabe ({category} #{idx}) — USD-Szene VariantSet '{vname}' ({vp['proc']}):\n"
        f"- Werkstück-Mitte auf Schweißtisch: x_work = {xw:.0f} mm, y_work = {yw:.0f} mm, z_table = {z_table:.0f} mm\n"
        f"- T-Stoß-Maße: Grundplatte L_x = {lx:.0f} mm, W_y = {wy:.0f} mm, Blechdicke t = {t:.0f} mm (Oberseite z_top = {z_top:.0f} mm); "
        f"Stegblech-Höhe H_web = {h_web:.0f} mm (Stegoberkante z = {z_top + h_web:.0f} mm)\n"
        f"- Kehlnähte: front bei y = {yw + t/2:.1f} mm (tilt_deg = +45), back bei y = {yw - t/2:.1f} mm (tilt_deg = -45), "
        f"jeweils auf z = {z_top:.0f} mm zwischen x_start = {xs0:.0f} mm und x_end = {xs1:.0f} mm\n"
        f"- Sicherheits-Clearance beim Transfer über Steg/Hindernisse: clearance_mm = {clearance:.0f} mm\n"
        f"- {clamp_desc}\n"
        f"- Prozessparameter: Schweißgeschwindigkeit v_weld = {vp['v_weld_mm_s']:.1f} mm/s, "
        f"1. Naht I_first = {i_first:.0f} A, 2. Naht mit -{red_pct}% thermischer Rücknaht-Absenkung (I_second = {i_second:.1f} A), "
        f"2. Naht im Gegenlauf zur 1. Naht.\n"
        f"Erstelle das vollständige, kollisionsfreie 7-Segment-Roboterprogramm als JSON."
    )

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "dataset": category,
        "scene_json": json.dumps(scene, separators=(",", ":")),
    }


def generate(root: Path, n_train_per_cat: int = 200, n_eval_per_cat: int = 30):
    cats = ("USD-T-Stoss-Standard", "Hindernis-Transfer", "Thermik-Gegenlauf")
    rng_tr = random.Random(2026120202)
    rng_ev = random.Random(9999120202)

    train_rows = []
    for c in cats:
        for i in range(1, n_train_per_cat + 1):
            train_rows.append(_make_scene(rng_tr, c, i))
    rng_tr.shuffle(train_rows)

    eval_rows = []
    for c in cats:
        for i in range(1, n_eval_per_cat + 1):
            eval_rows.append(_make_scene(rng_ev, c, i))

    (root / "arm_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (root / "arm_eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(train_rows)} train and {len(eval_rows)} eval KUKA KR 210 scenes in {root}")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent)
