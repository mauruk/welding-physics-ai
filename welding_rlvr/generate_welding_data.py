"""Generate verifiable GMAW inverse-WPS training and evaluation datasets for PocketRL."""

import json
import random
from pathlib import Path

from welding_rewards import ETA_MAG, heat_input_kj_mm, predict_bead_mm

SYSTEM_PROMPT = (
    "Du bist ein erfahrener Schweißfachingenieur für MSG/MAG-Roboterschweißen (GMAW). "
    "Du kennst das Prozessfenster der Schweißzelle: Stromstärke I in [160, 190] A, "
    "Lichtbogenspannung U in [22.0, 26.5] V, Schweißgeschwindigkeit v in [30.0, 60.0] cm/min. "
    "Effektive Streckenenergie nach EN 1011-1 (eta = 0.80): Q = 0.80 * U * I * 0.006 / v [kJ/mm]. "
    "Referenz-Arbeitspunkt der Zelle: I = 175 A, U = 24.25 V, v = 45.0 cm/min -> "
    "Nahtbreite B = 8.18 mm, Nahthöhe H = 2.15 mm, Q = 0.453 kJ/mm. "
    "Überlege kurz Schritt für Schritt (physikalische Wirkrichtung, Parameterwahl, Rechenprobe für Q) "
    "und gib am Ende genau einen JSON-Codeblock aus: "
    '```json\n{"I_A": 175.0, "U_V": 24.25, "v_cm_min": 45.0, "Q_kJ_mm": 0.453}\n```'
)


def _sample_feasible_point(rng: random.Random):
    I_A = round(rng.uniform(161.0, 189.0), 1)
    U_V = round(rng.uniform(22.2, 26.3), 2)
    v = round(rng.uniform(31.0, 59.0), 1)
    B, H = predict_bead_mm(I_A, U_V, v)
    Q = heat_input_kj_mm(I_A, U_V, v)
    return I_A, U_V, v, round(B, 2), round(H, 2), round(Q, 3)


def _make_wps_design(rng: random.Random, idx: int) -> dict:
    I_ref, U_ref, v_ref, B_t, H_t, Q_ref = _sample_feasible_point(rng)
    tol_B = 0.25
    tol_H = 0.08
    q_min = round(max(0.28, Q_ref - rng.uniform(0.05, 0.10)), 3)
    q_max = round(min(0.81, Q_ref + rng.uniform(0.05, 0.10)), 3)
    user_msg = (
        f"Aufgabe (WPS-Design #{idx}): Lege einen zulässigen GMAW-Parametersatz (I_A, U_V, v_cm_min) "
        f"für folgende Ziel-Nahtgeometrie fest:\n"
        f"- Ziel-Nahtbreite B* = {B_t:.2f} mm (Toleranz ±{tol_B:.2f} mm)\n"
        f"- Ziel-Nahthöhe H* = {H_t:.2f} mm (Toleranz ±{tol_H:.2f} mm)\n"
        f"- Zulässige Streckenenergie Q: [{q_min:.3f}, {q_max:.3f}] kJ/mm (eta = {ETA_MAG:.2f})\n"
        f"- Prozessfenster: I in [160, 190] A, U in [22.0, 26.5] V, v in [30.0, 60.0] cm/min.\n"
        f"Berechne Q_kJ_mm exakt und gib das finale JSON aus."
    )
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "dataset": "WPS-Design",
        "target_width_mm": B_t,
        "target_height_mm": H_t,
        "tol_width_mm": tol_B,
        "tol_height_mm": tol_H,
        "q_min_kj_mm": q_min,
        "q_max_kj_mm": q_max,
        "min_speed_cm_min": 30.0,
        "ref_I_A": I_ref,
        "ref_U_V": U_ref,
        "ref_v_cm_min": v_ref,
        "ref_Q_kJ_mm": Q_ref,
    }


def _make_defect_fix(rng: random.Random, idx: int) -> dict:
    # Pick target point and a clearly different faulty baseline operating point
    I_ref, U_ref, v_ref, B_t, H_t, Q_ref = _sample_feasible_point(rng)
    for _ in range(30):
        I0, U0, v0, B0, H0, Q0 = _sample_feasible_point(rng)
        if abs(B0 - B_t) >= 0.45 or abs(H0 - H_t) >= 0.18:
            break
    defects = []
    if H0 - H_t > 0.12:
        defects.append(f"Nahtüberhöhung zu hoch (+{H0 - H_t:.2f} mm über Ziel)")
    elif H_t - H0 > 0.12:
        defects.append(f"Nahthöhe/Decklage zu flach ({H0 - H_t:.2f} mm unter Ziel)")
    if B0 - B_t > 0.35:
        defects.append(f"Schweißnaht zu breit (+{B0 - B_t:.2f} mm über Ziel)")
    elif B_t - B0 > 0.35:
        defects.append(f"Schweißnaht zu schmal ({B0 - B_t:.2f} mm unter Ziel)")
    if not defects:
        defects.append("Geometrieabweichung außerhalb Toleranzband")
    defect_text = "; ".join(defects)

    tol_B = 0.25
    tol_H = 0.08
    q_min = round(max(0.28, Q_ref - rng.uniform(0.05, 0.10)), 3)
    q_max = round(min(0.81, Q_ref + rng.uniform(0.05, 0.10)), 3)
    user_msg = (
        f"Aufgabe (Prozess-Fehlerkorrektur #{idx}):\n"
        f"Aktueller Betriebspunkt: I = {I0:.1f} A, U = {U0:.2f} V, v = {v0:.1f} cm/min "
        f"(Q = {Q0:.3f} kJ/mm) liefert aktuell B = {B0:.2f} mm, H = {H0:.2f} mm.\n"
        f"Befund: {defect_text}.\n"
        f"Korrigiere (I_A, U_V, v_cm_min) im zulässigen Prozessfenster für:\n"
        f"- Ziel-Nahtbreite B* = {B_t:.2f} mm (±{tol_B:.2f} mm)\n"
        f"- Ziel-Nahthöhe H* = {H_t:.2f} mm (±{tol_H:.2f} mm)\n"
        f"- Streckenenergie Q in [{q_min:.3f}, {q_max:.3f}] kJ/mm.\n"
        f"Begründe kurz die Stellrichtung, berechne Q_kJ_mm und gib das finale JSON aus."
    )
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "dataset": "Fehlerkorrektur",
        "target_width_mm": B_t,
        "target_height_mm": H_t,
        "tol_width_mm": tol_B,
        "tol_height_mm": tol_H,
        "q_min_kj_mm": q_min,
        "q_max_kj_mm": q_max,
        "min_speed_cm_min": 30.0,
        "ref_I_A": I_ref,
        "ref_U_V": U_ref,
        "ref_v_cm_min": v_ref,
        "ref_Q_kJ_mm": Q_ref,
    }


def _make_productivity(rng: random.Random, idx: int) -> dict:
    # Bias reference toward medium-high travel speed so v_min is meaningful and achievable
    for _ in range(50):
        I_ref, U_ref, v_ref, B_t, H_t, Q_ref = _sample_feasible_point(rng)
        if v_ref >= 42.0:
            break
    tol_B = 0.25
    tol_H = 0.08
    v_min = round(max(35.0, v_ref - rng.uniform(2.0, 5.0)), 1)
    q_min = round(max(0.28, Q_ref - 0.08), 3)
    q_max = round(min(0.81, Q_ref + 0.06), 3)
    user_msg = (
        f"Aufgabe (Taktzeit- & Wärmebudget-Optimierung #{idx}):\n"
        f"Finde einen GMAW-Parametersatz (I_A, U_V, v_cm_min) für hohe Produktivität:\n"
        f"- Ziel-Nahtbreite B* = {B_t:.2f} mm (±{tol_B:.2f} mm)\n"
        f"- Ziel-Nahthöhe H* = {H_t:.2f} mm (±{tol_H:.2f} mm)\n"
        f"- Mindest-Schweißgeschwindigkeit: v >= {v_min:.1f} cm/min (Taktzeitanforderung)\n"
        f"- Streckenenergie Q in [{q_min:.3f}, {q_max:.3f}] kJ/mm (Verzugsgrenze)\n"
        f"- Prozessfenster: I in [160, 190] A, U in [22.0, 26.5] V, v in [30.0, 60.0] cm/min.\n"
        f"Berechne Q_kJ_mm exakt und gib das finale JSON aus."
    )
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "dataset": "Produktivitaet",
        "target_width_mm": B_t,
        "target_height_mm": H_t,
        "tol_width_mm": tol_B,
        "tol_height_mm": tol_H,
        "q_min_kj_mm": q_min,
        "q_max_kj_mm": q_max,
        "min_speed_cm_min": v_min,
        "ref_I_A": I_ref,
        "ref_U_V": U_ref,
        "ref_v_cm_min": v_ref,
        "ref_Q_kJ_mm": Q_ref,
    }


def generate(root: Path, n_train_per_type: int = 200, n_eval_per_type: int = 30):
    rng_train = random.Random(20261202)
    rng_eval = random.Random(99991202)

    train_rows = []
    for i in range(1, n_train_per_type + 1):
        train_rows.append(_make_wps_design(rng_train, i))
        train_rows.append(_make_defect_fix(rng_train, i))
        train_rows.append(_make_productivity(rng_train, i))
    rng_train.shuffle(train_rows)

    eval_rows = []
    for i in range(1, n_eval_per_type + 1):
        eval_rows.append(_make_wps_design(rng_eval, i))
    for i in range(1, n_eval_per_type + 1):
        eval_rows.append(_make_defect_fix(rng_eval, i))
    for i in range(1, n_eval_per_type + 1):
        eval_rows.append(_make_productivity(rng_eval, i))

    (root / "welding_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (root / "welding_eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(train_rows)} train rows and {len(eval_rows)} eval rows in {root}")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent)
