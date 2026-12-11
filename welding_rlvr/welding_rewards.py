"""PocketRL verifiable physics + GA-BP reward functions for GMAW welding WPS design.

Uses the exact 3-11-2 GA-BP neural network weights trained on the GMAW bead geometry dataset
(WeldingTwins/GA-BP-NN/ga-bp-nn/weights/welding_quality_model.pth) together with EN 1011-1
arc heat-input physics (eta = 0.80 for MIG/MAG).
"""

import json
import math
import re

# Exact trained 3-11-2 GA-BP weights extracted from welding_quality_model.pth
_W1 = [[0.6276713013648987, 0.5894743204116821, 0.37729576230049133], [-0.4130603075027466, -0.4304915964603424, 0.5931162238121033], [-0.5272105932235718, -0.06475145369768143, -0.09120314568281174], [0.5119624733924866, 0.15732504427433014, -0.19862699508666992], [-0.47721320390701294, 0.24336127936840057, 0.6176295280456543], [0.23397691547870636, 0.5043757557868958, -0.09667587280273438], [-0.3436257243156433, 0.08004570007324219, 0.9514605402946472], [0.10662540048360825, -0.19198240339756012, -0.3453228175640106], [-0.6577953696250916, -0.015200216323137283, -0.29081177711486816], [-0.6289061903953552, -0.5413321852684021, 0.26221781969070435], [0.09602455794811249, 0.3230661153793335, 0.49621906876564026]]
_B1 = [0.6459124088287354, 0.5273721218109131, 0.36632129549980164, -0.200652614235878, 0.6498587727546692, -0.47471657395362854, 0.03935382887721062, -0.2931055724620819, -0.16216908395290375, 0.37138766050338745, -0.39655810594558716]
_W2 = [[0.7404089570045471, -0.3589489758014679, 0.05208943411707878, -0.5930917859077454, 0.09357303380966187, 0.42393481731414795, -0.4471772015094757, 0.23327280580997467, -0.2616938054561615, 0.11873231828212738, -0.5717139840126038], [0.37750083208084106, 0.10677178204059601, 0.4384736716747284, 0.501530647277832, -0.23305891454219818, -0.4058687090873718, -0.6408190727233887, 0.18452143669128418, 0.19468161463737488, -0.235716313123703, 0.23135142028331757]]
_B2 = [0.09674564749002457, 0.5640243291854858]
_IN_MIN = [160.0, 22.0, 30.0]
_IN_MAX = [190.0, 26.5, 60.0]
_OUT_MIN = [6.7, 1.6]
_OUT_MAX = [10.11, 2.75]

ETA_MAG = 0.80
BOUNDS = {
    "I_A": (160.0, 190.0),
    "U_V": (22.0, 26.5),
    "v_cm_min": (30.0, 60.0),
}


def predict_bead_mm(current_a: float, voltage_v: float, speed_cm_min: float) -> tuple[float, float]:
    """Forward pass of Christoph's trained 3-11-2 GA-BP network (pure Python, no torch overhead)."""
    x = [current_a, voltage_v, speed_cm_min]
    xn = [(x[i] - _IN_MIN[i]) / (_IN_MAX[i] - _IN_MIN[i] + 1e-8) for i in range(3)]
    h = [
        math.tanh(_W1[j][0] * xn[0] + _W1[j][1] * xn[1] + _W1[j][2] * xn[2] + _B1[j])
        for j in range(11)
    ]
    yn = [
        sum(_W2[k][j] * h[j] for j in range(11)) + _B2[k]
        for k in range(2)
    ]
    width_mm = yn[0] * (_OUT_MAX[0] - _OUT_MIN[0]) + _OUT_MIN[0]
    height_mm = yn[1] * (_OUT_MAX[1] - _OUT_MIN[1]) + _OUT_MIN[1]
    return float(width_mm), float(height_mm)


def heat_input_kj_mm(current_a: float, voltage_v: float, speed_cm_min: float, eta: float = ETA_MAG) -> float:
    """EN 1011-1 effective arc heat input Q = eta * U * I * 0.006 / v [kJ/mm] for v in cm/min."""
    return float(eta * voltage_v * current_a * 0.006 / speed_cm_min)


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_BRACE_RE = re.compile(r"\{[^{}]*\}")


def extract_params(completion: str) -> dict | None:
    """Extract the final JSON object containing I_A, U_V, v_cm_min, Q_kJ_mm."""
    candidates = _JSON_BLOCK_RE.findall(completion)
    if not candidates:
        candidates = _BRACE_RE.findall(completion)
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        required = ("I_A", "U_V", "v_cm_min", "Q_kJ_mm")
        if all(k in obj for k in required):
            try:
                parsed = {k: float(obj[k]) for k in required}
            except (TypeError, ValueError):
                continue
            if all(math.isfinite(v) for v in parsed.values()):
                return parsed
    return None


def _in_bounds(params: dict) -> bool:
    for key, (lo, hi) in BOUNDS.items():
        if not (lo - 1e-6 <= params[key] <= hi + 1e-6):
            return False
    return True


def score_single(
    completion: str,
    target_width_mm: float,
    target_height_mm: float,
    tol_width_mm: float,
    tol_height_mm: float,
    q_min_kj_mm: float,
    q_max_kj_mm: float,
    min_speed_cm_min: float = 30.0,
) -> tuple[float, bool, dict]:
    """Return (shaped_reward in [0, 1], strict_pass, diagnostics)."""
    params = extract_params(completion)
    if params is None:
        return 0.0, False, {"reason": "invalid_json"}

    if not _in_bounds(params):
        # Prevent OOD GA-BP extrapolation reward hacking: give only minimal JSON format credit.
        return 0.05, False, {"reason": "out_of_bounds", "params": params}

    I_A = params["I_A"]
    U_V = params["U_V"]
    v = params["v_cm_min"]
    q_rep = params["Q_kJ_mm"]

    q_true = heat_input_kj_mm(I_A, U_V, v)
    b_pred, h_pred = predict_bead_mm(I_A, U_V, v)

    # 1) Format (0.10) + Bounds (0.05)
    reward = 0.15

    # 2) Physics arithmetic accuracy on reported Q_kJ_mm (0.10)
    q_arith_err = abs(q_rep - q_true)
    q_arith_score = 1.0 if q_arith_err <= 0.005 else math.exp(-(q_arith_err - 0.005) / 0.02)
    reward += 0.10 * q_arith_score

    # 3) Heat-input window & minimum speed constraint (0.15)
    q_viol = 0.0
    if q_true < q_min_kj_mm:
        q_viol = q_min_kj_mm - q_true
    elif q_true > q_max_kj_mm:
        q_viol = q_true - q_max_kj_mm
    v_viol = max(0.0, min_speed_cm_min - v)
    constraint_score = math.exp(-q_viol / 0.03) * math.exp(-v_viol / 3.0)
    reward += 0.15 * constraint_score

    # 4) GA-BP weld width accuracy (0.225)
    b_err = abs(b_pred - target_width_mm)
    b_score = 1.0 if b_err <= 0.35 * tol_width_mm else math.exp(-(b_err - 0.35 * tol_width_mm) / max(0.6 * tol_width_mm, 0.04))
    reward += 0.225 * b_score

    # 5) GA-BP weld height accuracy (0.225)
    h_err = abs(h_pred - target_height_mm)
    h_score = 1.0 if h_err <= 0.35 * tol_height_mm else math.exp(-(h_err - 0.35 * tol_height_mm) / max(0.6 * tol_height_mm, 0.015))
    reward += 0.225 * h_score

    strict_pass = (
        q_arith_err <= 0.015
        and q_viol <= 1e-6
        and v_viol <= 1e-6
        and b_err <= tol_width_mm
        and h_err <= tol_height_mm
    )
    # 6) All-constraints-satisfied engineering pass bonus (0.15)
    if strict_pass:
        reward += 0.15
    return float(min(1.0, max(0.0, reward))), strict_pass, {
        "I_A": I_A, "U_V": U_V, "v_cm_min": v, "Q_rep": q_rep, "Q_true": q_true,
        "B_pred": b_pred, "H_pred": h_pred, "b_err": b_err, "h_err": h_err,
        "q_arith_err": q_arith_err, "q_viol": q_viol, "v_viol": v_viol,
    }


def welding_reward(
    prompts,
    completions,
    target_width_mm,
    target_height_mm,
    tol_width_mm,
    tol_height_mm,
    q_min_kj_mm,
    q_max_kj_mm,
    min_speed_cm_min,
    **kwargs,
):
    """Shaped RLVR reward in [0.0, 1.0] for PocketRL training."""
    return [
        score_single(c, b, h, tb, th, qmin, qmax, vmin)[0]
        for c, b, h, tb, th, qmin, qmax, vmin in zip(
            completions, target_width_mm, target_height_mm, tol_width_mm,
            tol_height_mm, q_min_kj_mm, q_max_kj_mm, min_speed_cm_min,
            strict=True,
        )
    ]


def welding_pass_rate(
    prompts,
    completions,
    target_width_mm,
    target_height_mm,
    tol_width_mm,
    tol_height_mm,
    q_min_kj_mm,
    q_max_kj_mm,
    min_speed_cm_min,
    **kwargs,
):
    """Strict binary 0.0 / 1.0 engineering pass rate for PocketRL evaluation."""
    return [
        1.0 if score_single(c, b, h, tb, th, qmin, qmax, vmin)[1] else 0.0
        for c, b, h, tb, th, qmin, qmax, vmin in zip(
            completions, target_width_mm, target_height_mm, tol_width_mm,
            tol_height_mm, q_min_kj_mm, q_max_kj_mm, min_speed_cm_min,
            strict=True,
        )
    ]
