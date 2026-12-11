"""Physics Interface Contract & Orthogonal Fault-Injection Verifier for Welding Pipelines.

Implements typed physical port contracts ``s(x) = (quantity, affine_unit, carrier, provenance)``
with exact affine temperature offsets (K <-> degC), multiplicative unit prefixes (m/mm, Pa/MPa/GPa,
rad/deg), semantic carrier/provenance tags, Z3 QF_LRA domain verification (with an exact rational
Fourier-Motzkin pure-Python fallback when Z3 is absent), and an orthogonal fault-injection control
suite (zero ``eval()``, zero ``exec()``, zero Lean 4 dependencies).

Encodes and verifies the 4 primary Welding stage seams:
  (a) ThermoForge / ``multipass_alloy_warp_solver.py`` [K, m] -> Stage 4D [degC, mm, MPa]
      (rejects raw Kelvin at degC port; accepts explicit K -> degC affine adapter; verifies
       alloy-specific ``MECH_ALLOYS[alloy].alpha_th`` rather than hardcoded ``1.22e-5``).
  (b) ``orig96`` (``analytical_goldak_ellipsoid``) vs ``1800`` MPM (``warp_3d_stefan_crop``)
      (demonstrates why pure SI typing passes cross-domain leakage while carrier/provenance blocks it).
  (c) Al-2219 solidus/liquidus physical range in both K and degC
      (catches the pre-fix ``material.hpp`` ``821/857 °C`` Kelvin-mislabeled-as-Celsius bug).
  (d) DVS-0937 fillet throat contract (exact ``min(leg_floor, leg_wall) / sqrt(2)`` in
      ``warp_mpm_welding_solver.py`` vs isosceles area-proxy in ``wp_d3_ai_welding_scientist.py``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Literal, Sequence

# ---------------------------------------------------------------------------
# 1. SI Dimension & Affine Unit System (Scale + Additive Offset)
# ---------------------------------------------------------------------------
KELVIN_OFFSET = 273.15
INV_SQRT2 = 1.0 / math.sqrt(2.0)

GateName = Literal[
    "si_dimension",
    "affine_scale_unit",
    "carrier_provenance",
    "z3_qflra_domain",
    "constitutive_law",
]

ALL_GATES: tuple[GateName, ...] = (
    "si_dimension",
    "affine_scale_unit",
    "carrier_provenance",
    "z3_qflra_domain",
    "constitutive_law",
)


@dataclass(frozen=True)
class DimensionSI:
    """6-tuple SI exponent basis ``(m, kg, s, K, A, mol)``."""

    m: int = 0
    kg: int = 0
    s: int = 0
    K: int = 0
    A: int = 0
    mol: int = 0

    def as_tuple(self) -> tuple[int, int, int, int, int, int]:
        return (self.m, self.kg, self.s, self.K, self.A, self.mol)


@dataclass(frozen=True)
class AffineUnit:
    """Physical unit with exact affine map to canonical SI base: ``x_SI = scale * x + offset``."""

    symbol: str
    dim: DimensionSI
    scale: float = 1.0
    offset: float = 0.0

    def to_si(self, value: float) -> float:
        return self.scale * float(value) + self.offset

    def from_si(self, value_si: float) -> float:
        return (float(value_si) - self.offset) / self.scale

    def is_exact_same(self, other: AffineUnit, tol: float = 1e-12) -> bool:
        return (
            self.dim == other.dim
            and abs(self.scale - other.scale) <= tol * max(1.0, abs(self.scale), abs(other.scale))
            and abs(self.offset - other.offset) <= tol * max(1.0, abs(self.offset), abs(other.offset))
        )


def convert_affine(value: float, src: AffineUnit, dst: AffineUnit) -> float:
    """Convert ``value`` from ``src`` to ``dst`` using exact affine transformation."""
    if src.dim != dst.dim:
        raise ValueError(f"Incompatible SI dimensions: {src.symbol} {src.dim} vs {dst.symbol} {dst.dim}")
    return dst.from_si(src.to_si(value))


def affine_map_coeffs(src: AffineUnit, dst: AffineUnit) -> tuple[float, float]:
    """Return ``(a, b)`` such that ``x_dst = a * x_src + b``."""
    if src.dim != dst.dim:
        raise ValueError(f"Incompatible SI dimensions: {src.symbol} vs {dst.symbol}")
    a = src.scale / dst.scale
    b = (src.offset - dst.offset) / dst.scale
    return a, b


# Canonical dimensions
DIM_ONE = DimensionSI()
DIM_LEN = DimensionSI(m=1)
DIM_AREA = DimensionSI(m=2)
DIM_VOL = DimensionSI(m=3)
DIM_TIME = DimensionSI(s=1)
DIM_TEMP = DimensionSI(K=1)
DIM_INV_TEMP = DimensionSI(K=-1)
DIM_STRESS = DimensionSI(m=-1, kg=1, s=-2)
DIM_VEL = DimensionSI(m=1, s=-1)
DIM_HEAT_LIN = DimensionSI(m=1, kg=1, s=-2)  # J/m = kg*m/s^2

# Canonical affine units
UNITS: dict[str, AffineUnit] = {
    "1": AffineUnit("1", DIM_ONE, scale=1.0, offset=0.0),
    "K": AffineUnit("K", DIM_TEMP, scale=1.0, offset=0.0),
    "degC": AffineUnit("degC", DIM_TEMP, scale=1.0, offset=KELVIN_OFFSET),
    "deltaK": AffineUnit("deltaK", DIM_TEMP, scale=1.0, offset=0.0),
    "deltaC": AffineUnit("deltaC", DIM_TEMP, scale=1.0, offset=0.0),
    "m": AffineUnit("m", DIM_LEN, scale=1.0, offset=0.0),
    "mm": AffineUnit("mm", DIM_LEN, scale=1e-3, offset=0.0),
    "um": AffineUnit("um", DIM_LEN, scale=1e-6, offset=0.0),
    "m^2": AffineUnit("m^2", DIM_AREA, scale=1.0, offset=0.0),
    "mm^2": AffineUnit("mm^2", DIM_AREA, scale=1e-6, offset=0.0),
    "m^3": AffineUnit("m^3", DIM_VOL, scale=1.0, offset=0.0),
    "mm^3": AffineUnit("mm^3", DIM_VOL, scale=1e-9, offset=0.0),
    "s": AffineUnit("s", DIM_TIME, scale=1.0, offset=0.0),
    "m/s": AffineUnit("m/s", DIM_VEL, scale=1.0, offset=0.0),
    "mm/s": AffineUnit("mm/s", DIM_VEL, scale=1e-3, offset=0.0),
    "Pa": AffineUnit("Pa", DIM_STRESS, scale=1.0, offset=0.0),
    "MPa": AffineUnit("MPa", DIM_STRESS, scale=1e6, offset=0.0),
    "GPa": AffineUnit("GPa", DIM_STRESS, scale=1e9, offset=0.0),
    "rad": AffineUnit("rad", DIM_ONE, scale=1.0, offset=0.0),
    "deg": AffineUnit("deg", DIM_ONE, scale=math.pi / 180.0, offset=0.0),
    "1/K": AffineUnit("1/K", DIM_INV_TEMP, scale=1.0, offset=0.0),
    "1/degC": AffineUnit("1/degC", DIM_INV_TEMP, scale=1.0, offset=0.0),
    "J/m": AffineUnit("J/m", DIM_HEAT_LIN, scale=1.0, offset=0.0),
    "kJ/mm": AffineUnit("kJ/mm", DIM_HEAT_LIN, scale=1e6, offset=0.0),
}


# ---------------------------------------------------------------------------
# 2. Typed Port Signature & Explicit Adapters: s(x) = (quantity, affine_unit, carrier, provenance)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PortSignature:
    """Typed physics interface port ``s(x) = (quantity, affine_unit, carrier, provenance)``."""

    name: str
    quantity: str
    unit: AffineUnit
    carrier: str
    provenance: str
    bounds: tuple[float, float] | None = None
    formula_tag: str | None = None
    allow_proxy: bool = False

    def signature_tuple(self) -> tuple[str, str, str, str]:
        return (self.quantity, self.unit.symbol, self.carrier, self.provenance)


@dataclass(frozen=True)
class AffineAdapter:
    """Explicit typed seam adapter converting unit, carrier, and/or provenance cleanly."""

    name: str
    src_unit: AffineUnit
    dst_unit: AffineUnit
    src_carrier: str | None = None
    dst_carrier: str | None = None
    src_provenance: str | None = None
    dst_provenance: str | None = None
    # Optional explicit linear override ``x_dst = custom_scale * x_src + custom_offset``
    # (allows testing equivalent rewrites vs faulty sign/offset adapters).
    custom_scale: float | None = None
    custom_offset: float | None = None
    explicit_proxy_opt_in: bool = False

    def coefficients(self) -> tuple[float, float]:
        if self.custom_scale is not None or self.custom_offset is not None:
            a_std, b_std = affine_map_coeffs(self.src_unit, self.dst_unit)
            return (
                a_std if self.custom_scale is None else self.custom_scale,
                b_std if self.custom_offset is None else self.custom_offset,
            )
        return affine_map_coeffs(self.src_unit, self.dst_unit)

    def apply(self, value: float) -> float:
        a, b = self.coefficients()
        return a * float(value) + b


# ---------------------------------------------------------------------------
# 3. Z3 QF_LRA Backend (Python z3 -> z3 CLI SMT-LIB2 -> Exact Rational FM Fallback)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LinearAtom:
    """Linear constraint ``sum(coeff * var) <op> rhs`` for QF_LRA."""

    terms: tuple[tuple[str, float], ...]
    op: Literal["<=", "<", ">=", ">", "=="]
    rhs: float


def _to_fraction(val: float) -> Fraction:
    # Convert finite floats cleanly via decimal string to avoid binary float noise (e.g. 273.15).
    return Fraction(f"{val:.12g}")


def _frac_to_smt2(fr: Fraction) -> str:
    if fr.denominator == 1:
        return f"(- {abs(fr.numerator)})" if fr.numerator < 0 else str(fr.numerator)
    if fr.numerator < 0:
        return f"(- (/ {abs(fr.numerator)} {fr.denominator}))"
    return f"(/ {fr.numerator} {fr.denominator})"


def detect_qflra_backend() -> Literal["z3_py", "z3_cli", "python_fallback"]:
    """Return the highest-priority QF_LRA solver backend available on this machine."""
    try:
        import z3  # noqa: F401
        return "z3_py"
    except ImportError:
        pass
    if _find_z3_binary() is not None:
        return "z3_cli"
    return "python_fallback"


def _find_z3_binary() -> str | None:
    found = shutil.which("z3")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/z3", "/usr/local/bin/z3"):
        if Path(cand).is_file():
            return cand
    return None


def _check_qflra_z3_py(variables: Sequence[str], atoms: Sequence[LinearAtom]) -> Literal["sat", "unsat"]:
    import z3

    s = z3.SolverFor("QF_LRA")
    vmap = {v: z3.Real(v) for v in variables}
    for atom in atoms:
        lhs = z3.RealVal(0)
        for v, c in atom.terms:
            fr = _to_fraction(c)
            lhs = lhs + z3.Q(fr.numerator, fr.denominator) * vmap[v]
        rhs_fr = _to_fraction(atom.rhs)
        rhs = z3.Q(rhs_fr.numerator, rhs_fr.denominator)
        if atom.op == "<=":
            s.add(lhs <= rhs)
        elif atom.op == "<":
            s.add(lhs < rhs)
        elif atom.op == ">=":
            s.add(lhs >= rhs)
        elif atom.op == ">":
            s.add(lhs > rhs)
        elif atom.op == "==":
            s.add(lhs == rhs)
        else:
            raise ValueError(f"Unsupported op: {atom.op}")
    res = s.check()
    if res == z3.sat:
        return "sat"
    if res == z3.unsat:
        return "unsat"
    raise RuntimeError(f"Z3 QF_LRA returned unknown: {res}")


def _check_qflra_z3_cli(variables: Sequence[str], atoms: Sequence[LinearAtom]) -> Literal["sat", "unsat"]:
    z3_bin = _find_z3_binary()
    if z3_bin is None:
        raise FileNotFoundError("z3 CLI binary not found")
    lines = ["(set-logic QF_LRA)"]
    for v in variables:
        lines.append(f"(declare-const {v} Real)")
    op_map = {"<=": "<=", "<": "<", ">=": ">=", ">": ">", "==": "="}
    for atom in atoms:
        if not atom.terms:
            lhs = "0"
        elif len(atom.terms) == 1:
            v, c = atom.terms[0]
            lhs = f"(* {_frac_to_smt2(_to_fraction(c))} {v})"
        else:
            parts = [f"(* {_frac_to_smt2(_to_fraction(c))} {v})" for v, c in atom.terms]
            lhs = f"(+ {' '.join(parts)})"
        rhs = _frac_to_smt2(_to_fraction(atom.rhs))
        lines.append(f"(assert ({op_map[atom.op]} {lhs} {rhs}))")
    lines.append("(check-sat)")
    smt2 = "\n".join(lines) + "\n"
    proc = subprocess.run(
        [z3_bin, "-in", "-smt2"],
        input=smt2,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    first_line = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
    if first_line in ("sat", "unsat"):
        return first_line  # type: ignore[return-value]
    raise RuntimeError(f"z3 CLI failed (rc={proc.returncode}): stdout={proc.stdout!r} stderr={proc.stderr!r}")


def _check_qflra_python_fm(variables: Sequence[str], atoms: Sequence[LinearAtom]) -> Literal["sat", "unsat"]:
    """Exact rational Fourier-Motzkin decision procedure for QF_LRA conjunctions."""
    # Each row represents sum(coeffs[v] * v) <= rhs (or < rhs if strict).
    rows: list[tuple[dict[str, Fraction], Fraction, bool]] = []

    def _add_le(terms: Sequence[tuple[str, float]], rhs: float, strict: bool, negate: bool = False) -> None:
        coeffs: dict[str, Fraction] = {}
        sign = Fraction(-1) if negate else Fraction(1)
        for v, c in terms:
            fr = sign * _to_fraction(c)
            if fr != 0:
                coeffs[v] = coeffs.get(v, Fraction(0)) + fr
        coeffs = {v: c for v, c in coeffs.items() if c != 0}
        rows.append((coeffs, sign * _to_fraction(rhs), strict))

    for atom in atoms:
        if atom.op == "<=":
            _add_le(atom.terms, atom.rhs, strict=False, negate=False)
        elif atom.op == "<":
            _add_le(atom.terms, atom.rhs, strict=True, negate=False)
        elif atom.op == ">=":
            _add_le(atom.terms, atom.rhs, strict=False, negate=True)
        elif atom.op == ">":
            _add_le(atom.terms, atom.rhs, strict=True, negate=True)
        elif atom.op == "==":
            _add_le(atom.terms, atom.rhs, strict=False, negate=False)
            _add_le(atom.terms, atom.rhs, strict=False, negate=True)
        else:
            raise ValueError(f"Unsupported op: {atom.op}")

    def _is_contradiction(coeffs: dict[str, Fraction], rhs: Fraction, strict: bool) -> bool:
        if coeffs:
            return False
        return rhs <= 0 if strict else rhs < 0

    for coeffs, rhs, strict in rows:
        if _is_contradiction(coeffs, rhs, strict):
            return "unsat"

    for var in variables:
        pos = []
        neg = []
        zero = []
        for coeffs, rhs, strict in rows:
            c = coeffs.get(var, Fraction(0))
            if c > 0:
                pos.append((coeffs, rhs, strict, c))
            elif c < 0:
                neg.append((coeffs, rhs, strict, -c))
            else:
                zero.append((coeffs, rhs, strict))

        next_rows: list[tuple[dict[str, Fraction], Fraction, bool]] = list(zero)
        seen: set[tuple[tuple[tuple[str, Fraction], ...], Fraction, bool]] = {
            (tuple(sorted(c.items())), r, st) for c, r, st in zero
        }
        for c_p, r_p, s_p, a_p in pos:
            for c_n, r_n, s_n, a_n in neg:
                comb: dict[str, Fraction] = {}
                for k, v in c_p.items():
                    if k != var:
                        comb[k] = comb.get(k, Fraction(0)) + a_n * v
                for k, v in c_n.items():
                    if k != var:
                        comb[k] = comb.get(k, Fraction(0)) + a_p * v
                comb = {k: v for k, v in comb.items() if v != 0}
                rhs_new = a_n * r_p + a_p * r_n
                strict_new = s_p or s_n
                if _is_contradiction(comb, rhs_new, strict_new):
                    return "unsat"
                if not comb:
                    continue
                # Normalize by first positive magnitude so duplicate constraints collapse cleanly.
                scale = abs(next(iter(comb.values())))
                norm_c = {k: v / scale for k, v in comb.items()}
                norm_r = rhs_new / scale
                key = (tuple(sorted(norm_c.items())), norm_r, strict_new)
                if key not in seen:
                    seen.add(key)
                    next_rows.append((norm_c, norm_r, strict_new))
        rows = next_rows
    return "sat"


def check_qflra(
    variables: Sequence[str],
    atoms: Sequence[LinearAtom],
    backend: Literal["auto", "z3_py", "z3_cli", "python_fallback"] = "auto",
) -> tuple[Literal["sat", "unsat"], str]:
    """Check satisfiability of a QF_LRA conjunction, returning ``(verdict, backend_used)``."""
    chosen = detect_qflra_backend() if backend == "auto" else backend
    if chosen == "z3_py":
        return _check_qflra_z3_py(variables, atoms), "z3_py"
    if chosen == "z3_cli":
        return _check_qflra_z3_cli(variables, atoms), "z3_cli"
    if chosen == "python_fallback":
        return _check_qflra_python_fm(variables, atoms), "python_fallback"
    raise ValueError(f"Unknown QF_LRA backend: {backend!r}")


# ---------------------------------------------------------------------------
# 4. Gate Result & Seam Verification Core
# ---------------------------------------------------------------------------
@dataclass
class GateOutcome:
    passed: bool
    reason: str


@dataclass
class SeamVerificationResult:
    seam_name: str
    passed: bool
    backend: str
    gates: dict[GateName, GateOutcome]
    diagnostics: dict[str, object] = field(default_factory=dict)

    def failed_gates(self) -> list[GateName]:
        return [g for g in ALL_GATES if not self.gates[g].passed]

    def to_dict(self) -> dict[str, object]:
        return {
            "seam_name": self.seam_name,
            "passed": self.passed,
            "backend": self.backend,
            "failed_gates": self.failed_gates(),
            "gates": {g: {"passed": self.gates[g].passed, "reason": self.gates[g].reason} for g in ALL_GATES},
            "diagnostics": self.diagnostics,
        }


def verify_port_connection(
    seam_name: str,
    src: PortSignature,
    dst: PortSignature,
    *,
    adapter: AffineAdapter | None = None,
    backend: Literal["auto", "z3_py", "z3_cli", "python_fallback"] = "auto",
) -> SeamVerificationResult:
    """Verify a directed connection ``src -> (optional adapter) -> dst`` across all 5 gates."""
    gates: dict[GateName, GateOutcome] = {}
    used_backend = detect_qflra_backend() if backend == "auto" else backend

    # Gate 1: Pure 6-tuple SI dimension + quantity check (FormalGen baseline)
    if src.quantity != dst.quantity:
        gates["si_dimension"] = GateOutcome(False, f"quantity mismatch: {src.quantity!r} != {dst.quantity!r}")
    elif src.unit.dim != dst.unit.dim:
        gates["si_dimension"] = GateOutcome(False, f"SI dim mismatch: {src.unit.dim} != {dst.unit.dim}")
    else:
        gates["si_dimension"] = GateOutcome(True, f"SI dim & quantity match ({src.quantity}, {src.unit.dim.as_tuple()})")

    # Gate 2: Exact affine + multiplicative scale unit check
    map_a, map_b = 1.0, 0.0
    if adapter is not None:
        if not src.unit.is_exact_same(adapter.src_unit):
            gates["affine_scale_unit"] = GateOutcome(
                False, f"adapter expects src unit {adapter.src_unit.symbol}, got {src.unit.symbol}"
            )
        elif not dst.unit.is_exact_same(adapter.dst_unit):
            gates["affine_scale_unit"] = GateOutcome(
                False, f"adapter produces dst unit {adapter.dst_unit.symbol}, consumer expects {dst.unit.symbol}"
            )
        else:
            expected_a, expected_b = affine_map_coeffs(src.unit, dst.unit)
            map_a, map_b = adapter.coefficients()
            if abs(map_a - expected_a) > 1e-9 or abs(map_b - expected_b) > 1e-9:
                gates["affine_scale_unit"] = GateOutcome(
                    False,
                    f"adapter affine law ({map_a:.6g}*x + {map_b:.6g}) disagrees with "
                    f"{src.unit.symbol}->{dst.unit.symbol} ({expected_a:.6g}*x + {expected_b:.6g})",
                )
            else:
                gates["affine_scale_unit"] = GateOutcome(
                    True, f"explicit affine adapter {src.unit.symbol} -> {dst.unit.symbol} ({map_a:.6g}*x + {map_b:.6g})"
                )
    else:
        if src.unit.is_exact_same(dst.unit):
            gates["affine_scale_unit"] = GateOutcome(True, f"exact affine unit match ({src.unit.symbol})")
        else:
            kind = "affine_offset" if abs(src.unit.offset - dst.unit.offset) > 1e-12 else "scale_prefix"
            gates["affine_scale_unit"] = GateOutcome(
                False,
                f"{kind} mismatch without adapter: {src.unit.symbol} (scale={src.unit.scale}, offset={src.unit.offset}) "
                f"!= {dst.unit.symbol} (scale={dst.unit.scale}, offset={dst.unit.offset})",
            )

    # Gate 3: Carrier, provenance & formula/proxy contract
    eff_carrier = adapter.dst_carrier if (adapter is not None and adapter.src_carrier == src.carrier and adapter.dst_carrier) else src.carrier
    eff_prov = adapter.dst_provenance if (adapter is not None and adapter.src_provenance == src.provenance and adapter.dst_provenance) else src.provenance
    cp_errors: list[str] = []
    if eff_carrier != dst.carrier:
        cp_errors.append(f"carrier mismatch: {eff_carrier!r} != {dst.carrier!r}")
    if eff_prov != dst.provenance:
        cp_errors.append(f"provenance mismatch: {eff_prov!r} != {dst.provenance!r}")
    if src.formula_tag and dst.formula_tag and src.formula_tag != dst.formula_tag:
        proxy_ok = dst.allow_proxy or (adapter is not None and adapter.explicit_proxy_opt_in)
        if not proxy_ok:
            cp_errors.append(
                f"formula/proxy mismatch: producer {src.formula_tag!r} != consumer {dst.formula_tag!r} "
                "(set allow_proxy=True or explicit_proxy_opt_in=True to acknowledge proxy)"
            )
    if cp_errors:
        gates["carrier_provenance"] = GateOutcome(False, "; ".join(cp_errors))
    else:
        gates["carrier_provenance"] = GateOutcome(True, f"carrier={eff_carrier}, provenance={eff_prov} compatible")

    # Gate 4: Z3 QF_LRA numeric domain feasibility & boundary soundness
    if src.bounds is not None and dst.bounds is not None:
        s_lo, s_hi = src.bounds
        d_lo, d_hi = dst.bounds
        base_atoms = [
            LinearAtom((("x_src", 1.0),), ">=", s_lo),
            LinearAtom((("x_src", 1.0),), "<=", s_hi),
            LinearAtom((("x_dst", 1.0), ("x_src", -map_a)), "==", map_b),
        ]
        # Feasibility: exists x_src in [s_lo, s_hi] landing in [d_lo, d_hi]
        feas_atoms = base_atoms + [
            LinearAtom((("x_dst", 1.0),), ">=", d_lo),
            LinearAtom((("x_dst", 1.0),), "<=", d_hi),
        ]
        feas_verdict, used_backend = check_qflra(["x_src", "x_dst"], feas_atoms, backend=backend)
        # Soundness: no x_src in [s_lo, s_hi] escapes below d_lo or above d_hi
        low_viol, _ = check_qflra(
            ["x_src", "x_dst"],
            base_atoms + [LinearAtom((("x_dst", 1.0),), "<", d_lo - 1e-6)],
            backend=backend,
        )
        high_viol, _ = check_qflra(
            ["x_src", "x_dst"],
            base_atoms + [LinearAtom((("x_dst", 1.0),), ">", d_hi + 1e-6)],
            backend=backend,
        )
        if feas_verdict == "unsat":
            gates["z3_qflra_domain"] = GateOutcome(
                False,
                f"QF_LRA empty domain intersection: mapped [{map_a*s_lo+map_b:.2f}, {map_a*s_hi+map_b:.2f}] "
                f"disjoint from consumer [{d_lo:.2f}, {d_hi:.2f}]",
            )
        elif low_viol == "sat" or high_viol == "sat":
            gates["z3_qflra_domain"] = GateOutcome(
                False,
                f"QF_LRA domain overflow: mapped [{map_a*s_lo+map_b:.2f}, {map_a*s_hi+map_b:.2f}] "
                f"escapes consumer [{d_lo:.2f}, {d_hi:.2f}]",
            )
        else:
            gates["z3_qflra_domain"] = GateOutcome(
                True,
                f"QF_LRA verified: mapped [{map_a*s_lo+map_b:.2f}, {map_a*s_hi+map_b:.2f}] subset of [{d_lo:.2f}, {d_hi:.2f}]",
            )
    else:
        gates["z3_qflra_domain"] = GateOutcome(True, "no numeric bounds declared")

    # Gate 5: Default constitutive gate (specialized seams refine this)
    gates["constitutive_law"] = GateOutcome(True, "no additional constitutive violation")

    all_ok = all(g.passed for g in gates.values())
    return SeamVerificationResult(
        seam_name=seam_name,
        passed=all_ok,
        backend=used_backend,
        gates=gates,
        diagnostics={"src": src.signature_tuple(), "dst": dst.signature_tuple(), "adapter": adapter.name if adapter else None},
    )


# ---------------------------------------------------------------------------
# 5. Exact 4 Welding Stage Seam Contracts
# ---------------------------------------------------------------------------
STAGE4D_MECH_ALPHA_TH: dict[str, float] = {
    "S355": 1.25e-5,    # wp_c3_c4_stage4d_elastoplastic.py MECH_ALLOYS["S355"].alpha_th
    "S960QL": 1.20e-5,  # wp_c3_c4_stage4d_elastoplastic.py MECH_ALLOYS["S960QL"].alpha_th
}


def verify_thermoforge_to_stage4d_seam(
    *,
    temp_adapter: AffineAdapter | None = None,
    length_adapter: AffineAdapter | None = None,
    alpha_th_by_alloy: dict[str, float] | None = None,
    thermal_strain_sign: float = 1.0,
    equivalent_distributive_form: bool = False,
    backend: Literal["auto", "z3_py", "z3_cli", "python_fallback"] = "auto",
) -> SeamVerificationResult:
    """Seam (a): ThermoForge / multipass_alloy_warp_solver [K, m] -> Stage 4D [degC, mm, MPa]."""
    src_T = PortSignature(
        name="T_peak_K",
        quantity="temperature",
        unit=UNITS["K"],
        carrier="grid_3d_64x32x16",
        provenance="thermoforge_3d_stefan_pde",
        bounds=(293.15, 2148.15),  # 20.0 °C .. 1875.0 °C in Kelvin
    )
    dst_T = PortSignature(
        name="T_peak_C",
        quantity="temperature",
        unit=UNITS["degC"],
        carrier="hex8_nodal_25x17x9",
        provenance="stage4d_elastoplastic_fem",
        bounds=(20.0, 1875.0),
    )
    src_dx = PortSignature(
        name="DX_M",
        quantity="length",
        unit=UNITS["m"],
        carrier="grid_3d_64x32x16",
        provenance="thermoforge_3d_stefan_pde",
        bounds=(0.002, 0.006),
    )
    dst_dx = PortSignature(
        name="DX_MM",
        quantity="length",
        unit=UNITS["mm"],
        carrier="hex8_nodal_25x17x9",
        provenance="stage4d_elastoplastic_fem",
        bounds=(1.0, 10.0),
    )

    res_T = verify_port_connection("thermoforge_to_stage4d_temp", src_T, dst_T, adapter=temp_adapter, backend=backend)
    res_L = verify_port_connection("thermoforge_to_stage4d_len", src_dx, dst_dx, adapter=length_adapter, backend=backend)

    # Combine temperature & length port gates
    gates: dict[GateName, GateOutcome] = {}
    for gname in ("si_dimension", "affine_scale_unit", "carrier_provenance", "z3_qflra_domain"):
        ok = res_T.gates[gname].passed and res_L.gates[gname].passed
        reason = f"T: {res_T.gates[gname].reason} | L: {res_L.gates[gname].reason}"
        gates[gname] = GateOutcome(ok, reason)

    # Gate 5 (+ QF_LRA sign verification): alloy alpha_th lookup & Ueda thermal strain sign law
    alphas = STAGE4D_MECH_ALPHA_TH if alpha_th_by_alloy is None else alpha_th_by_alloy
    const_errs: list[str] = []
    for alloy, expected_alpha in STAGE4D_MECH_ALPHA_TH.items():
        got = alphas.get(alloy)
        if got is None or abs(got - expected_alpha) > 1e-9:
            const_errs.append(f"{alloy} alpha_th={got} != MECH_ALLOYS[{alloy!r}].alpha_th ({expected_alpha:.2e})")

    # Verify Ueda thermal strain law over heated domain T_C in [100, 1875] degC via QF_LRA:
    # Standard: eps_th = sign * alpha * (T_C - 25.0)
    # Equivalent distributive form: eps_th = sign * alpha * T_C - sign * alpha * 25.0
    a_ref = alphas.get("S355", 1.25e-5)
    t_amb = 25.0
    if equivalent_distributive_form:
        # Express identically via intermediate term t_part = sign * a_ref * T_C
        sign_atoms = [
            LinearAtom((("T_C", 1.0),), ">=", 100.0),
            LinearAtom((("T_C", 1.0),), "<=", 1875.0),
            LinearAtom((("t_part", 1.0), ("T_C", -thermal_strain_sign * a_ref)), "==", 0.0),
            LinearAtom((("eps_th", 1.0), ("t_part", -1.0)), "==", -thermal_strain_sign * a_ref * t_amb),
            LinearAtom((("eps_th", 1.0),), "<=", 0.0),  # violation probe: heating must yield eps_th > 0
        ]
        sign_viol, used_backend = check_qflra(["T_C", "t_part", "eps_th"], sign_atoms, backend=backend)
    else:
        sign_atoms = [
            LinearAtom((("T_C", 1.0),), ">=", 100.0),
            LinearAtom((("T_C", 1.0),), "<=", 1875.0),
            LinearAtom((("eps_th", 1.0), ("T_C", -thermal_strain_sign * a_ref)), "==", -thermal_strain_sign * a_ref * t_amb),
            LinearAtom((("eps_th", 1.0),), "<=", 0.0),
        ]
        sign_viol, used_backend = check_qflra(["T_C", "eps_th"], sign_atoms, backend=backend)

    if sign_viol == "sat":
        const_errs.append(f"thermal-strain sign violation: heating T_C > 25 °C yielded eps_th <= 0 (sign={thermal_strain_sign})")
        gates["z3_qflra_domain"] = GateOutcome(
            False, f"{gates['z3_qflra_domain'].reason} | QF_LRA sign violation: eps_th <= 0 on heated zone"
        )

    if const_errs:
        gates["constitutive_law"] = GateOutcome(False, "; ".join(const_errs))
    else:
        gates["constitutive_law"] = GateOutcome(
            True,
            f"alloy-specific alpha_th verified ({alphas}) & Ueda thermal strain eps_th > 0 on heated zone",
        )

    return SeamVerificationResult(
        seam_name="seam_a_thermoforge_to_stage4d",
        passed=all(g.passed for g in gates.values()),
        backend=used_backend,
        gates=gates,
        diagnostics={"alphas": alphas, "thermal_strain_sign": thermal_strain_sign},
    )


def make_canonical_thermoforge_to_stage4d_adapters(
    *, equivalent_offset_rewrite: bool = False
) -> tuple[AffineAdapter, AffineAdapter]:
    """Build valid K->degC and m->mm adapters for Seam (a).

    When ``equivalent_offset_rewrite=True``, constructs ``T_C = (T_K - 293.15) + 20.0``,
    algebraically identical to ``T_K - 273.15`` (used for the false-positive control).
    """
    offset_val = (-293.15 + 20.0) if equivalent_offset_rewrite else -KELVIN_OFFSET
    temp_ad = AffineAdapter(
        name="thermoforge_K_to_stage4d_degC_equiv" if equivalent_offset_rewrite else "thermoforge_K_to_stage4d_degC",
        src_unit=UNITS["K"],
        dst_unit=UNITS["degC"],
        src_carrier="grid_3d_64x32x16",
        dst_carrier="hex8_nodal_25x17x9",
        src_provenance="thermoforge_3d_stefan_pde",
        dst_provenance="stage4d_elastoplastic_fem",
        custom_scale=1.0,
        custom_offset=offset_val,
    )
    len_ad = AffineAdapter(
        name="thermoforge_m_to_stage4d_mm",
        src_unit=UNITS["m"],
        dst_unit=UNITS["mm"],
        src_carrier="grid_3d_64x32x16",
        dst_carrier="hex8_nodal_25x17x9",
        src_provenance="thermoforge_3d_stefan_pde",
        dst_provenance="stage4d_elastoplastic_fem",
    )
    return temp_ad, len_ad


def verify_orig96_vs_mpm1800_seam(
    *,
    producer_provenance: str = "warp_3d_stefan_crop",
    consumer_provenance: str = "warp_3d_stefan_crop",
    adapter: AffineAdapter | None = None,
    backend: Literal["auto", "z3_py", "z3_cli", "python_fallback"] = "auto",
) -> SeamVerificationResult:
    """Seam (b): orig96 (``analytical_goldak_ellipsoid``) vs 1800 MPM (``warp_3d_stefan_crop``).

    Both share identical SI dimension ``K``, identical unit ``K``, identical 12x10x8 carrier, and
    overlapping temperature bounds, demonstrating that pure SI typing fails to block cross-domain
    leakage while the ``provenance`` gate blocks it pre-run.
    """
    src = PortSignature(
        name="T_crop_src",
        quantity="temperature",
        unit=UNITS["K"],
        carrier="voxel_crop_12x10x8",
        provenance=producer_provenance,
        bounds=(293.15, 4800.0),
    )
    dst = PortSignature(
        name="T_crop_stage4b",
        quantity="temperature",
        unit=UNITS["K"],
        carrier="voxel_crop_12x10x8",
        provenance=consumer_provenance,
        bounds=(293.15, 6000.0),
    )
    return verify_port_connection("seam_b_orig96_vs_mpm1800", src, dst, adapter=adapter, backend=backend)


def verify_al2219_phase_change_seam(
    *,
    T_solidus: float,
    T_liquidus: float,
    declared_unit: AffineUnit,
    source_name: str = "Al2219",
    backend: Literal["auto", "z3_py", "z3_cli", "python_fallback"] = "auto",
) -> SeamVerificationResult:
    """Seam (c): Al-2219 solidus/liquidus physical range contract in both K and degC.

    Canonical ASM Al-2219 reference: T_solidus = 543 °C (816.15 K), T_liquidus = 643 °C (916.15 K).
    Catches the pre-fix ``material.hpp`` bug (821 °C / 857 °C -> 1094.15 K / 1130.15 K).
    """
    gates: dict[GateName, GateOutcome] = {}
    used_backend = detect_qflra_backend() if backend == "auto" else backend

    # Gate 1: SI dimension must be temperature
    if declared_unit.dim == DIM_TEMP:
        gates["si_dimension"] = GateOutcome(True, f"SI temperature dimension verified ({declared_unit.symbol})")
    else:
        gates["si_dimension"] = GateOutcome(False, f"expected temperature dimension, got {declared_unit.dim}")

    # Gate 2: Unit must be an explicit temperature scale (K or degC)
    if declared_unit.symbol in ("K", "degC") and declared_unit.dim == DIM_TEMP:
        gates["affine_scale_unit"] = GateOutcome(True, f"explicit temperature unit {declared_unit.symbol}")
    else:
        gates["affine_scale_unit"] = GateOutcome(False, f"unsupported temperature unit {declared_unit.symbol}")

    gates["carrier_provenance"] = GateOutcome(True, f"material table provenance={source_name}")

    # Gate 4: Z3 QF_LRA physical envelope in canonical Kelvin:
    #   T_s_K = scale * T_solidus + offset in [800.0, 835.0] K  (526.85 .. 561.85 °C)
    #   T_l_K = scale * T_liquidus + offset in [900.0, 935.0] K (626.85 .. 661.85 °C; pure Al = 933.45 K)
    #   T_l_K - T_s_K >= 50.0 K  (mushy zone width ~100 K; catches corrupted 36 K gap too)
    #   T_s_K < T_l_K
    a, b = declared_unit.scale, declared_unit.offset
    atoms = [
        LinearAtom((("T_s_raw", 1.0),), "==", T_solidus),
        LinearAtom((("T_l_raw", 1.0),), "==", T_liquidus),
        LinearAtom((("T_s_K", 1.0), ("T_s_raw", -a)), "==", b),
        LinearAtom((("T_l_K", 1.0), ("T_l_raw", -a)), "==", b),
        LinearAtom((("T_s_K", 1.0),), ">=", 800.0),
        LinearAtom((("T_s_K", 1.0),), "<=", 835.0),
        LinearAtom((("T_l_K", 1.0),), ">=", 900.0),
        LinearAtom((("T_l_K", 1.0),), "<=", 935.0),
        LinearAtom((("T_l_K", 1.0), ("T_s_K", -1.0)), ">=", 50.0),
    ]
    verdict, used_backend = check_qflra(["T_s_raw", "T_l_raw", "T_s_K", "T_l_K"], atoms, backend=backend)
    ts_k = declared_unit.to_si(T_solidus)
    tl_k = declared_unit.to_si(T_liquidus)
    if verdict == "sat":
        gates["z3_qflra_domain"] = GateOutcome(
            True,
            f"QF_LRA Al-2219 physical range OK: {T_solidus:.2f}/{T_liquidus:.2f} {declared_unit.symbol} "
            f"= {ts_k:.2f}/{tl_k:.2f} K (dT={tl_k - ts_k:.1f} K)",
        )
    else:
        gates["z3_qflra_domain"] = GateOutcome(
            False,
            f"QF_LRA Al-2219 range violation: {T_solidus:.2f}/{T_liquidus:.2f} {declared_unit.symbol} "
            f"= {ts_k:.2f}/{tl_k:.2f} K outside ASM [800..835] / [900..935] K or dT={tl_k - ts_k:.1f} < 50 K",
        )

    # Gate 5: Strict ordering T_solidus < T_liquidus
    if T_solidus < T_liquidus and (tl_k - ts_k) >= 50.0:
        gates["constitutive_law"] = GateOutcome(True, f"solidus < liquidus (mushy width {tl_k - ts_k:.1f} K)")
    else:
        gates["constitutive_law"] = GateOutcome(
            False, f"invalid Al-2219 mushy interval: T_s={T_solidus}, T_l={T_liquidus} (dT={tl_k - ts_k:.1f} K)"
        )

    return SeamVerificationResult(
        seam_name=f"seam_c_al2219_{source_name}",
        passed=all(g.passed for g in gates.values()),
        backend=used_backend,
        gates=gates,
        diagnostics={
            "T_solidus": T_solidus,
            "T_liquidus": T_liquidus,
            "unit": declared_unit.symbol,
            "T_solidus_K": round(ts_k, 2),
            "T_liquidus_K": round(tl_k, 2),
        },
    )


def audit_material_hpp_file(
    header_path: Path,
    *,
    backend: Literal["auto", "z3_py", "z3_cli", "python_fallback"] = "auto",
) -> SeamVerificationResult:
    """Parse ``T_solidus`` / ``T_liquidus`` and unit comment from a C++ ``material.hpp`` file and verify."""
    text = header_path.read_text(encoding="utf-8")
    m_s = re.search(r"T_solidus\s*=\s*([0-9]+(?:\.[0-9]+)?)", text)
    m_l = re.search(r"T_liquidus\s*=\s*([0-9]+(?:\.[0-9]+)?)", text)
    if not m_s or not m_l:
        raise ValueError(f"Could not parse T_solidus / T_liquidus from {header_path}")
    unit = UNITS["degC"] if ("°C" in text or "T_celsius" in text or "degC" in text) else UNITS["K"]
    return verify_al2219_phase_change_seam(
        T_solidus=float(m_s.group(1)),
        T_liquidus=float(m_l.group(1)),
        declared_unit=unit,
        source_name=header_path.parent.parent.name,
        backend=backend,
    )


def verify_dvs0937_throat_seam(
    *,
    leg_floor_mm: float,
    leg_wall_mm: float,
    reported_throat_mm: float,
    producer_formula_tag: str = "dvs0937_min_leg_over_sqrt2",
    consumer_formula_tag: str = "dvs0937_min_leg_over_sqrt2",
    allow_proxy: bool = False,
    tol_mm: float = 0.05,
    backend: Literal["auto", "z3_py", "z3_cli", "python_fallback"] = "auto",
) -> SeamVerificationResult:
    """Seam (d): DVS-0937 fillet throat contract (exact right-angle throat vs wp_d3 area proxy).

    Exact DVS-0937 right-angle fillet throat: ``a = min(leg_floor, leg_wall) / sqrt(2)``.
    ``wp_d3_ai_welding_scientist.py`` computes an isosceles area proxy ``a = sqrt(A_melt)`` which
    agrees only when ``leg_floor == leg_wall`` and overestimates sagging asymmetric beads.
    """
    src = PortSignature(
        name="throat_mm",
        quantity="fillet_throat",
        unit=UNITS["mm"],
        carrier="station_scalar_dvs0937",
        provenance=producer_formula_tag,
        bounds=(0.5, 12.0),
        formula_tag=producer_formula_tag,
    )
    dst = PortSignature(
        name="throat_mm",
        quantity="fillet_throat",
        unit=UNITS["mm"],
        carrier="station_scalar_dvs0937",
        provenance=producer_formula_tag if allow_proxy else consumer_formula_tag,
        bounds=(0.5, 12.0),
        formula_tag=consumer_formula_tag,
        allow_proxy=allow_proxy,
    )
    res = verify_port_connection("seam_d_dvs0937_throat", src, dst, backend=backend)

    # Z3 QF_LRA check: exact DVS-0937 requires a <= leg_floor/sqrt(2) + tol AND a <= leg_wall/sqrt(2) + tol
    # AND a >= min(leg_floor, leg_wall)/sqrt(2) - tol.
    exact_throat = min(leg_floor_mm, leg_wall_mm) * INV_SQRT2
    err_mm = abs(reported_throat_mm - exact_throat)
    dvs_atoms = [
        LinearAtom((("a", 1.0),), "==", reported_throat_mm),
        LinearAtom((("lf", 1.0),), "==", leg_floor_mm),
        LinearAtom((("lw", 1.0),), "==", leg_wall_mm),
        LinearAtom((("a", 1.0), ("lf", -INV_SQRT2)), "<=", tol_mm),
        LinearAtom((("a", 1.0), ("lw", -INV_SQRT2)), "<=", tol_mm),
        LinearAtom((("a", 1.0),), ">=", exact_throat - tol_mm),
    ]
    qflra_ok, used_backend = check_qflra(["a", "lf", "lw"], dvs_atoms, backend=backend)
    if qflra_ok == "unsat" and not allow_proxy:
        res.gates["z3_qflra_domain"] = GateOutcome(
            False,
            f"QF_LRA DVS-0937 throat violation: reported a={reported_throat_mm:.4f} mm vs exact "
            f"min({leg_floor_mm:.2f}, {leg_wall_mm:.2f})/sqrt(2) = {exact_throat:.4f} mm (err={err_mm:.4f} mm > {tol_mm})",
        )
        res.gates["constitutive_law"] = GateOutcome(
            False,
            f"DVS-0937 identity |a - min(z1,z2)/sqrt(2)| = {err_mm:.4f} mm > {tol_mm:.2f} mm",
        )
    elif qflra_ok == "unsat" and allow_proxy:
        res.gates["z3_qflra_domain"] = GateOutcome(
            True,
            f"explicit proxy acknowledged (proxy a={reported_throat_mm:.4f} mm vs exact {exact_throat:.4f} mm)",
        )
        res.gates["constitutive_law"] = GateOutcome(
            True,
            f"proxy formula {producer_formula_tag} explicitly opted in (delta={err_mm:.4f} mm)",
        )
    else:
        res.gates["constitutive_law"] = GateOutcome(
            True,
            f"exact DVS-0937 throat law holds: |{reported_throat_mm:.4f} - {exact_throat:.4f}| = {err_mm:.5f} mm <= {tol_mm}",
        )

    res.backend = used_backend
    res.passed = all(g.passed for g in res.gates.values())
    res.diagnostics.update({
        "leg_floor_mm": leg_floor_mm,
        "leg_wall_mm": leg_wall_mm,
        "reported_throat_mm": round(reported_throat_mm, 4),
        "exact_throat_mm": round(exact_throat, 4),
        "err_mm": round(err_mm, 5),
        "allow_proxy": allow_proxy,
    })
    return res


# ---------------------------------------------------------------------------
# 6. Orthogonal Fault-Injection Control Suite & Per-Gate Detection Matrix
# ---------------------------------------------------------------------------
@dataclass
class FaultInjectionCaseResult:
    case_id: str
    fault_class: str
    expected_pass: bool
    actually_passed: bool
    control_ok: bool
    gate_status: dict[GateName, Literal["PASS", "CAUGHT"]]
    failed_gates: list[GateName]
    backend: str
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "fault_class": self.fault_class,
            "expected_pass": self.expected_pass,
            "actually_passed": self.actually_passed,
            "control_ok": self.control_ok,
            "gate_status": dict(self.gate_status),
            "failed_gates": list(self.failed_gates),
            "backend": self.backend,
            "summary": self.summary,
        }


def run_fault_injection_suite(
    *,
    backend: Literal["auto", "z3_py", "z3_cli", "python_fallback"] = "auto",
) -> dict[str, object]:
    """Run all orthogonal positive controls and fault injections, returning a per-gate matrix."""
    temp_ad, len_ad = make_canonical_thermoforge_to_stage4d_adapters(equivalent_offset_rewrite=False)
    temp_ad_eq, len_ad_eq = make_canonical_thermoforge_to_stage4d_adapters(equivalent_offset_rewrite=True)

    # Asymmetric sagging bead (e.g. failterm): floor=7.0 mm, wall=3.2 mm
    lf_asym, lw_asym = 7.0, 3.2
    area_asym = 0.5 * lf_asym * lw_asym
    throat_proxy_asym = math.sqrt(area_asym)  # wp_d3 isosceles proxy: leg=sqrt(2*A), throat=leg/sqrt(2)=sqrt(A)
    throat_exact_nom = min(5.2, 4.8) / math.sqrt(2.0)
    throat_equiv_nom = min(5.2 * INV_SQRT2, 4.8 * INV_SQRT2)  # algebraically identical rewrite

    # Faulty adapters that handle carrier/provenance resampling but drop affine offset or prefix scale:
    bad_affine_ad = AffineAdapter(
        name="faulty_drop_kelvin_offset",
        src_unit=UNITS["K"],
        dst_unit=UNITS["degC"],
        src_carrier="grid_3d_64x32x16",
        dst_carrier="hex8_nodal_25x17x9",
        src_provenance="thermoforge_3d_stefan_pde",
        dst_provenance="stage4d_elastoplastic_fem",
        custom_scale=1.0,
        custom_offset=0.0,  # Drops -273.15 K -> degC affine offset!
    )
    bad_scale_ad = AffineAdapter(
        name="faulty_drop_m_to_mm_scale",
        src_unit=UNITS["m"],
        dst_unit=UNITS["mm"],
        src_carrier="grid_3d_64x32x16",
        dst_carrier="hex8_nodal_25x17x9",
        src_provenance="thermoforge_3d_stefan_pde",
        dst_provenance="stage4d_elastoplastic_fem",
        custom_scale=1.0,  # Drops 1000x m -> mm prefix factor!
        custom_offset=0.0,
    )

    cases_spec: list[tuple[str, str, bool, SeamVerificationResult]] = [
        (
            "original",
            "positive_control",
            True,
            verify_thermoforge_to_stage4d_seam(
                temp_adapter=temp_ad,
                length_adapter=len_ad,
                alpha_th_by_alloy=dict(STAGE4D_MECH_ALPHA_TH),
                thermal_strain_sign=1.0,
                backend=backend,
            ),
        ),
        (
            "equivalent_rewrite",
            "false_positive_control",
            True,
            verify_thermoforge_to_stage4d_seam(
                temp_adapter=temp_ad_eq,
                length_adapter=len_ad_eq,
                alpha_th_by_alloy={"S355": 1.25e-5, "S960QL": 1.20e-5},
                thermal_strain_sign=1.0,
                equivalent_distributive_form=True,
                backend=backend,
            ),
        ),
        (
            "equivalent_rewrite_dvs",
            "false_positive_control",
            True,
            verify_dvs0937_throat_seam(
                leg_floor_mm=5.2,
                leg_wall_mm=4.8,
                reported_throat_mm=throat_equiv_nom,
                producer_formula_tag="dvs0937_min_leg_over_sqrt2",
                consumer_formula_tag="dvs0937_min_leg_over_sqrt2",
                backend=backend,
            ),
        ),
        (
            "affine_unit_mismatch",
            "fault_injection",
            False,
            verify_thermoforge_to_stage4d_seam(
                temp_adapter=bad_affine_ad,  # Resamples grid, but omits -273.15 K -> degC offset!
                length_adapter=len_ad,
                alpha_th_by_alloy=dict(STAGE4D_MECH_ALPHA_TH),
                backend=backend,
            ),
        ),
        (
            "scale_mismatch",
            "fault_injection",
            False,
            verify_thermoforge_to_stage4d_seam(
                temp_adapter=temp_ad,
                length_adapter=bad_scale_ad,  # Resamples grid, but omits 1000x m -> mm factor!
                alpha_th_by_alloy=dict(STAGE4D_MECH_ALPHA_TH),
                backend=backend,
            ),
        ),
        (
            "provenance_mismatch",
            "fault_injection",
            False,
            verify_orig96_vs_mpm1800_seam(
                producer_provenance="analytical_goldak_ellipsoid",
                consumer_provenance="warp_3d_stefan_crop",
                backend=backend,
            ),
        ),
        (
            "alloy_constant_hardcode",
            "fault_injection",
            False,
            verify_thermoforge_to_stage4d_seam(
                temp_adapter=temp_ad,
                length_adapter=len_ad,
                alpha_th_by_alloy={"S355": 1.22e-5, "S960QL": 1.22e-5},  # Pre-fix L328 bug!
                backend=backend,
            ),
        ),
        (
            "sign_flip",
            "fault_injection",
            False,
            verify_thermoforge_to_stage4d_seam(
                temp_adapter=temp_ad,
                length_adapter=len_ad,
                alpha_th_by_alloy=dict(STAGE4D_MECH_ALPHA_TH),
                thermal_strain_sign=-1.0,  # Flipped constitutive sign!
                backend=backend,
            ),
        ),
        (
            "dvs_law_mismatch",
            "fault_injection",
            False,
            verify_dvs0937_throat_seam(
                leg_floor_mm=lf_asym,
                leg_wall_mm=lw_asym,
                reported_throat_mm=throat_proxy_asym,
                producer_formula_tag="dvs0937_isosceles_area_proxy",
                consumer_formula_tag="dvs0937_min_leg_over_sqrt2",
                allow_proxy=False,
                backend=backend,
            ),
        ),
        (
            "al2219_kelvin_as_celsius",
            "fault_injection",
            False,
            verify_al2219_phase_change_seam(
                T_solidus=821.0,
                T_liquidus=857.0,
                declared_unit=UNITS["degC"],
                source_name="material_hpp_prefix_bug",
                backend=backend,
            ),
        ),
    ]

    results: list[FaultInjectionCaseResult] = []
    used_backend = ""
    for case_id, fclass, exp_pass, seam_res in cases_spec:
        used_backend = seam_res.backend
        gate_status: dict[GateName, Literal["PASS", "CAUGHT"]] = {
            g: ("PASS" if seam_res.gates[g].passed else "CAUGHT") for g in ALL_GATES
        }
        failed = seam_res.failed_gates()
        control_ok = (seam_res.passed == exp_pass)
        summary = "ALL GATES PASS" if not failed else "; ".join(f"{g}: {seam_res.gates[g].reason}" for g in failed)
        results.append(
            FaultInjectionCaseResult(
                case_id=case_id,
                fault_class=fclass,
                expected_pass=exp_pass,
                actually_passed=seam_res.passed,
                control_ok=control_ok,
                gate_status=gate_status,
                failed_gates=failed,
                backend=seam_res.backend,
                summary=summary,
            )
        )

    controls = [r for r in results if r.expected_pass]
    faults = [r for r in results if not r.expected_pass]
    pure_si_caught = sum(1 for r in faults if r.gate_status["si_dimension"] == "CAUGHT")
    per_gate_catches = {g: sum(1 for r in faults if r.gate_status[g] == "CAUGHT") for g in ALL_GATES}
    return {
        "backend": used_backend,
        "all_controls_ok": all(r.control_ok for r in results),
        "n_controls": len(controls),
        "controls_passed": sum(1 for r in controls if r.actually_passed),
        "false_positives": sum(1 for r in controls if not r.actually_passed),
        "n_faults": len(faults),
        "faults_caught": sum(1 for r in faults if not r.actually_passed),
        "missed_faults": sum(1 for r in faults if r.actually_passed),
        "pure_si_only_faults_caught": pure_si_caught,
        "per_gate_fault_catches": per_gate_catches,
        "reference_exact_dvs_nom_mm": round(throat_exact_nom, 4),
        "matrix": [r.to_dict() for r in results],
    }


def format_detection_matrix(report: dict[str, object]) -> str:
    """Format the per-gate fault-injection detection matrix as a compact ASCII table."""
    hdr = f"{'Case':<26} {'Exp':<5} {'Got':<6} {'SI':<6} {'Aff/Sc':<7} {'Prov':<6} {'QFLRA':<6} {'Law':<6}"
    lines = [
        f"Physics Interface Contract Fault-Injection Matrix (backend={report['backend']})",
        "-" * len(hdr),
        hdr,
        "-" * len(hdr),
    ]
    for row in report["matrix"]:  # type: ignore[index]
        gs = row["gate_status"]
        exp = "PASS" if row["expected_pass"] else "CATCH"
        got = "PASS" if row["actually_passed"] else "CAUGHT"
        lines.append(
            f"{row['case_id']:<26} {exp:<5} {got:<6} "
            f"{gs['si_dimension']:<6} {gs['affine_scale_unit']:<7} "
            f"{gs['carrier_provenance']:<6} {gs['z3_qflra_domain']:<6} {gs['constitutive_law']:<6}"
        )
    lines.append("-" * len(hdr))
    lines.append(
        f"Controls: {report['controls_passed']}/{report['n_controls']} PASS (FP={report['false_positives']}) | "
        f"Faults: {report['faults_caught']}/{report['n_faults']} CAUGHT (missed={report['missed_faults']}) | "
        f"Pure-SI-only catches: {report['pure_si_only_faults_caught']}/{report['n_faults']}"
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Welding Physics Interface Contract & Fault-Injection Verifier")
    ap.add_argument(
        "--backend",
        choices=["auto", "z3_py", "z3_cli", "python_fallback"],
        default="auto",
        help="QF_LRA solver backend (default: auto)",
    )
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    args = ap.parse_args()

    report = run_fault_injection_suite(backend=args.backend)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_detection_matrix(report))
    if not report["all_controls_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
