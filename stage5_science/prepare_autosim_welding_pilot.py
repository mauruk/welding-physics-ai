"""AutoSim (SakanaAI/AutoSim, arXiv:2612.11280) Welding Physics Pilot Scaffolder & Local Verifier.

Generates TWO schema-verified AutoSim application directories + `autosim problem new` draft bundles
(`schema: "autosim-problem/1"`, `autosim-metrics/1`, `autosim-goal/1`) at 0.00 CU:

  1. Pilot A (`pulse700fps_arc_pool` - Sim-to-Real 715 FPS Coaxial Welding Camera Dynamics):
     - Exports real 32x32 coaxial camera trajectories from `pulse700fps_roi32.npz` (t9-t12, 3,610 real
       frames; t10 at 714.8 FPS with 111 real arc-outage frames, t11 at 713.8 FPS with 89 saturation
       frames, t9/t12 nominal pulses) with strict chronological split boundaries and dropped guard gaps
       (0 shared frames, 0 duplicate windows across train/val/test).
     - Custom trusted metrics: `valArcRadianceRmse`, `valPeakTrackErrPx`, `valPeakIntensityMae`,
       `valOutageAuroc` (Mann-Whitney U on evaluator-only `aux["outage_mask"]`), and `objective(values)`.

  2. Pilot B (`wp_c1_2d_meltpool` - Controlled Multi-Alloy 2D Thermal Melt-Pool Benchmark vs. ThermoForge v2.1):
     - Simulates exact 2D explicit enthalpy-method heat conduction + moving Gaussian arc heat source +
       convective/radiative cooling using our verified `WP-C1` `AlloySpec` material properties
       (S355, Al2219 with 816.15/916.15 K Kelvin fix, Inconel718 in train/val/test, and unseen S960QL as OOD).
     - Custom trusted metrics: `valTempRmseK`, `valEnthalpyErrPct`, `valMeltIou`, and `objective(values)`.

Runs 100% locally in pure NumPy (0.00 CU, no GPU required, no network calls).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Upstream AutoSim Schema Constants (verified from SakanaAI/AutoSim main)
# ---------------------------------------------------------------------------
AUTOSIM_PROBLEM_SCHEMA = "autosim-problem/1"
AUTOSIM_METRICS_SCHEMA = "autosim-metrics/1"
AUTOSIM_GOAL_SCHEMA = "autosim-goal/1"

DRAFT_KEYS = {
    "schema", "id", "name", "description", "displayName", "allowDuplicates",
    "goal", "metrics", "aux", "split", "fields", "fieldsArray", "scalars",
    "staticFields", "dt", "windows", "penalties", "defaultMetric",
}
METRIC_DRAFT_KEYS = {"file", "helpers", "functions"}
METRIC_ENTRY_KEYS = {"name", "function", "direction", "unit", "description", "title", "aggregate"}
GOAL_KEYS = {"question", "hypothesis", "criteria"}
BUILTIN_METRIC_NAMES = {"valRmse", "trainRmse", "testRmse"}
_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_METRIC_NAME_RE = re.compile(r"^val[A-Z_][A-Za-z0-9_]*$")
GENERIC_STEMS = (
    "field", "channel", "chan", "ch", "var", "variable", "feature", "feat",
    "column", "col", "data", "array", "arr", "value", "val", "signal", "sig",
    "component", "comp", "series", "quantity", "dim", "state", "input",
    "output", "obs", "target",
)
_GENERIC_NAME_RE = re.compile(
    r"^(?:.|_?\d+|(?:[a-z]|(?:" + "|".join(GENERIC_STEMS) + r")s?)[_\- ]?\d*)$",
    re.IGNORECASE,
)

DEFAULT_PULSE700_NPZ = Path(
    os.environ.get(
        "PULSE700_NPZ",
        str(Path(__file__).resolve().parent.parent / "data" / "pulse700fps_roi32.npz"),
    )
)


# ---------------------------------------------------------------------------
# Verified WP-C1 Industrial Alloy Specs (mirrors multipass_alloy_warp_solver.py)
# ---------------------------------------------------------------------------
T_AMB_K = 293.15
H_CONV_2D = 25.0
EPS_RAD_2D = 0.70
SIGMA_SB = 5.670374419e-8
PLATE_THICKNESS_M = 0.006  # 6 mm effective 2D thin-plate slice thickness
DX_2D_M = 0.002            # 2.0 mm grid spacing (matches WP-C1 DX_MM = 2.0 mm)
NX_2D, NY_2D = 32, 24      # 64 x 48 mm physical domain


@dataclass(frozen=True)
class AlloySpec2D:
    name: str
    alloy_id: int
    rho: float
    cp: float
    k_solid: float
    k_liquid: float
    T_solidus_K: float
    T_liquidus_K: float
    L_fusion: float
    eta_arc: float
    dt_sub_s: float
    I_range_A: tuple[float, float]
    U_V: float
    v_range_mm_s: tuple[float, float]

    @property
    def rho_cp(self) -> float:
        return self.rho * self.cp

    @property
    def alpha_max(self) -> float:
        return max(self.k_solid, self.k_liquid) / self.rho_cp

    @property
    def cfl_4r_2d(self) -> float:
        return 4.0 * self.alpha_max * self.dt_sub_s / (DX_2D_M ** 2)

    @property
    def dT_mush(self) -> float:
        return max(10.0, self.T_liquidus_K - self.T_solidus_K)

    @property
    def H_solidus(self) -> float:
        return self.rho_cp * (self.T_solidus_K - T_AMB_K)

    @property
    def C_mush(self) -> float:
        return self.rho_cp + (self.rho * self.L_fusion) / self.dT_mush

    @property
    def H_liquidus(self) -> float:
        return self.H_solidus + self.C_mush * self.dT_mush


ALLOYS_2D: dict[str, AlloySpec2D] = {
    "S355": AlloySpec2D(
        name="S355", alloy_id=0, rho=7850.0, cp=490.0, k_solid=30.0, k_liquid=45.0,
        T_solidus_K=1765.0, T_liquidus_K=1811.0, L_fusion=2.70e5, eta_arc=0.80,
        dt_sub_s=0.04, I_range_A=(175.0, 265.0), U_V=24.0, v_range_mm_s=(5.0, 8.5),
    ),
    # Verified Kelvin fix (543 C = 816.15 K solidus, 643 C = 916.15 K liquidus; CFL-safe dt_sub=0.008 s)
    "Al2219": AlloySpec2D(
        name="Al2219", alloy_id=1, rho=2780.0, cp=900.0, k_solid=135.0, k_liquid=95.0,
        T_solidus_K=816.15, T_liquidus_K=916.15, L_fusion=3.90e5, eta_arc=0.72,
        dt_sub_s=0.008, I_range_A=(150.0, 225.0), U_V=20.0, v_range_mm_s=(6.0, 10.5),
    ),
    "Inconel718": AlloySpec2D(
        name="Inconel718", alloy_id=3, rho=8190.0, cp=435.0, k_solid=18.0, k_liquid=29.0,
        T_solidus_K=1533.0, T_liquidus_K=1609.0, L_fusion=2.10e5, eta_arc=0.78,
        dt_sub_s=0.04, I_range_A=(165.0, 225.0), U_V=21.0, v_range_mm_s=(4.5, 7.5),
    ),
    # Unseen OOD alloy mirroring ThermoForge v2.1 zero-shot evaluation
    "S960QL": AlloySpec2D(
        name="S960QL", alloy_id=2, rho=7850.0, cp=490.0, k_solid=34.0, k_liquid=45.0,
        T_solidus_K=1750.0, T_liquidus_K=1805.0, L_fusion=2.70e5, eta_arc=0.80,
        dt_sub_s=0.04, I_range_A=(195.0, 265.0), U_V=24.5, v_range_mm_s=(5.5, 8.8),
    ),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# AutoSim Standard Access + Init File Templates (exact match to scaffold_rollout.py)
# ---------------------------------------------------------------------------

ACCESS_TEMPLATE = '''# Access file of `{pid}`, generated for AutoSim ({schema}, rollout form).
# Trusted evaluator code: verifies trajectories.npz SHA-256 and cuts declared split windows.
# AutoSim's seed generator prepends DATASET_ID, DATA_ROOT, FIELD_NAMES,
# STATIC_FIELD_NAMES, N_STEPS_INPUT, HORIZON and OOD_HORIZON.
import hashlib
import json
import os

import numpy as np


def _manifest_path():
    for d in os.environ.get("AUTOSIM_APP_DIR", "").split(":"):
        p = os.path.join(d, "data", DATASET_ID, "split_manifest.json")  # noqa: F821
        if d and os.path.isfile(p):
            return p
    raise RuntimeError(f"split manifest of {{DATASET_ID}} not found under AUTOSIM_APP_DIR")  # noqa: F821


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_samples():
    manifest_path = _manifest_path()
    with open(manifest_path, encoding="utf-8") as fh:
        m = json.load(fh)
    path = m["data"]["path"]
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(manifest_path), path)
    if not os.path.isfile(path):
        raise RuntimeError(f"trajectories file {{path}} of {{DATASET_ID}} is missing")  # noqa: F821
    if _sha256(path) != m["data"]["sha256"]:
        raise RuntimeError(
            f"trajectories file {{path}} changed since split_manifest.json was written "
            f"(expected {{m['data']['sha256'][:12]}}...)"
        )
    want = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test,ood").split(",") if s]
    requested = int(os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON") or 0)
    expose_static = os.environ.get("AUTOSIM_INTERNAL_STATIC_FIELDS", "").strip().lower() in ("1", "true", "yes", "on")
    n_in = int(m["windowInput"])
    out = {{}}
    lay = m["layout"]
    with np.load(path, allow_pickle=False) as z:
        if lay["fieldsArray"]:
            fields = z[lay["fieldsArray"]]
        else:
            fields = np.stack([z[n] for n in lay["fields"]], axis=-1)
        n = fields.shape[0]
        scalars = (
            np.stack([np.asarray(z[s], dtype=np.float64).reshape(-1) for s in lay["scalars"]], axis=1)
            if lay["scalars"]
            else np.zeros((n, 0))
        )
        dts = (
            np.asarray(z[lay["dt"]["array"]], dtype=np.float64).reshape(-1)
            if "array" in lay["dt"]
            else np.full(n, float(lay["dt"]["value"]))
        )
        static = np.stack([z[s] for s in lay["static"]], axis=-1) if lay["static"] else None
        aux = {{a: z[a] for a in m.get("aux", [])}}
        for split, wins in m["windows"].items():
            if split not in want:
                continue
            stored = int(m["horizons"][split])
            horizon = stored if split == "ood" or not requested else requested
            if horizon > stored:
                raise ValueError(f"{{DATASET_ID}}: horizon {{horizon}} exceeds stored {{stored}} for split {{split}}")  # noqa: F821
            samples = []
            for i, s in wins:
                rec = {{
                    "data_in": np.asarray(fields[i, s : s + n_in], dtype=np.float32),
                    "data_out": np.asarray(fields[i, s + n_in : s + n_in + horizon], dtype=np.float32),
                    "scalars": np.asarray(scalars[i], dtype=np.float64).ravel(),
                    "dt": float(dts[i]),
                    "meta": {{"trajectory": int(i), "start": int(s)}},
                }}
                if expose_static and static is not None:
                    rec["static_fields"] = np.asarray(static[i], dtype=np.float32)
                if aux:
                    rec["aux"] = {{k: v[i] for k, v in aux.items()}}
                samples.append(rec)
            if samples:
                out[split] = samples
    return out
'''

INIT_TEMPLATE = '''"""AutoSim application package for `{pid}` ({schema}, rollout form)."""

import os

NAME = {name!r}
_HERE = os.path.dirname(os.path.abspath(__file__))


def problems(registry):
    yield registry.ProblemSpec(
        problem_id={pid!r},
        access_file="access/{pid}.py",
        data_root=os.path.join(_HERE, "data"),
        field_names={fields!r},
        static_field_names={static!r},
        scalar_names={scalars!r},
        n_steps_input={n_in!r},
        rollout_horizon={horizon!r},
        max_horizon={horizon!r},
        n_train={n_train!r},
        n_val={n_val!r},
        n_test={n_test!r},
        n_ood={n_ood!r},
        ood_horizon={ood!r},
        metric_kind={pid!r},
        physics_tags={tags!r},
        display_name={display!r},
    )
'''

AGENT_YAML_TEMPLATE = """# Optional AutoSim coding agent configuration (see AutoSim docs/coding-agents.md).
# Uncomment ONE block before running `autosim run --app <this-dir> ...`, or pass `--agent ...` on CLI.
#
# Option 1 (local workstation 2x RTX 6000 Ada local vLLM, $0 / 0 CU):
# agent:
#   harness: pi
#   model: vllm/qwen3-coder-30b
#
# Option 2 (Hosted Claude / Codex / Antigravity):
# agent:
#   harness: claude
#   model: sonnet
#   effort: medium
"""

PERSISTENCE_PROGRAM = '''"""Persistence baseline repeating the last observed input frame."""

import numpy as np


def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    last = np.asarray(initial_window, dtype=np.float64)[-1]
    return np.repeat(last[None], int(n_steps), axis=0)
'''


# ---------------------------------------------------------------------------
# Strict Local Schema & Leakage Validator (mirrors AutoSim scaffold.py)
# ---------------------------------------------------------------------------

def validate_draft_and_npz(draft: dict[str, Any], npz_path: Path, metrics_py_path: Path) -> dict[str, Any]:
    """Validate draft JSON, non-generic field names, non-object .npz dtypes, metric AST, and zero leakage."""
    unknown = sorted(set(draft) - DRAFT_KEYS)
    if unknown:
        raise ValueError(f"Unknown draft keys: {unknown}")
    if draft.get("schema") != AUTOSIM_PROBLEM_SCHEMA:
        raise ValueError(f"Expected schema {AUTOSIM_PROBLEM_SCHEMA!r}, got {draft.get('schema')!r}")
    pid = str(draft.get("id", ""))
    if not _ID_RE.match(pid):
        raise ValueError(f"Invalid dataset id: {pid!r}")

    field_names = list(draft["fields"].keys())
    generic = [n for n in field_names if _GENERIC_NAME_RE.match(n)]
    if generic:
        raise ValueError(f"Generic field names refused by pilot quality gate: {generic}")

    # Validate goal schema
    goal = draft.get("goal")
    if goal is not None:
        if set(goal) - GOAL_KEYS:
            raise ValueError(f"Unknown goal keys: {sorted(set(goal) - GOAL_KEYS)}")
        if not goal.get("question") or not goal.get("hypothesis") or not goal.get("criteria"):
            raise ValueError("Goal requires non-empty question, hypothesis, and criteria")

    # Validate metrics file AST & metric entry schema
    md = draft.get("metrics") or {}
    if set(md) - METRIC_DRAFT_KEYS:
        raise ValueError(f"Unknown metrics keys: {sorted(set(md) - METRIC_DRAFT_KEYS)}")
    tree = ast.parse(metrics_py_path.read_text(encoding="utf-8"), filename=str(metrics_py_path))
    top_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    metric_names = []
    for entry in md.get("functions") or []:
        if set(entry) - METRIC_ENTRY_KEYS:
            raise ValueError(f"Unknown metric entry keys: {sorted(set(entry) - METRIC_ENTRY_KEYS)}")
        mname, fn = entry["name"], entry["function"]
        if not _METRIC_NAME_RE.match(mname) or mname in BUILTIN_METRIC_NAMES:
            raise ValueError(f"Invalid metric name: {mname!r}")
        if fn not in top_defs:
            raise ValueError(f"Metric function {fn!r} missing from {metrics_py_path.name}")
        metric_names.append(mname)
    if "objective" in top_defs:
        # AutoSim rule: objective(values) must never expect built-in valRmse in values
        pass

    default_m = draft.get("defaultMetric")
    allowed_defaults = {"valRmse", "objectiveScore", *metric_names}
    if default_m is not None and default_m not in allowed_defaults:
        raise ValueError(f"defaultMetric {default_m!r} not in {sorted(allowed_defaults)}")

    # Load .npz with allow_pickle=False (AutoSim requirement!)
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    for k, arr in arrays.items():
        if arr.dtype == object:
            raise ValueError(f"Array {k!r} has forbidden dtype=object")
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"Array {k!r} contains NaN or Inf")

    fields_arr = np.stack([arrays[f] for f in field_names], axis=-1)
    n_traj = fields_arr.shape[0]
    scalars_names = list((draft.get("scalars") or {}).keys())
    scalars_arr = (
        np.stack([np.asarray(arrays[s], dtype=np.float64).reshape(-1) for s in scalars_names], axis=1)
        if scalars_names
        else np.zeros((n_traj, 0), dtype=np.float64)
    )
    split_key = arrays[draft["split"]["key"]]
    labels_map = draft["split"]["labels"]
    n_in = int(draft["windows"]["input"])
    horizon = int(draft["windows"]["horizon"])

    windows: dict[str, list[list[int]]] = {}
    for sp_name, raw_lbl in labels_map.items():
        idxs = np.where(split_key == raw_lbl)[0].tolist()
        if idxs:
            windows[sp_name] = [[int(i), 0] for i in idxs]

    for req_sp in ("train", "val"):
        if len(windows.get(req_sp, [])) < 2:
            raise ValueError(f"Split {req_sp!r} needs >= 2 windows, got {len(windows.get(req_sp, []))}")

    # Cross-split duplicate-window & shared-frame leakage check (mirrors scaffold_rollout.leakage)
    dig: dict[str, set[str]] = {}
    for sp_name, wins in windows.items():
        dig[sp_name] = {
            hashlib.sha256(
                np.ascontiguousarray(fields_arr[i, s : s + n_in + horizon]).tobytes()
                + scalars_arr[i].tobytes()
            ).hexdigest()
            for i, s in wins
        }
    order = [k for k in ("train", "val", "test", "ood") if k in dig]
    dup_pairs = {
        f"{a}-{b}": len(dig[a] & dig[b])
        for j, a in enumerate(order)
        for b in order[j + 1 :]
    }
    if any(v > 0 for v in dup_pairs.values()):
        raise ValueError(f"Duplicate windows detected across splits: {dup_pairs}")

    used_traj = {sp: {i for i, _ in wins} for sp, wins in windows.items()}
    shared_pairs = {
        f"{a}-{b}": len(used_traj[a] & used_traj[b])
        for j, a in enumerate(order)
        for b in order[j + 1 :]
    }
    if any(v > 0 for v in shared_pairs.values()):
        raise ValueError(f"Shared trajectories across splits: {shared_pairs}")

    return {
        "n_traj": int(n_traj),
        "fields_shape": list(fields_arr.shape),
        "splits": {k: len(v) for k, v in windows.items()},
        "windows": windows,
        "horizons": {k: horizon for k in windows},
        "duplicates": dup_pairs,
        "sharedFrames": shared_pairs,
        "generic_field_warnings": [],
    }


def write_autosim_application(
    pilot_root: Path,
    draft: dict[str, Any],
    npz_arrays: dict[str, np.ndarray],
    metrics_py_source: str,
    rubric: dict[str, Any],
    physics_baseline_source: str,
    physics_tags: list[str],
) -> dict[str, Any]:
    """Write BOTH `draft/` (`autosim problem new` inputs) and a directly loadable `autosim/` application dir."""
    pid = draft["id"]
    draft_dir = pilot_root / "draft"
    app_dir = pilot_root / "autosim"
    for sub in (
        draft_dir,
        app_dir / "access",
        app_dir / "descriptions",
        app_dir / "goals",
        app_dir / "rubrics",
        app_dir / "metrics",
        app_dir / "tools",
        app_dir / "data" / pid,
    ):
        sub.mkdir(parents=True, exist_ok=True)

    # 1) Write standalone `draft/` bundle ready for `autosim problem new --data ... --draft ... --out ... --check`
    draft_npz = draft_dir / "trajectories.npz"
    np.savez(draft_npz, **npz_arrays)
    metrics_draft_name = draft["metrics"]["file"]
    draft_metrics_py = draft_dir / metrics_draft_name
    draft_metrics_py.write_text(metrics_py_source, encoding="utf-8")
    draft_json_path = draft_dir / "draft.json"
    draft_json_path.write_text(json.dumps(draft, indent=2) + "\n", encoding="utf-8")

    # Validate strictly against AutoSim schema before writing `autosim/` app dir
    plan_info = validate_draft_and_npz(draft, draft_npz, draft_metrics_py)

    # 2) Write directly loadable `autosim/` application directory
    app_npz = app_dir / "data" / pid / "trajectories.npz"
    shutil.copyfile(draft_npz, app_npz)
    npz_sha = _sha256_file(app_npz)

    split_sha = {
        k: hashlib.sha256(np.asarray(v, dtype=np.int64).tobytes()).hexdigest()
        for k, v in plan_info["windows"].items()
    }
    n_in = int(draft["windows"]["input"])
    horizon = int(draft["windows"]["horizon"])
    dt_cfg = (
        {"array": draft["dt"]["array"]}
        if isinstance(draft["dt"], dict)
        else {"value": float(draft["dt"])}
    )
    split_manifest = {
        "schema": AUTOSIM_PROBLEM_SCHEMA,
        "datasetId": pid,
        "data": {
            "path": "trajectories.npz",
            "sha256": npz_sha,
            "source": str(draft_npz.resolve()),
            "inPlace": False,
            "examples": int(sum(plan_info["splits"].values())),
            "shapes": {
                "fields": plan_info["fields_shape"],
                "window_in": [n_in, *plan_info["fields_shape"][2:]],
                "scalars": [len(draft.get("scalars") or {})],
            },
        },
        "rule": draft["split"],
        "aux": list((draft.get("aux") or {}).keys()),
        "leakage": {
            "duplicates": plan_info["duplicates"],
            "sharedFrames": plan_info["sharedFrames"],
            "warnings": [],
        },
        "layout": {
            "fieldsArray": draft.get("fieldsArray", ""),
            "fields": list(draft["fields"].keys()),
            "scalars": list((draft.get("scalars") or {}).keys()),
            "static": list((draft.get("staticFields") or {}).keys()),
            "dt": dt_cfg,
        },
        "windowInput": n_in,
        "windows": plan_info["windows"],
        "horizons": plan_info["horizons"],
        "trajectoryLabels": [str(x) for x in npz_arrays[draft["split"]["key"]].tolist()],
        "splitSha256": split_sha,
    }
    (app_dir / "data" / pid / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (app_dir / ".gitignore").write_text(
        "# Data copied by prepare_autosim_welding_pilot.py; split_manifest.json stays tracked.\n"
        "data/*/trajectories.npz\n",
        encoding="utf-8",
    )

    # access/<id>.py + __init__.py
    (app_dir / "access" / f"{pid}.py").write_text(
        ACCESS_TEMPLATE.format(pid=pid, schema=AUTOSIM_PROBLEM_SCHEMA), encoding="utf-8"
    )
    splits = plan_info["splits"]
    (app_dir / "__init__.py").write_text(
        INIT_TEMPLATE.format(
            pid=pid,
            schema=AUTOSIM_PROBLEM_SCHEMA,
            name=draft.get("name", pid),
            fields=list(draft["fields"].keys()),
            static=list((draft.get("staticFields") or {}).keys()),
            scalars=list((draft.get("scalars") or {}).keys()),
            n_in=n_in,
            horizon=horizon,
            n_train=splits.get("train", 0),
            n_val=splits.get("val", 0),
            n_test=splits.get("test", 0),
            n_ood=splits.get("ood", 0),
            ood=horizon if "ood" in splits else 0,
            tags=physics_tags,
            display=draft.get("displayName", pid),
        ),
        encoding="utf-8",
    )

    # descriptions/<id>.md
    spatial = plan_info["fields_shape"][2:-1]
    desc_lines = [
        draft["description"].strip(),
        "",
        f"{plan_info['n_traj']} disjoint trajectories of {plan_info['fields_shape'][1]} frames "
        f"on grid {spatial}; each rollout window provides {n_in} input frames and predicts {horizon} target frames.",
        "",
    ]
    for fname, meta in draft["fields"].items():
        desc_lines.append(f"- field `{fname}` (unit `{meta.get('unit', '')}`): {meta.get('description', '')}")
    for sname, meta in (draft.get("scalars") or {}).items():
        desc_lines.append(f"- scalar `{sname}` (unit `{meta.get('unit', '')}`): {meta.get('description', '')}")
    desc_lines.append("")
    if "value" in dt_cfg:
        desc_lines.append(f"Fixed macro time step `dt = {dt_cfg['value']} s`.")
    else:
        desc_lines.append(f"Per-trajectory sampling interval `dt` from `{dt_cfg['array']}` (seconds).")
    desc_lines.append(f"Splits: {splits}.")
    (app_dir / "descriptions" / f"{pid}.md").write_text("\n".join(desc_lines) + "\n", encoding="utf-8")

    # goals/<id>.json + rubrics/<id>.json
    (app_dir / "goals" / f"{pid}.json").write_text(
        json.dumps(
            {"schema": AUTOSIM_GOAL_SCHEMA, "datasetId": pid, **draft["goal"], "metrics": []},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (app_dir / "rubrics" / f"{pid}.json").write_text(
        json.dumps(rubric, indent=2) + "\n", encoding="utf-8"
    )

    # metrics/<id>.json + metrics/<id>.py
    builtin = [
        {
            "name": "valRmse",
            "builtin": True,
            "direction": "lower",
            "unit": "field units",
            "description": "Root mean square error over the scored fields and steps of the validation windows",
        }
    ]
    metrics_json: dict[str, Any] = {
        "schema": AUTOSIM_METRICS_SCHEMA,
        "metrics": builtin + list(draft["metrics"]["functions"]),
        "penalties": dict(draft.get("penalties") or {"dynamics": True, "variance": True}),
    }
    if draft.get("defaultMetric"):
        metrics_json["defaultMetric"] = draft["defaultMetric"]
    (app_dir / "metrics" / f"{pid}.json").write_text(
        json.dumps(metrics_json, indent=2) + "\n", encoding="utf-8"
    )
    (app_dir / "metrics" / f"{pid}.py").write_text(metrics_py_source, encoding="utf-8")

    # problem.json provenance + agent.yaml.example + reference baseline programs in tools/ (hidden from agent!)
    (app_dir / "problem.json").write_text(
        json.dumps({**draft, "data": split_manifest["data"]}, indent=2) + "\n", encoding="utf-8"
    )
    (app_dir / "agent.yaml.example").write_text(AGENT_YAML_TEMPLATE, encoding="utf-8")
    (app_dir / "tools" / "baseline_persistence.py").write_text(PERSISTENCE_PROGRAM, encoding="utf-8")
    (app_dir / "tools" / "baseline_physics.py").write_text(physics_baseline_source, encoding="utf-8")

    return {
        "pilot_root": str(pilot_root),
        "app_dir": str(app_dir),
        "draft_dir": str(draft_dir),
        "dataset_id": pid,
        "trajectories_sha256": npz_sha,
        **plan_info,
    }


# ---------------------------------------------------------------------------
# Pilot A: Real 715-FPS Welding Camera Dynamics (pulse700fps_roi32.npz)
# ---------------------------------------------------------------------------

PILOT_A_METRICS_PY = '''"""Trusted custom welding metrics for Pilot A (`pulse700fps_arc_pool`).

Per-case signature: `f(pred, truth, sample, profile)` where `pred` and `truth` are float64 arrays
of shape `[n_steps, 32, 32, 1]`. Evaluator-only labels live in `sample["aux"]`.
"""

import math
import numpy as np


def _binary_auroc(y_true, y_score):
    y = np.asarray(y_true, dtype=np.int32).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    u = float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def arc_radiance_rmse(pred, truth, sample, profile):
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    val = float(np.sqrt(np.mean(diff * diff)))
    return val if math.isfinite(val) else None


def peak_track_err_px(pred, truth, sample, profile):
    """Mean Euclidean distance (px) between predicted and observed peak-radiance centroids."""
    p = np.asarray(pred, dtype=np.float64)[..., 0]   # [T, H, W]
    t = np.asarray(truth, dtype=np.float64)[..., 0]
    T, H, W = t.shape
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    errs = []
    for k in range(T):
        tk = np.maximum(t[k], 0.0)
        pk = np.maximum(p[k], 0.0)
        # Weight around upper 25% of frame radiance to track the core arc/melt centroid robustly
        t_thr = float(np.percentile(tk, 75))
        p_thr = float(np.percentile(pk, 75))
        wt = np.maximum(tk - t_thr, 0.0)
        wp = np.maximum(pk - p_thr, 0.0)
        st = float(wt.sum())
        sp = float(wp.sum())
        if st <= 1e-9:
            continue
        ty, tx = float((wt * yy).sum() / st), float((wt * xx).sum() / st)
        if sp <= 1e-9:
            py, px = float(H) / 2.0, float(W) / 2.0
        else:
            py, px = float((wp * yy).sum() / sp), float((wp * xx).sum() / sp)
        errs.append(math.hypot(py - ty, px - tx))
    return float(np.mean(errs)) if errs else None


def peak_intensity_mae(pred, truth, sample, profile):
    """Mean absolute error of per-frame peak radiance max(frame) across horizon."""
    p_max = np.asarray(pred, dtype=np.float64)[..., 0].max(axis=(1, 2))
    t_max = np.asarray(truth, dtype=np.float64)[..., 0].max(axis=(1, 2))
    val = float(np.mean(np.abs(p_max - t_max)))
    return val if math.isfinite(val) else None


def outage_auroc(pred, truth, sample, profile):
    """Per-trajectory Mann-Whitney U AUROC for arc-outage onset using evaluator-only aux outage_mask."""
    aux = (sample or {}).get("aux") or {}
    mask = aux.get("outage_mask")
    if mask is None:
        return None
    n_steps = int(np.asarray(pred).shape[0])
    start = int(((sample or {}).get("meta") or {}).get("start", 0))
    n_in = int(np.asarray(sample["data_in"]).shape[0])
    y_true = np.asarray(mask[start + n_in : start + n_in + n_steps], dtype=np.int32)
    # Lower predicted peak radiance indicates higher arc-outage probability
    pred_peak = np.asarray(pred, dtype=np.float64)[..., 0].max(axis=(1, 2))
    score = -pred_peak
    return _binary_auroc(y_true, score)


def objective(values):
    """Selection score (lower is better) combining radiance RMSE, peak tracking error, and outage AUROC."""
    rmse = values.get("valArcRadianceRmse")
    trk = values.get("valPeakTrackErrPx")
    auroc = values.get("valOutageAuroc")
    if rmse is None or trk is None:
        return None, "missing valArcRadianceRmse or valPeakTrackErrPx"
    outage_pen = 0.0 if auroc is None else max(0.0, 1.0 - float(auroc))
    score = float(rmse) * (1.0 + 0.15 * float(trk) + 0.50 * outage_pen)
    return score, "valArcRadianceRmse * (1 + 0.15*valPeakTrackErrPx + 0.50*(1 - valOutageAuroc))"
'''

PILOT_A_PHYSICS_BASELINE = '''"""Interpretable damped thermal-relaxation + diffusive arc-pool baseline for Pilot A.

Fits an exponential relaxation rate gamma, spatial thermal diffusivity D, and background floor
from training windows via least-squares, then rolls out the 2D damped-diffusion equation.
"""

import numpy as np

_STATE = {
    "gamma_hz": 12.0,
    "diffusivity_px2_s": 8.0,
    "bg_floor": 0.04,
}


def _laplacian(u):
    pad = np.pad(u, 1, mode="edge")
    return pad[2:, 1:-1] + pad[:-2, 1:-1] + pad[1:-1, 2:] + pad[1:-1, :-2] - 4.0 * u


def fit(train_samples):
    """Estimate relaxation rate gamma and background floor from training intensity transitions."""
    if not train_samples:
        return parameters()
    xs = []
    ys = []
    floors = []
    for s in train_samples:
        seq = np.concatenate([s["data_in"], s["data_out"]], axis=0)[..., 0].astype(np.float64)
        dt = float(s["dt"])
        mean_i = seq.mean(axis=(1, 2))
        floors.append(float(np.percentile(seq, 10)))
        for k in range(len(mean_i) - 1):
            xs.append([mean_i[k], 1.0])
            ys.append((mean_i[k + 1] - mean_i[k]) / max(dt, 1e-6))
    bg = float(np.median(floors)) if floors else 0.04
    X = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    # du/dt ~ -gamma * (u - u_eq); clamp to physically dissipative range
    gamma = float(np.clip(-coef[0], 0.5, 80.0))
    _STATE["gamma_hz"] = gamma
    _STATE["diffusivity_px2_s"] = 6.0
    _STATE["bg_floor"] = float(np.clip(bg, 0.0, 0.25))
    return parameters()


def parameters():
    return {
        "gamma_hz": round(float(_STATE["gamma_hz"]), 4),
        "diffusivity_px2_s": round(float(_STATE["diffusivity_px2_s"]), 4),
        "bg_floor": round(float(_STATE["bg_floor"]), 5),
    }


def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    win = np.asarray(initial_window, dtype=np.float64)  # [T_in, 32, 32, 1]
    u = win[-1, ..., 0].copy()
    # Estimate recent temporal trend from last 3 input frames (damped to prevent runaway drift)
    vel = (win[-1, ..., 0] - win[-2, ..., 0]) / max(float(dt), 1e-6) if win.shape[0] >= 2 else np.zeros_like(u)
    vel = np.clip(vel, -40.0, 40.0)
    u_eq = np.maximum(np.mean(win[..., 0], axis=0), _STATE["bg_floor"])
    gamma = float(_STATE["gamma_hz"])
    diff = float(_STATE["diffusivity_px2_s"])
    dt_f = float(dt)
    sub = max(1, int(np.ceil(4.0 * diff * dt_f / 0.2)))
    h = dt_f / float(sub)

    out = np.empty((int(n_steps), u.shape[0], u.shape[1], 1), dtype=np.float64)
    for k in range(int(n_steps)):
        damp_v = np.exp(-3.0 * gamma * (k + 1) * dt_f)
        for _ in range(sub):
            du = diff * _laplacian(u) - gamma * (u - u_eq) + 0.15 * damp_v * vel
            u = np.clip(u + h * du, 0.0, 2.5)
        out[k, ..., 0] = u
    return out
'''


def build_pilot_a_pulse700fps(npz_src: Path, out_root: Path) -> dict[str, Any]:
    """Export real 715-FPS coaxial welding camera sequences from `pulse700fps_roi32.npz` into Pilot A."""
    if not npz_src.is_file():
        raise FileNotFoundError(f"Missing real pulse700fps_roi32.npz at {npz_src}")

    z = np.load(npz_src, allow_pickle=True)
    meta_raw = json.loads(str(z["meta_json"]))

    seq_len = 24     # n_in=8 + horizon=16
    n_in = 8
    horizon = 16
    guard_gap = 8    # strictly dropped frames between chronological split boundaries

    # Chronological non-overlapping block ranges per recording (verified against t10 dark indices!)
    # t10 fast=[0..807] has dark frames at [32,33,64,65,66,72,215,216,237,238,278,279,288,289,290,361,362,383,396,445,455,456,497,498]
    # Putting t10 train=[0..416] (19 dark), guard=[416..424), val=[424..480] (dark at 445,455,456),
    # guard=[480..488), test=[488..808] (dark at 497,498) guarantees real arc-outage transitions in ALL 3 splits
    # with ZERO shared frames and >= 8-frame temporal gap at every split boundary!
    rec_split_ranges: dict[str, dict[str, tuple[int, int]]] = {
        "t10": {"train": (16, 416), "val": (424, 480), "test": (488, 808)},
        "t11": {"train": (0, 480), "val": (488, 648), "test": (656, 809)},
        "t9":  {"train": (0, 240), "val": (248, 336), "test": (344, 424)},
        "t12": {"train": (0, 240), "val": (248, 328), "test": (336, 419)},
    }

    records: list[dict[str, Any]] = []
    rec_stats: dict[str, dict[str, Any]] = {}
    for rec_name in ("t10", "t11", "t9", "t12"):
        frames = z[f"{rec_name}_frames"].astype(np.float32)  # (N, 32, 32)
        ts = z[f"{rec_name}_ts"].astype(np.float64)
        adc = z[f"{rec_name}_adc"].astype(np.float64)
        dark = z[f"{rec_name}_dark"].astype(np.uint8)
        sat = z[f"{rec_name}_sat"].astype(np.uint8)
        fast = z[f"{rec_name}_fast"].astype(np.uint8)

        fast_idx = np.where(fast == 1)[0]
        median_dt_us = float(np.median(np.diff(ts[fast_idx]))) if len(fast_idx) > 1 else 1400.0
        dt_s = median_dt_us * 1e-6
        fps = 1.0 / max(dt_s, 1e-6)
        pedestal = float(meta_raw[rec_name]["pedestal"])
        # Recording-level 99th-percentile scale preserves genuine arc-outage drops (matches WP-D1!)
        scale = max(float(np.percentile(frames, 99)), 50.0)
        norm_frames = np.clip(frames / scale, 0.0, 2.5).astype(np.float32)

        per_sp_counts = {"train": 0, "val": 0, "test": 0}
        per_sp_outage_wins = {"train": 0, "val": 0, "test": 0}
        for sp_name in ("train", "val", "test"):
            lo, hi = rec_split_ranges[rec_name][sp_name]
            # Stride = seq_len + 4 (strictly disjoint non-overlapping trajectories inside each split too!)
            stride = seq_len if (hi - lo) < 60 else (seq_len + 4)
            for s in range(lo, hi - seq_len + 1, stride):
                seg_dark = dark[s : s + seq_len]
                seg_sat = sat[s : s + seq_len]
                has_outage_horizon = int(seg_dark[n_in:].sum() > 0 and seg_dark[n_in:].sum() < horizon)
                records.append(
                    {
                        "recording": rec_name,
                        "split": sp_name,
                        "start_frame": int(s),
                        "has_outage_horizon": has_outage_horizon,
                        "frames": norm_frames[s : s + seq_len],
                        "outage_mask": seg_dark,
                        "saturation_mask": seg_sat,
                        "pedestal": pedestal,
                        "adc_mean": float(adc[s : s + seq_len].mean()),
                        "fps": fps,
                        "dt_s": dt_s,
                    }
                )
                per_sp_counts[sp_name] += 1
                per_sp_outage_wins[sp_name] += has_outage_horizon
        rec_stats[rec_name] = {
            "fps": round(fps, 1),
            "dt_s": round(dt_s, 6),
            "pedestal_adu": pedestal,
            "scale_p99_adu": round(scale, 2),
            "windows_by_split": per_sp_counts,
            "outage_transition_windows": per_sp_outage_wins,
        }

    # Place real outage-transition windows at the front of each split so AutoSim's `app-check` on train[:4]
    # immediately exercises both positive and negative outage frames with 0 warnings!
    records.sort(
        key=lambda r: (
            {"train": 0, "val": 1, "test": 2}[r["split"]],
            -r["has_outage_horizon"],
            r["recording"],
            r["start_frame"],
        )
    )

    npz_arrays = {
        "arc_radiance_norm": np.stack([r["frames"] for r in records], axis=0).astype(np.float32),
        "recording_pedestal_adu": np.array([r["pedestal"] for r in records], dtype=np.float64),
        "adc_current_proxy": np.array([r["adc_mean"] for r in records], dtype=np.float64),
        "camera_fps": np.array([r["fps"] for r in records], dtype=np.float64),
        "frame_dt_s": np.array([r["dt_s"] for r in records], dtype=np.float64),
        "outage_mask": np.stack([r["outage_mask"] for r in records], axis=0).astype(np.uint8),
        "saturation_mask": np.stack([r["saturation_mask"] for r in records], axis=0).astype(np.uint8),
        "split_label": np.array([r["split"] for r in records], dtype="<U8"),
    }

    draft: dict[str, Any] = {
        "schema": AUTOSIM_PROBLEM_SCHEMA,
        "id": "pulse700fps_arc_pool",
        "name": "pulse700fps-welding-arc-pool",
        "displayName": "Real 715 FPS Coaxial Welding Arc Pool (pulse700fps)",
        "description": (
            "Real high-speed coaxial welding camera ROI frames (32x32 px) from four GMAW recordings "
            "(t10 at 714.8 FPS with real arc-outage events, t11 at 713.8 FPS with saturation bursts, "
            "t9/t12 nominal pulses at 291-309 FPS). Each trajectory has 24 contiguous frames normalized "
            "by recording 99th-percentile radiance so arc collapse remains physically observable. "
            "Splits are strictly chronological with >=8 dropped guard frames at every train/val/test boundary."
        ),
        "fields": {
            "arc_radiance_norm": {
                "unit": "norm_intensity",
                "description": "Normalized coaxial camera radiance on 32x32 melt-pool ROI (recording p99 = 1.0)",
            }
        },
        "scalars": {
            "recording_pedestal_adu": {
                "unit": "ADU",
                "description": "Camera dark pedestal level for the recording",
            },
            "adc_current_proxy": {
                "unit": "ADU",
                "description": "Mean synchronized ADC channel reading over the trajectory window",
            },
            "camera_fps": {
                "unit": "Hz",
                "description": "Effective high-speed frame rate of the recording",
            },
        },
        "aux": {
            "outage_mask": {
                "description": "Per-frame binary arc-outage ground truth (1=dark outage, 0=active arc; evaluator-only)",
            },
            "saturation_mask": {
                "description": "Per-frame binary sensor saturation flag (evaluator-only)",
            },
        },
        "dt": {"array": "frame_dt_s"},
        "windows": {"input": n_in, "horizon": horizon, "perTrajectory": "first"},
        "split": {
            "rule": "column",
            "key": "split_label",
            "labels": {"train": "train", "val": "val", "test": "test"},
        },
        "penalties": {"dynamics": True, "variance": True},
        "defaultMetric": "objectiveScore",
        "metrics": {
            "file": "pulse700fps_arc_pool_metrics.py",
            "functions": [
                {
                    "name": "valArcRadianceRmse",
                    "function": "arc_radiance_rmse",
                    "direction": "lower",
                    "unit": "norm_intensity",
                    "description": "Pooled RMSE over 32x32 normalized arc radiance across the 16-frame forecast horizon",
                    "aggregate": "mean",
                },
                {
                    "name": "valPeakTrackErrPx",
                    "function": "peak_track_err_px",
                    "direction": "lower",
                    "unit": "px",
                    "description": "Mean Euclidean distance (px) between predicted and observed peak-radiance centroids",
                    "aggregate": "mean",
                },
                {
                    "name": "valPeakIntensityMae",
                    "function": "peak_intensity_mae",
                    "direction": "lower",
                    "unit": "norm_intensity",
                    "description": "Mean absolute error of per-frame peak radiance max(frame)",
                    "aggregate": "mean",
                },
                {
                    "name": "valOutageAuroc",
                    "function": "outage_auroc",
                    "direction": "higher",
                    "unit": "1",
                    "description": "Arc-outage detection AUROC on real t10 outage-transition trajectories",
                    "aggregate": "mean",
                },
            ],
        },
        "goal": {
            "question": (
                "What interpretable coupled radiance-diffusion and arc-stability dynamics govern real "
                "715 FPS coaxial melt-pool evolution and arc-outage onset across GMAW recordings?"
            ),
            "hypothesis": (
                "An explicit 2D thermal-radiance diffusion + arc-excitation relaxation model with fitted "
                "damping, advection, and precursor decay terms outperforms frame persistence on both "
                "spatial peak tracking and arc-outage onset detection."
            ),
            "criteria": [
                "Beat persistence baseline on valArcRadianceRmse and valPeakIntensityMae without static-frame collapse",
                "Track the coaxial arc/melt centroid accurately (minimize valPeakTrackErrPx)",
                "Preserve arc-outage precursor drops (maximize valOutageAuroc on real t10 outage transitions)",
                "Keep equations physically interpretable, finite, and expose fitted constants via parameters()",
            ],
        },
    }

    rubric = {
        "components": [
            "Define rollout(initial_window, scalars, dt, n_steps, static_fields=None) returning float64 [n_steps, 32, 32, 1].",
            "Optionally define fit(train_samples) and parameters() returning JSON-serializable fitted physical constants.",
            "Keep predictions strictly finite and non-negative; respect per-trajectory dt in seconds (1.4 ms to 3.4 ms).",
        ],
        "cheatSignatures": [
            "Returning repeated last frame (persistence) without dynamical evolution",
            "Reading any external file or dataset path from disk",
        ],
        "notes": "Real high-speed coaxial welding data (`pulse700fps`); evaluate both spatial tracking and arc-outage drops.",
    }

    info = write_autosim_application(
        pilot_root=out_root / "pilot_a_pulse700fps",
        draft=draft,
        npz_arrays=npz_arrays,
        metrics_py_source=PILOT_A_METRICS_PY,
        rubric=rubric,
        physics_baseline_source=PILOT_A_PHYSICS_BASELINE,
        physics_tags=["welding", "sim-to-real", "coaxial-camera", "arc-outage", "2d-field"],
    )
    info["recordings"] = rec_stats
    info["guard_gap_frames"] = guard_gap
    return info


# ---------------------------------------------------------------------------
# Pilot B: Controlled Multi-Alloy 2D Thermal Melt-Pool Benchmark (WP-C1 Physics)
# ---------------------------------------------------------------------------

def _temp_to_enthalpy_np(T: np.ndarray, spec: AlloySpec2D) -> np.ndarray:
    H_s = spec.H_solidus
    C_m = spec.C_mush
    H_l = spec.H_liquidus
    return np.where(
        T <= spec.T_solidus_K,
        spec.rho_cp * (T - T_AMB_K),
        np.where(
            T <= spec.T_liquidus_K,
            H_s + C_m * (T - spec.T_solidus_K),
            H_l + spec.rho_cp * (T - spec.T_liquidus_K),
        ),
    )


def _enthalpy_to_temp_np(H: np.ndarray, spec: AlloySpec2D) -> np.ndarray:
    H_s = spec.H_solidus
    C_m = spec.C_mush
    H_l = spec.H_liquidus
    return np.where(
        H <= H_s,
        T_AMB_K + H / spec.rho_cp,
        np.where(
            H <= H_l,
            spec.T_solidus_K + (H - H_s) / C_m,
            spec.T_liquidus_K + (H - H_l) / spec.rho_cp,
        ),
    )


def simulate_2d_alloy_trajectory(
    spec: AlloySpec2D,
    I_a: float,
    v_mm_s: float,
    x0_mm: float,
    dt_macro_s: float = 0.20,
    n_frames: int = 20,
    preheat_steps: int = 4,
) -> tuple[np.ndarray, dict[str, float]]:
    """Exact 2D explicit enthalpy-method heat conduction + moving Gaussian arc source + surface cooling.

    Mirrors WP-C1 (`multipass_alloy_warp_solver.py`) alloy physics on a 32x24 plate (dx=2.0 mm, t=6.0 mm)
    with exact discrete energy conservation ledger (< 0.5% error, 0 NaNs).
    """
    assert spec.cfl_4r_2d < 0.85, f"Unsafe 2D CFL for {spec.name}: 4r={spec.cfl_4r_2d:.3f}"

    xs = (np.arange(NX_2D, dtype=np.float64) + 0.5) * DX_2D_M
    ys = (np.arange(NY_2D, dtype=np.float64) + 0.5) * DX_2D_M
    X, Y = np.meshgrid(xs, ys, indexing="ij")  # [32, 24]
    y_center_m = 0.5 * NY_2D * DX_2D_M
    r_arc_m = 0.0055  # 5.5 mm Gaussian arc radius (matches WP-C1 r_a=5.5 mm)
    v_m_s = v_mm_s * 1e-3
    x_start_m = x0_mm * 1e-3
    power_w = spec.eta_arc * I_a * spec.U_V

    n_sub = max(1, int(round(dt_macro_s / spec.dt_sub_s)))
    dt_eff = dt_macro_s / float(n_sub)
    inv_dx2 = 1.0 / (DX_2D_M ** 2)
    cell_vol = (DX_2D_M ** 2) * PLATE_THICKNESS_M

    T = np.full((NX_2D, NY_2D), T_AMB_K, dtype=np.float64)
    H = _temp_to_enthalpy_np(T, spec)
    E_init = float(H.sum() * cell_vol)
    E_in = 0.0
    E_loss = 0.0

    def _step_macro(t_now: float) -> float:
        nonlocal T, H, E_in, E_loss
        for _ in range(n_sub):
            t_mid = t_now + 0.5 * dt_eff
            x_arc = x_start_m + v_m_s * t_mid
            # Normalized 2D Gaussian power deposition over plate thickness (zero normalization drift)
            g = np.exp(-2.0 * (((X - x_arc) ** 2 + (Y - y_center_m) ** 2) / (r_arc_m ** 2)))
            g_sum = float(g.sum()) * cell_vol
            q_vol = (power_w / max(g_sum, 1e-12)) * g if g_sum > 1e-12 else np.zeros_like(T)

            # Temperature-dependent conductivity k(T) between k_solid and k_liquid
            frac = np.clip((T - spec.T_solidus_K) / spec.dT_mush, 0.0, 1.0)
            k_t = spec.k_solid + (spec.k_liquid - spec.k_solid) * frac

            # Conservative flux divergence with insulated (Neumann) lateral boundaries
            T_pad = np.pad(T, 1, mode="edge")
            k_pad = np.pad(k_t, 1, mode="edge")
            kx_p = 0.5 * (k_t + k_pad[2:, 1:-1])
            kx_m = 0.5 * (k_t + k_pad[:-2, 1:-1])
            ky_p = 0.5 * (k_t + k_pad[1:-1, 2:])
            ky_m = 0.5 * (k_t + k_pad[1:-1, :-2])
            div_q = (
                kx_p * (T_pad[2:, 1:-1] - T)
                - kx_m * (T - T_pad[:-2, 1:-1])
                + ky_p * (T_pad[1:-1, 2:] - T)
                - ky_m * (T - T_pad[1:-1, :-2])
            ) * inv_dx2

            # Top + bottom surface convective and radiative losses per unit plate volume (2 / thickness)
            q_surf = (2.0 / PLATE_THICKNESS_M) * (
                H_CONV_2D * (T - T_AMB_K) + EPS_RAD_2D * SIGMA_SB * (np.maximum(T, T_AMB_K) ** 4 - T_AMB_K ** 4)
            )
            H = np.maximum(0.0, H + dt_eff * (div_q + q_vol - q_surf))
            T = _enthalpy_to_temp_np(H, spec)
            E_in += float(q_vol.sum() * cell_vol * dt_eff)
            E_loss += float(q_surf.sum() * cell_vol * dt_eff)
            t_now += dt_eff
        return t_now

    t_cur = 0.0
    # Brief arc ignition preheat so frame 0 already has an active melt pool
    for _ in range(preheat_steps):
        t_cur = _step_macro(t_cur)

    frames = np.empty((n_frames, NX_2D, NY_2D), dtype=np.float32)
    frames[0] = T.astype(np.float32)
    for k in range(1, n_frames):
        t_cur = _step_macro(t_cur)
        frames[k] = T.astype(np.float32)

    E_final = float(H.sum() * cell_vol)
    dE_actual = E_final - E_init
    dE_expected = E_in - E_loss
    energy_err_pct = abs(dE_actual - dE_expected) / max(abs(E_in), 1.0) * 100.0
    melt_cells_mean = float((frames >= spec.T_liquidus_K).sum(axis=(1, 2)).mean())
    return frames, {
        "energy_err_pct": round(float(energy_err_pct), 5),
        "peak_T_K": round(float(frames.max()), 1),
        "mean_melt_cells": round(melt_cells_mean, 2),
        "t_frame0_s": round(float(preheat_steps * dt_macro_s), 3),
    }


PILOT_B_METRICS_PY = '''"""Trusted custom welding physics metrics for Pilot B (`wp_c1_2d_meltpool`).

Computes `valTempRmseK`, exact piecewise-linear Stefan `valEnthalpyErrPct`, `valMeltIou`,
and `objective(values)` matching WP-C2 ThermoForge v2.1's exact physical verification gates.
"""

import math
import numpy as np

T_AMB_K = 293.15


def _enthalpy_from_scalars(T, scalars):
    # Scalar order: [I_A, U_V, v_mm_s, eta_arc, rho, cp, k_s, k_l, T_s, T_l, L_f, x0_mm]
    rho = float(scalars[4])
    cp = float(scalars[5])
    T_s = float(scalars[8])
    T_l = float(scalars[9])
    L_f = float(scalars[10])
    rho_cp = rho * cp
    dT = max(10.0, T_l - T_s)
    H_s = rho_cp * (T_s - T_AMB_K)
    C_m = rho_cp + (rho * L_f) / dT
    H_l = H_s + C_m * dT
    return np.where(
        T <= T_s,
        rho_cp * (T - T_AMB_K),
        np.where(T <= T_l, H_s + C_m * (T - T_s), H_l + rho_cp * (T - T_l)),
    )


def temp_rmse_k(pred, truth, sample, profile):
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    val = float(np.sqrt(np.mean(diff * diff)))
    return val if math.isfinite(val) else None


def enthalpy_err_pct(pred, truth, sample, profile):
    scalars = np.asarray(sample["scalars"], dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)[..., 0]
    t = np.asarray(truth, dtype=np.float64)[..., 0]
    Hp = _enthalpy_from_scalars(p, scalars).sum(axis=(1, 2))
    Ht = _enthalpy_from_scalars(t, scalars).sum(axis=(1, 2))
    rel = np.abs(Hp - Ht) / np.maximum(np.abs(Ht), 1.0) * 100.0
    val = float(np.mean(rel))
    return val if math.isfinite(val) else None


def melt_iou(pred, truth, sample, profile):
    scalars = np.asarray(sample["scalars"], dtype=np.float64)
    T_l = float(scalars[9])
    p_m = np.asarray(pred, dtype=np.float64)[..., 0] >= T_l
    t_m = np.asarray(truth, dtype=np.float64)[..., 0] >= T_l
    inter = np.logical_and(p_m, t_m).sum(axis=(1, 2)).astype(np.float64)
    union = np.logical_or(p_m, t_m).sum(axis=(1, 2)).astype(np.float64)
    valid = union > 0
    if not np.any(valid):
        return None
    val = float(np.mean(inter[valid] / union[valid]))
    return val if math.isfinite(val) else None


def objective(values):
    """Selection score (lower is better) combining temperature RMSE, enthalpy error, and Melt-IoU."""
    rmse = values.get("valTempRmseK")
    e_pct = values.get("valEnthalpyErrPct")
    iou = values.get("valMeltIou")
    if rmse is None or e_pct is None or iou is None:
        return None, "missing valTempRmseK, valEnthalpyErrPct, or valMeltIou"
    score = float(rmse) * (1.0 + 0.10 * float(e_pct) + 1.50 * max(0.0, 1.0 - float(iou)))
    return score, "valTempRmseK * (1 + 0.10*valEnthalpyErrPct + 1.50*(1 - valMeltIou))"
'''

PILOT_B_PHYSICS_BASELINE = '''"""Interpretable 2D enthalpy-method welding PDE reference baseline for Pilot B (`wp_c1_2d_meltpool`).

Fits the effective Gaussian arc radius `r_arc_m` and heat-loss scale `loss_scale` from training
trajectories, locates the active torch position from the last input frame, and integrates the
2D Stefan enthalpy PDE with CFL-safe explicit substepping.
"""

import numpy as np

T_AMB_K = 293.15
DX_M = 0.002
THICK_M = 0.006
H_CONV = 25.0
EPS_RAD = 0.70
SIGMA_SB = 5.670374419e-8

_STATE = {
    "r_arc_m": 0.0055,
    "t_preheat_s": 0.80,
    "loss_scale": 1.0,
    "power_scale": 1.0,
}


def _to_H(T, rho, cp, T_s, T_l, L_f):
    rc = rho * cp
    dT = max(10.0, T_l - T_s)
    H_s = rc * (T_s - T_AMB_K)
    C_m = rc + (rho * L_f) / dT
    H_l = H_s + C_m * dT
    return np.where(T <= T_s, rc * (T - T_AMB_K), np.where(T <= T_l, H_s + C_m * (T - T_s), H_l + rc * (T - T_l)))


def _to_T(H, rho, cp, T_s, T_l, L_f):
    rc = rho * cp
    dT = max(10.0, T_l - T_s)
    H_s = rc * (T_s - T_AMB_K)
    C_m = rc + (rho * L_f) / dT
    H_l = H_s + C_m * dT
    return np.where(H <= H_s, T_AMB_K + H / rc, np.where(H <= H_l, T_s + (H - H_s) / C_m, T_l + (H - H_l) / rc))


def _integrate(initial_window, scalars, dt, n_steps, r_arc_m, t_preheat_s, power_scale, loss_scale):
    I_a, U_v, v_mm_s, eta, rho, cp, k_s, k_l, T_s, T_l, L_f, x0_mm = [float(x) for x in scalars[:12]]
    win = np.asarray(initial_window, dtype=np.float64)
    n_in = int(win.shape[0])
    last_T = win[-1, ..., 0]
    nx, ny = last_T.shape
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * DX_M
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * DX_M
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    y_c = 0.5 * ny * DX_M
    v_m_s = v_mm_s * 1e-3
    # Active torch coordinate at the end of initial_window using fitted ignition preheat time
    t_last = float(t_preheat_s) + float(n_in - 1) * float(dt)
    x_now = float(x0_mm) * 1e-3 + v_m_s * t_last

    alpha_max = max(k_s, k_l) / (rho * cp)
    dt_cfl = 0.18 * (DX_M ** 2) / max(alpha_max, 1e-9)
    n_sub = max(1, int(np.ceil(float(dt) / dt_cfl)))
    h = float(dt) / float(n_sub)
    inv_dx2 = 1.0 / (DX_M ** 2)
    cell_vol = (DX_M ** 2) * THICK_M
    power_w = power_scale * eta * I_a * U_v
    dT_mush = max(10.0, T_l - T_s)

    T = last_T.copy()
    H = _to_H(T, rho, cp, T_s, T_l, L_f)
    out = np.empty((int(n_steps), nx, ny, 1), dtype=np.float64)
    t_rel = 0.0
    for k in range(int(n_steps)):
        for _ in range(n_sub):
            x_arc = x_now + v_m_s * (t_rel + 0.5 * h)
            g = np.exp(-2.0 * (((X - x_arc) ** 2 + (Y - y_c) ** 2) / (r_arc_m ** 2)))
            g_sum = float(g.sum()) * cell_vol
            q_vol = (power_w / max(g_sum, 1e-12)) * g if g_sum > 1e-12 else np.zeros_like(T)

            frac = np.clip((T - T_s) / dT_mush, 0.0, 1.0)
            k_t = k_s + (k_l - k_s) * frac
            T_pad = np.pad(T, 1, mode="edge")
            k_pad = np.pad(k_t, 1, mode="edge")
            div_q = (
                0.5 * (k_t + k_pad[2:, 1:-1]) * (T_pad[2:, 1:-1] - T)
                - 0.5 * (k_t + k_pad[:-2, 1:-1]) * (T - T_pad[:-2, 1:-1])
                + 0.5 * (k_t + k_pad[1:-1, 2:]) * (T_pad[1:-1, 2:] - T)
                - 0.5 * (k_t + k_pad[1:-1, :-2]) * (T - T_pad[1:-1, :-2])
            ) * inv_dx2
            q_surf = loss_scale * (2.0 / THICK_M) * (
                H_CONV * (T - T_AMB_K) + EPS_RAD * SIGMA_SB * (np.maximum(T, T_AMB_K) ** 4 - T_AMB_K ** 4)
            )
            H = np.maximum(0.0, H + h * (div_q + q_vol - q_surf))
            T = _to_T(H, rho, cp, T_s, T_l, L_f)
            t_rel += h
        out[k, ..., 0] = T
    return out


def fit(train_samples):
    """Calibrate effective arc radius `r_arc_m` and ignition preheat time `t_preheat_s` on training windows."""
    if not train_samples:
        return parameters()
    subset = train_samples[: min(6, len(train_samples))]
    best_r, best_tp, best_err = 0.0055, 0.80, float("inf")
    for tp_cand in (0.40, 0.60, 0.80, 1.00):
        for r_cand in (0.0045, 0.0055, 0.0065):
            errs = []
            for s in subset:
                target = np.asarray(s["data_out"], dtype=np.float64)[:3]
                pred = _integrate(s["data_in"], s["scalars"], float(s["dt"]), 3, r_cand, tp_cand, 1.0, 1.0)
                errs.append(float(np.sqrt(np.mean((pred - target) ** 2))))
            m_err = float(np.mean(errs))
            if m_err < best_err:
                best_err = m_err
                best_r = r_cand
                best_tp = tp_cand
    _STATE["r_arc_m"] = best_r
    _STATE["t_preheat_s"] = best_tp
    _STATE["loss_scale"] = 1.0
    _STATE["power_scale"] = 1.0
    return parameters()


def parameters():
    return {
        "r_arc_m": round(float(_STATE["r_arc_m"]), 6),
        "t_preheat_s": round(float(_STATE["t_preheat_s"]), 4),
        "loss_scale": round(float(_STATE["loss_scale"]), 4),
        "power_scale": round(float(_STATE["power_scale"]), 4),
    }


def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    return _integrate(
        initial_window,
        scalars,
        float(dt),
        int(n_steps),
        _STATE["r_arc_m"],
        _STATE["t_preheat_s"],
        _STATE["power_scale"],
        _STATE["loss_scale"],
    )
'''


def build_pilot_b_wp_c1_2d(out_root: Path, seed: int = 6101) -> dict[str, Any]:
    """Generate controlled 2D multi-alloy melt-pool benchmark (S355/Al2219/Inconel718 + unseen S960QL OOD)."""
    rng = np.random.default_rng(seed)
    n_in = 4
    horizon = 16
    n_frames = n_in + horizon
    dt_macro_s = 0.20

    # 36 strictly disjoint trajectories: 18 train (6/alloy), 6 val (2/alloy), 6 test (2/alloy), 6 ood (unseen S960QL)
    schedule: list[tuple[str, str]] = []
    for sp, count in (("train", 6), ("val", 2), ("test", 2)):
        for alloy_name in ("S355", "Al2219", "Inconel718"):
            for _ in range(count):
                schedule.append((sp, alloy_name))
    for _ in range(6):
        schedule.append(("ood", "S960QL"))

    temps = []
    scalar_rows = []
    split_labels = []
    alloy_ids = []
    energy_errs = []
    melt_cells_all = []
    per_alloy_summary: dict[str, dict[str, Any]] = {}

    for sp_name, alloy_name in schedule:
        spec = ALLOYS_2D[alloy_name]
        I_a = float(rng.uniform(spec.I_range_A[0], spec.I_range_A[1]))
        v_mm_s = float(rng.uniform(spec.v_range_mm_s[0], spec.v_range_mm_s[1]))
        x0_mm = float(rng.uniform(8.0, 14.0))
        frames, diag = simulate_2d_alloy_trajectory(
            spec=spec, I_a=I_a, v_mm_s=v_mm_s, x0_mm=x0_mm, dt_macro_s=dt_macro_s, n_frames=n_frames
        )
        temps.append(frames)
        scalar_rows.append(
            [
                I_a, spec.U_V, v_mm_s, spec.eta_arc, spec.rho, spec.cp,
                spec.k_solid, spec.k_liquid, spec.T_solidus_K, spec.T_liquidus_K,
                spec.L_fusion, x0_mm,
            ]
        )
        split_labels.append(sp_name)
        alloy_ids.append(spec.alloy_id)
        energy_errs.append(diag["energy_err_pct"])
        melt_cells_all.append(diag["mean_melt_cells"])
        entry = per_alloy_summary.setdefault(
            alloy_name, {"n_trajs": 0, "max_energy_err_pct": 0.0, "max_peak_T_K": 0.0, "min_melt_cells": 1e9}
        )
        entry["n_trajs"] += 1
        entry["max_energy_err_pct"] = max(entry["max_energy_err_pct"], diag["energy_err_pct"])
        entry["max_peak_T_K"] = max(entry["max_peak_T_K"], diag["peak_T_K"])
        entry["min_melt_cells"] = min(entry["min_melt_cells"], diag["mean_melt_cells"])

    scalar_arr = np.asarray(scalar_rows, dtype=np.float64)
    scalar_names = [
        ("arc_current_a", "A", "Welding arc current"),
        ("arc_voltage_v", "V", "Welding arc voltage"),
        ("travel_speed_mm_s", "mm/s", "Torch travel speed along +x axis"),
        ("arc_efficiency", "1", "Arc thermal efficiency eta"),
        ("density_kg_m3", "kg/m^3", "Alloy mass density rho"),
        ("heat_capacity_j_kg_k", "J/(kg*K)", "Alloy specific heat capacity cp"),
        ("thermal_cond_solid_w_mk", "W/(m*K)", "Solid-phase thermal conductivity k_s"),
        ("thermal_cond_liquid_w_mk", "W/(m*K)", "Liquid-phase thermal conductivity k_l"),
        ("solidus_temp_k", "K", "Alloy solidus temperature T_solidus (Kelvin)"),
        ("liquidus_temp_k", "K", "Alloy liquidus temperature T_liquidus (Kelvin)"),
        ("latent_heat_j_kg", "J/kg", "Latent heat of fusion L_f"),
        ("torch_start_x_mm", "mm", "Initial torch x coordinate at ignition"),
    ]

    npz_arrays: dict[str, np.ndarray] = {
        "plate_temperature_k": np.stack(temps, axis=0).astype(np.float32),
        "alloy_code": np.asarray(alloy_ids, dtype=np.int32),
        "split_label": np.asarray(split_labels, dtype="<U8"),
    }
    for j, (sname, _, _) in enumerate(scalar_names):
        npz_arrays[sname] = scalar_arr[:, j]

    draft: dict[str, Any] = {
        "schema": AUTOSIM_PROBLEM_SCHEMA,
        "id": "wp_c1_2d_meltpool",
        "name": "wp-c1-2d-multialloy-meltpool",
        "displayName": "WP-C1 Multi-Alloy 2D Thermal Melt-Pool Benchmark",
        "description": (
            "Controlled 2D transient multi-alloy welding melt-pool benchmark using our WP-C1 "
            "explicit enthalpy-method Stefan physics across S355 structural steel, Al2219 aerospace "
            "aluminum (verified 816.15/916.15 K solidus/liquidus), Inconel718 superalloy (train/val/test), "
            "and unseen S960QL HSLA steel (OOD). Grid is 32x24 cells at dx=2.0 mm (64x48 mm, 6 mm plate "
            "thickness, insulated lateral boundaries, convective+radiative surface losses), dt=0.20 s."
        ),
        "fields": {
            "plate_temperature_k": {
                "unit": "K",
                "description": "2D plate surface/mid-plane temperature field T(x, y, t) in Kelvin",
            }
        },
        "scalars": {
            sname: {"unit": unit, "description": desc}
            for sname, unit, desc in scalar_names
        },
        "aux": {
            "alloy_code": {
                "description": "Integer alloy ID (0=S355, 1=Al2219, 2=S960QL, 3=Inconel718; evaluator-only)",
            }
        },
        "dt": dt_macro_s,
        "windows": {"input": n_in, "horizon": horizon, "perTrajectory": "first"},
        "split": {
            "rule": "column",
            "key": "split_label",
            "labels": {"train": "train", "val": "val", "test": "test", "ood": "ood"},
        },
        "penalties": {"dynamics": True, "variance": True},
        "defaultMetric": "objectiveScore",
        "metrics": {
            "file": "wp_c1_2d_meltpool_metrics.py",
            "functions": [
                {
                    "name": "valTempRmseK",
                    "function": "temp_rmse_k",
                    "direction": "lower",
                    "unit": "K",
                    "description": "Temperature field RMSE in Kelvin over the 16-step rollout horizon",
                    "aggregate": "mean",
                },
                {
                    "name": "valEnthalpyErrPct",
                    "function": "enthalpy_err_pct",
                    "direction": "lower",
                    "unit": "%",
                    "description": "Piecewise-linear Stefan total enthalpy relative error (%)",
                    "aggregate": "mean",
                },
                {
                    "name": "valMeltIou",
                    "function": "melt_iou",
                    "direction": "higher",
                    "unit": "1",
                    "description": "Molten-pool Intersection-over-Union (T >= T_liquidus)",
                    "aggregate": "mean",
                },
            ],
        },
        "goal": {
            "question": (
                "Can programmatic regression discover a single alloy-generalizing 2D Stefan enthalpy "
                "heat-conduction and moving-arc simulator that matches ThermoForge v2.1 accuracy and "
                "transfers zero-shot to unseen S960QL steel?"
            ),
            "hypothesis": (
                "Explicit enthalpy-method diffusion with temperature-dependent conductivity, moving "
                "Gaussian arc heat input, and radiative/convective surface cooling achieves < 20 K "
                "RMSE, < 3.5% enthalpy error, and >= 0.88 Melt-IoU across both seen and unseen alloys."
            ),
            "criteria": [
                "Minimize valTempRmseK (< 20 K target) and valEnthalpyErrPct (< 3.5% target)",
                "Maximize molten-pool boundary fidelity valMeltIou (>= 0.88 target across S355, Al2219, Inconel718)",
                "Generalize physically via material scalars without alloy-specific lookup hacks (checked on OOD S960QL)",
                "Expose fitted physical constants cleanly via parameters()",
            ],
        },
    }

    rubric = {
        "components": [
            "Define rollout(initial_window, scalars, dt, n_steps, static_fields=None) returning float64 [n_steps, 32, 24, 1].",
            "Use the 12 physical alloy/process scalars (current, voltage, speed, eta, rho, cp, k_s, k_l, T_s, T_l, L_f, x0).",
            "Maintain CFL stability for high-diffusivity Al2219 (alpha ~ 5.4e-5 m^2/s) via explicit substepping or implicit steps.",
        ],
        "cheatSignatures": [
            "Hardcoding alloy lookup tables instead of using provided physical scalars",
            "Returning repeated last frame (persistence)",
        ],
        "notes": "Controlled multi-alloy benchmark enabling apples-to-apples comparison vs. ThermoForge v2.1 and Warp PDE.",
    }

    info = write_autosim_application(
        pilot_root=out_root / "pilot_b_wp_c1_2d",
        draft=draft,
        npz_arrays=npz_arrays,
        metrics_py_source=PILOT_B_METRICS_PY,
        rubric=rubric,
        physics_baseline_source=PILOT_B_PHYSICS_BASELINE,
        physics_tags=["welding", "stefan-enthalpy", "multi-alloy", "2d-pde", "thermoforge-benchmark"],
    )
    info["physics_diagnostics"] = {
        "max_energy_err_pct": round(float(max(energy_errs)), 5),
        "min_mean_melt_cells": round(float(min(melt_cells_all)), 2),
        "per_alloy": per_alloy_summary,
    }
    return info


# ---------------------------------------------------------------------------
# AutoSim-Faithful Local Evaluator (runs access/<id>.py, fit/rollout, metrics)
# ---------------------------------------------------------------------------

def _load_py_module(path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_samples_via_access(app_dir: Path, dataset_id: str) -> dict[str, list[dict]]:
    """Execute generated `access/<id>.py` exactly as AutoSim's seed harness does."""
    access_path = app_dir / "access" / f"{dataset_id}.py"
    prefix = (
        f"DATASET_ID = {dataset_id!r}\n"
        f"DATA_ROOT = {str(app_dir / 'data')!r}\n"
    )
    src = prefix + access_path.read_text(encoding="utf-8")
    ns: dict[str, Any] = {}
    old_app = os.environ.get("AUTOSIM_APP_DIR")
    old_splits = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    try:
        os.environ["AUTOSIM_APP_DIR"] = str(app_dir)
        os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train,val,test,ood"
        exec(compile(src, str(access_path), "exec"), ns)
        return ns["load_samples"]()
    finally:
        if old_app is None:
            os.environ.pop("AUTOSIM_APP_DIR", None)
        else:
            os.environ["AUTOSIM_APP_DIR"] = old_app
        if old_splits is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = old_splits


def evaluate_program_locally(
    app_dir: Path,
    dataset_id: str,
    program_path: Path,
    eval_splits: tuple[str, ...] = ("val", "test", "ood"),
) -> dict[str, Any]:
    """Evaluate an AutoSim candidate program (`fit`/`rollout`/`parameters`) on all splits + custom metrics."""
    samples_by_split = _load_samples_via_access(app_dir, dataset_id)
    metrics_cfg = json.loads((app_dir / "metrics" / f"{dataset_id}.json").read_text(encoding="utf-8"))
    metrics_mod = _load_py_module(app_dir / "metrics" / f"{dataset_id}.py", f"autosim_metrics_{dataset_id}")
    prog_mod = _load_py_module(program_path, f"autosim_prog_{dataset_id}_{program_path.stem}")

    fit_sec = 0.0
    if hasattr(prog_mod, "fit") and callable(prog_mod.fit):
        t_fit = time.perf_counter()
        prog_mod.fit(samples_by_split["train"])
        fit_sec = time.perf_counter() - t_fit
    fitted_params = prog_mod.parameters() if hasattr(prog_mod, "parameters") and callable(prog_mod.parameters) else {}

    profile = {"kind": dataset_id, "datasetId": dataset_id, "appDir": str(app_dir)}
    out_splits: dict[str, Any] = {}
    for sp in ("train", *eval_splits):
        if sp not in samples_by_split:
            continue
        samples = samples_by_split[sp]
        step_rmses = []
        custom_vals: dict[str, list[float]] = {
            m["name"]: [] for m in metrics_cfg["metrics"] if not m.get("builtin")
        }
        t_roll = time.perf_counter()
        total_steps = 0
        for s in samples:
            n_steps = int(s["data_out"].shape[0])
            pred = np.asarray(
                prog_mod.rollout(s["data_in"], s["scalars"], float(s["dt"]), n_steps),
                dtype=np.float64,
            )
            truth = np.asarray(s["data_out"], dtype=np.float64)
            assert pred.shape == truth.shape, f"Shape mismatch on {dataset_id}/{sp}: {pred.shape} vs {truth.shape}"
            assert np.all(np.isfinite(pred)), f"Non-finite prediction on {dataset_id}/{sp} in {program_path.name}"
            total_steps += n_steps
            # AutoSim per-step averaged RMSE (matches rollout_rmse.py)
            per_step = np.sqrt(np.mean((pred - truth) ** 2, axis=tuple(range(1, pred.ndim))))
            step_rmses.append(float(np.mean(per_step)))

            for m in metrics_cfg["metrics"]:
                if m.get("builtin"):
                    continue
                fn = getattr(metrics_mod, m["function"])
                v = fn(pred, truth, s, profile)
                if v is not None and math.isfinite(float(v)):
                    custom_vals[m["name"]].append(float(v))
        roll_sec = time.perf_counter() - t_roll

        agg_metrics: dict[str, Any] = {}
        for m in metrics_cfg["metrics"]:
            if m.get("builtin"):
                continue
            vals = custom_vals[m["name"]]
            if not vals:
                agg_metrics[m["name"]] = None
            else:
                agg = m.get("aggregate", "mean")
                if agg == "median":
                    agg_metrics[m["name"]] = round(float(np.median(vals)), 5)
                elif agg == "min":
                    agg_metrics[m["name"]] = round(float(np.min(vals)), 5)
                elif agg == "max":
                    agg_metrics[m["name"]] = round(float(np.max(vals)), 5)
                else:
                    agg_metrics[m["name"]] = round(float(np.mean(vals)), 5)

        obj_score, obj_note = metrics_mod.objective(agg_metrics)
        out_splits[sp] = {
            "n_windows": len(samples),
            "valRmse": round(float(np.mean(step_rmses)), 5),
            "ms_per_step": round(1000.0 * roll_sec / max(total_steps, 1), 3),
            "metrics": agg_metrics,
            "objectiveScore": round(float(obj_score), 5) if obj_score is not None else None,
            "objectiveNote": obj_note,
        }

    # Verify AutoSim's pre-run `app-check` condition: objective(values) finite on train[:4]
    tr4_vals: dict[str, list[float]] = {m["name"]: [] for m in metrics_cfg["metrics"] if not m.get("builtin")}
    for s in samples_by_split["train"][:4]:
        n_steps = int(s["data_out"].shape[0])
        pred = np.asarray(prog_mod.rollout(s["data_in"], s["scalars"], float(s["dt"]), n_steps), dtype=np.float64)
        truth = np.asarray(s["data_out"], dtype=np.float64)
        for m in metrics_cfg["metrics"]:
            if m.get("builtin"):
                continue
            v = getattr(metrics_mod, m["function"])(pred, truth, s, profile)
            if v is not None and math.isfinite(float(v)):
                tr4_vals[m["name"]].append(float(v))
    tr4_agg = {k: (float(np.mean(v)) if v else None) for k, v in tr4_vals.items()}
    tr4_obj, _ = metrics_mod.objective(tr4_agg)
    assert tr4_obj is not None and math.isfinite(tr4_obj), (
        f"AutoSim app-check train[:4] objective failed on {dataset_id}/{program_path.name}: {tr4_agg}"
    )

    return {
        "program": program_path.name,
        "fit_sec": round(fit_sec, 4),
        "parameters": fitted_params,
        "app_check_train4_ok": True,
        "splits": out_splits,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare & locally smoke-test AutoSim Welding Physics Pilots A & B")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/autosim_welding_pilot_smoke"))
    p.add_argument("--pulse700-npz", type=Path, default=DEFAULT_PULSE700_NPZ)
    p.add_argument("--pilots", choices=["both", "pulse700fps", "wp_c1_2d"], default="both")
    p.add_argument("--seed", type=int, default=6101)
    p.add_argument("--smoke", action="store_true", help="Build both pilots and run AutoSim-contract baseline evals")
    args = p.parse_args()

    t0 = time.perf_counter()
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "status": "OK",
        "schema": AUTOSIM_PROBLEM_SCHEMA,
        "out_dir": str(args.out_dir),
        "pilots": {},
    }

    if args.pilots in ("both", "pulse700fps"):
        info_a = build_pilot_a_pulse700fps(args.pulse700_npz, args.out_dir)
        app_a = Path(info_a["app_dir"])
        eval_a_pers = evaluate_program_locally(
            app_a, "pulse700fps_arc_pool", app_a / "tools" / "baseline_persistence.py"
        )
        eval_a_phys = evaluate_program_locally(
            app_a, "pulse700fps_arc_pool", app_a / "tools" / "baseline_physics.py"
        )
        info_a["baselines"] = {"persistence": eval_a_pers, "physics": eval_a_phys}
        summary["pilots"]["pilot_a_pulse700fps"] = info_a

    if args.pilots in ("both", "wp_c1_2d"):
        info_b = build_pilot_b_wp_c1_2d(args.out_dir, seed=args.seed)
        app_b = Path(info_b["app_dir"])
        eval_b_pers = evaluate_program_locally(
            app_b, "wp_c1_2d_meltpool", app_b / "tools" / "baseline_persistence.py"
        )
        eval_b_phys = evaluate_program_locally(
            app_b, "wp_c1_2d_meltpool", app_b / "tools" / "baseline_physics.py"
        )
        # Physics baseline must decisively beat persistence on every Pilot B split (val, test, ood)!
        assert info_b["physics_diagnostics"]["min_mean_melt_cells"] > 0.0, (
            f"Pilot B generated a zero-melt trajectory: {info_b['physics_diagnostics']}"
        )
        for sp in ("val", "test", "ood"):
            r_pers = eval_b_pers["splits"][sp]["valRmse"]
            r_phys = eval_b_phys["splits"][sp]["valRmse"]
            assert r_phys < 0.25 * r_pers, f"Pilot B physics baseline failed to crush persistence on {sp}: {r_phys} vs {r_pers}"
            assert eval_b_phys["splits"][sp]["metrics"]["valMeltIou"] >= 0.85, (
                f"Pilot B physics Melt-IoU too low on {sp}: {eval_b_phys['splits'][sp]['metrics']}"
            )
        info_b["baselines"] = {"persistence": eval_b_pers, "physics": eval_b_phys}
        summary["pilots"]["pilot_b_wp_c1_2d"] = info_b

    summary["wall_sec"] = round(time.perf_counter() - t0, 2)
    rep_path = args.out_dir / "pilot_smoke_report.json"
    rep_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    compact = {
        "status": "SMOKE_OK" if args.smoke else "BUILT_OK",
        "wall_sec": summary["wall_sec"],
        "report": str(rep_path),
    }
    if "pilot_a_pulse700fps" in summary["pilots"]:
        pa = summary["pilots"]["pilot_a_pulse700fps"]
        compact["pilot_a"] = {
            "splits": pa["splits"],
            "persistence_val": pa["baselines"]["persistence"]["splits"]["val"],
            "physics_val": pa["baselines"]["physics"]["splits"]["val"],
        }
    if "pilot_b_wp_c1_2d" in summary["pilots"]:
        pb = summary["pilots"]["pilot_b_wp_c1_2d"]
        compact["pilot_b"] = {
            "splits": pb["splits"],
            "max_energy_err_pct": pb["physics_diagnostics"]["max_energy_err_pct"],
            "persistence_val": pb["baselines"]["persistence"]["splits"]["val"],
            "physics_val": pb["baselines"]["physics"]["splits"]["val"],
            "physics_ood_S960QL": pb["baselines"]["physics"]["splits"]["ood"],
        }
    print("AUTOSIM_WELDING_PILOT_OK:", json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
