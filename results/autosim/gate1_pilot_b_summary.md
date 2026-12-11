# Run inline-wp_c1_2d_meltpool

Result: completed.

Iterations are counted from 1 within each dataset, here and in the run log; `trace.jsonl` and the KB count from 0.

## wp_c1_2d_meltpool

- iterations: 2 of 2 iterations
- reported version: V1 (`wp_c1_2d_meltpool-v1`)
- val RMSE 206.1 (persistence 211), test RMSE 215.2 (fitted)
- selection score 1287 (the metric hook's objective; lower is better)
- fitted values (fit() return): baseline parameters initialized
- program: [attempts/d1c3cad4-b061-406e-a4b6-6536bbb4d8bd/candidate.py](attempts/d1c3cad4-b061-406e-a4b6-6536bbb4d8bd/candidate.py)
- write-up: [attempts/d1c3cad4-b061-406e-a4b6-6536bbb4d8bd/reply_summary.md](attempts/d1c3cad4-b061-406e-a4b6-6536bbb4d8bd/reply_summary.md)

Problem metrics of the reported version (validation):

| metric | value | persistence | better | unit | description |
|---|---|---|---|---|---|
| valTempRmseK | 223.1 | 230.4 | lower | K | Temperature field RMSE in Kelvin over the 16-step rollout horizon |
| valEnthalpyErrPct | 33.91 | 49.63 | lower | % | Piecewise-linear Stefan total enthalpy relative error (%) |
| valMeltIou | 0.08154 | 0.08154 | higher | 1 | Molten-pool Intersection-over-Union (T >= T_liquidus) |

> This program implements a simplified 2D explicit diffusion solver with temperature-dependent thermal conductivity. The update rule is $u^{n+1} = u^n + \Delta t\, D(T)\, \Delta_h u^n + \Delta t\, H(x,t)$ where $D(T)$ varies between solid and liquid conductivities, and $H(x,t)$ is a moving Gaussian heat source. It uses a finite difference scheme with explicit time stepping and insulated boundaries. The poor performance stems from oversimplified physics: it ignores latent heat effects, uses a crude diffusion approximation, and lacks proper Stefan condition handling. The large errors reflect inab…

Latest dataset description, written by the selection call of iteration 2 (full text: [attempts/9a40c6ca-a666-4012-ab7a-2ff2f4f5498d/reply_selection.md](attempts/9a40c6ca-a666-4012-ab7a-2ff2f4f5498d/reply_selection.md)):

> This is a 2D transient multi-alloy welding melt-pool benchmark problem using explicit enthalpy-method Stefan physics. The simulation must model heat conduction and phase change during welding across multiple alloys (S355 steel, Al2219 aluminum, Inconel718 superalloy, and unseen S960QL HSLA steel) with temperature-dependent thermal conductivity, moving Gaussian arc heat input, and surface cooling. ...

## Run

- iterations: 2 (admitted 2, rejected 0)
- executing rate: 2/2 (100% produced comparable output)
- summary (pi:vllm/qwen3-coder-30b): 2 calls, input 49,174 (cached 0), output 2,610
- generation (pi:vllm/qwen3-coder-30b): 2 calls, input 483,989 (cached 0), output 16,888
- selection (pi:vllm/qwen3-coder-30b): 1 calls, input 84,970 (cached 0), output 1,397
- analysis-content: 0 separate call(s), write-up sections: 1 mapped, 1 failed, 0 discoveries
- duration: 203.7s

## Best simulation per dataset

| dataset | active simulations | best val_rmse |
|---|---|---|
| wp_c1_2d_meltpool | 2 | 206.08875730021498 |

## Reported version per dataset

Selection: the lowest selection score (objectiveScore, else valRmse) among the active versions whose validation rollout stayed finite, whose valDynamicsPenalty is below 0.7 and whose codeGenuine is not 0 (when no version passes the last two conditions, the lowest score among all of them).

| dataset | reported version |
|---|---|
| wp_c1_2d_meltpool | V1 |

No version with a lower selection score was skipped.

## Exploration

Definitions: docs/exploration-measures.md in the AutoSim repository.

| dataset | attempts | roots | max depth | branch points | identical / parameter-only / structural | median structural tokens | within 1% of parent | improves >1% | repeated outcomes |
|---|---|---|---|---|---|---|---|---|---|
| wp_c1_2d_meltpool | 2 | 1 | 1 | 0 | 0 / 0 / 1 | 114 | 0.00 (objectiveScore) | 0.00 | 0 of 2 |


## Scientific goal per dataset

### wp_c1_2d_meltpool

- question: Can programmatic regression discover a single alloy-generalizing 2D Stefan enthalpy heat-conduction and moving-arc simulator that matches ThermoForge v2.1 accuracy and transfers zero-shot to unseen S960QL steel?
- hypothesis: Explicit enthalpy-method diffusion with temperature-dependent conductivity, moving Gaussian arc heat input, and radiative/convective surface cooling achieves < 20 K RMSE, < 3.5% enthalpy error, and >= 0.88 Melt-IoU across both seen and unseen alloys.
- criterion: Minimize valTempRmseK (< 20 K target) and valEnthalpyErrPct (< 3.5% target)
- criterion: Maximize molten-pool boundary fidelity valMeltIou (>= 0.88 target across S355, Al2219, Inconel718)
- criterion: Generalize physically via material scalars without alloy-specific lookup hacks (checked on OOD S960QL)
- criterion: Expose fitted physical constants cleanly via parameters()

| metric of `wp_c1_2d_meltpool-v1` | value | better | unit |
|---|---|---|---|
| valRmse | 206.1 | lower | field units |

