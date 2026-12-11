# Run inline-wp_c1_2d_meltpool

Result: completed.

Iterations are counted from 1 within each dataset, here and in the run log; `trace.jsonl` and the KB count from 0.

## wp_c1_2d_meltpool

- iterations: 6 of 6 iterations
- reported version: V5 (`wp_c1_2d_meltpool-v5`)
- val RMSE 157 (persistence 211), test RMSE 164.6 (fitted)
- selection score 419.4 (the metric hook's objective; lower is better)
- fitted values (fit() return): no fitting performed – explicit diffusion with latent‑heat, surface cooling, and narrowed Gaussian source
- program: [attempts/7125cfbb-4e96-4078-8764-e06db11155c2/candidate.py](attempts/7125cfbb-4e96-4078-8764-e06db11155c2/candidate.py)
- write-up: [attempts/7125cfbb-4e96-4078-8764-e06db11155c2/reply_summary.md](attempts/7125cfbb-4e96-4078-8764-e06db11155c2/reply_summary.md)

Problem metrics of the reported version (validation):

| metric | value | persistence | better | unit | description |
|---|---|---|---|---|---|
| valTempRmseK | 164.8 | 230.4 | lower | K | Temperature field RMSE in Kelvin over the 16-step rollout horizon |
| valEnthalpyErrPct | 1.811 | 49.63 | lower | % | Piecewise-linear Stefan total enthalpy relative error (%) |
| valMeltIou | 0.09013 | 0.08154 | higher | 1 | Molten-pool Intersection-over-Union (T >= T_liquidus) |

> Physics: solves $\partial_t T = \frac{1}{\rho c_{eff}}(\nabla\cdot(k(T)\nabla T)+Q_{src}-Q_{loss})$ with $c_{eff}=c+L\phi/(T_l-T_s)$, $\phi=\operatorname{clip}((T-T_s)/(T_l-T_s),0,1)$. Uses 2 mm uniform grid, central Laplacian, explicit Euler sub‑steps (CFL), Neumann zero‑gradient BC, moving Gaussian source (σ=6 mm) and convective+radiative cooling. No fitting; scalars supplied. Narrowing σ raises peak temp, cutting RMSE slightly (157.8→157) but melt‑pool stays tiny (IoU 0.09), so overall error remains large. Compared to v3 the only change is σ reduction (0.01→0.006 m) giving modest RMSE drop…

Latest dataset description, written by the selection call of iteration 6 (full text: [attempts/7125cfbb-4e96-4078-8764-e06db11155c2/reply_selection.md](attempts/7125cfbb-4e96-4078-8764-e06db11155c2/reply_selection.md)):

> The task is to simulate a 2‑D transient welding melt‑pool for multiple alloys (S355 steel, Al2219, Inconel 718, and OOD S960QL) on a 64 mm × 48 mm plate (dx = 2 mm, thickness = 6 mm). Heat is supplied by a moving arc modeled as a Gaussian (or elliptical) power source; heat spreads by diffusion with temperature‑dependent conductivity and phase‑change is handled via an explicit enthalpy (effective ...

## Run

- iterations: 6 (admitted 5, rejected 1)
- executing rate: 6/6 (100% produced comparable output)
- summary (pi:vllm/gpt-oss-120b@high): 6 calls, input 170,251 (cached 0), output 49,934
- generation (pi:vllm/gpt-oss-120b@high): 6 calls, input 601,265 (cached 0), output 39,951
- selection (pi:vllm/gpt-oss-120b@high): 4 calls, input 172,684 (cached 0), output 10,573
- analysis-content: 0 separate call(s), write-up sections: 2 mapped, 3 failed, 0 discoveries
- duration: 881.7s

## Best simulation per dataset

| dataset | active simulations | best val_rmse |
|---|---|---|
| wp_c1_2d_meltpool | 5 | 157.044984289473 |

## Reported version per dataset

Selection: the lowest selection score (objectiveScore, else valRmse) among the active versions whose validation rollout stayed finite, whose valDynamicsPenalty is below 0.7 and whose codeGenuine is not 0 (when no version passes the last two conditions, the lowest score among all of them).

| dataset | reported version |
|---|---|
| wp_c1_2d_meltpool | V5 |

No version with a lower selection score was skipped.

## Exploration

Definitions: docs/exploration-measures.md in the AutoSim repository.

| dataset | attempts | roots | max depth | branch points | identical / parameter-only / structural | median structural tokens | within 1% of parent | improves >1% | repeated outcomes |
|---|---|---|---|---|---|---|---|---|---|
| wp_c1_2d_meltpool | 6 | 1 | 3 | 1 | 0 / 1 / 3 | 95 | 0.00 (objectiveScore) | 0.75 | 0 of 5 |


## Scientific goal per dataset

### wp_c1_2d_meltpool

- question: Can programmatic regression discover a single alloy-generalizing 2D Stefan enthalpy heat-conduction and moving-arc simulator that matches ThermoForge v2.1 accuracy and transfers zero-shot to unseen S960QL steel?
- hypothesis: Explicit enthalpy-method diffusion with temperature-dependent conductivity, moving Gaussian arc heat input, and radiative/convective surface cooling achieves < 20 K RMSE, < 3.5% enthalpy error, and >= 0.88 Melt-IoU across both seen and unseen alloys.
- criterion: Minimize valTempRmseK (< 20 K target) and valEnthalpyErrPct (< 3.5% target)
- criterion: Maximize molten-pool boundary fidelity valMeltIou (>= 0.88 target across S355, Al2219, Inconel718)
- criterion: Generalize physically via material scalars without alloy-specific lookup hacks (checked on OOD S960QL)
- criterion: Expose fitted physical constants cleanly via parameters()

| metric of `wp_c1_2d_meltpool-v5` | value | better | unit |
|---|---|---|---|
| valRmse | 157 | lower | field units |

