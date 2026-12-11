# Run inline-pulse700fps_arc_pool

Result: completed.

Iterations are counted from 1 within each dataset, here and in the run log; `trace.jsonl` and the KB count from 0.

## pulse700fps_arc_pool

- iterations: 2 of 2 iterations
- reported version: V1 (`pulse700fps_arc_pool-v1`)
- val RMSE 0.1557 (persistence 0.1557), test RMSE 0.1013 (fitted)
- selection score 0.341 (the metric hook's objective; lower is better)
- fitted values (fit() return): baseline diffusion model with fixed coefficient
- program: [attempts/3350f7e2-7ccf-4928-b89d-42de34ff29f4/candidate.py](attempts/3350f7e2-7ccf-4928-b89d-42de34ff29f4/candidate.py)
- write-up: [attempts/3350f7e2-7ccf-4928-b89d-42de34ff29f4/reply_summary.md](attempts/3350f7e2-7ccf-4928-b89d-42de34ff29f4/reply_summary.md)

Problem metrics of the reported version (validation):

| metric | value | persistence | better | unit | description |
|---|---|---|---|---|---|
| valArcRadianceRmse | 0.2012 | 0.2012 | lower | norm_intensity | Pooled RMSE over 32x32 normalized arc radiance across the 16-frame forecast horizon |
| valPeakTrackErrPx | 2.741 | 2.741 | lower | px | Mean Euclidean distance (px) between predicted and observed peak-radiance centroids |
| valPeakIntensityMae | 0.4482 | 0.4483 | lower | norm_intensity | Mean absolute error of per-frame peak radiance max(frame) |
| valOutageAuroc | 0.4333 | 0.5 | higher | 1 | Arc-outage detection AUROC on real t10 outage-transition trajectories |

> This version implements a 2D diffusion equation $\partial_t u = D \nabla^2 u$ with explicit Euler time stepping and Neumann boundary conditions. It uses second-order central differences for the Laplacian operator on a 32×32 grid. The model has a fixed diffusion coefficient of 0.01 and does not fit parameters from training data. The poor performance stems from instability and loss of small-scale structure: the simulation becomes unstable with |pred| growing to 24.4x truth, and it fails to resolve high-frequency components, missing small-scale structure and showing relative band error peaks at…

Latest dataset description, written by the selection call of iteration 2 (full text: [attempts/f02bf9ac-9fee-4172-958a-1be4f88ee429/reply_selection.md](attempts/f02bf9ac-9fee-4172-958a-1be4f88ee429/reply_selection.md)):

> The problem involves modeling high-speed coaxial welding camera ROI frames (32x32 px) from four GMAW recordings at 291-715 FPS, capturing arc collapse and outage events. The scientific goal is to determine whether an explicit 2D thermal-radiance diffusion model with fitted damping, advection, and precursor decay terms can outperform frame persistence in tracking spatial peaks and detecting ...

## Run

- iterations: 2 (admitted 2, rejected 0)
- executing rate: 2/2 (100% produced comparable output)
- summary (pi:vllm/qwen3-coder-30b): 2 calls, input 50,551 (cached 0), output 2,200
- generation (pi:vllm/qwen3-coder-30b): 2 calls, input 4,323,598 (cached 0), output 45,909
- selection (pi:vllm/qwen3-coder-30b): 1 calls, input 67,072 (cached 0), output 1,218
- analysis-content: 0 separate call(s), write-up sections: 2 mapped, 0 discoveries
- duration: 520.8s

## Best simulation per dataset

| dataset | active simulations | best val_rmse |
|---|---|---|
| pulse700fps_arc_pool | 2 | 0.15565898707445738 |

## Reported version per dataset

Selection: the lowest selection score (objectiveScore, else valRmse) among the active versions whose validation rollout stayed finite, whose valDynamicsPenalty is below 0.7 and whose codeGenuine is not 0 (when no version passes the last two conditions, the lowest score among all of them).

| dataset | reported version |
|---|---|
| pulse700fps_arc_pool | V1 |

No version with a lower selection score was skipped.

## Exploration

Definitions: docs/exploration-measures.md in the AutoSim repository.

| dataset | attempts | roots | max depth | branch points | identical / parameter-only / structural | median structural tokens | within 1% of parent | improves >1% | repeated outcomes |
|---|---|---|---|---|---|---|---|---|---|
| pulse700fps_arc_pool | 2 | 1 | 1 | 0 | 0 / 0 / 1 | 259 | 0.00 (objectiveScore) | 0.00 | 0 of 2 |


## Scientific goal per dataset

### pulse700fps_arc_pool

- question: What interpretable coupled radiance-diffusion and arc-stability dynamics govern real 715 FPS coaxial melt-pool evolution and arc-outage onset across GMAW recordings?
- hypothesis: An explicit 2D thermal-radiance diffusion + arc-excitation relaxation model with fitted damping, advection, and precursor decay terms outperforms frame persistence on both spatial peak tracking and arc-outage onset detection.
- criterion: Beat persistence baseline on valArcRadianceRmse and valPeakIntensityMae without static-frame collapse
- criterion: Track the coaxial arc/melt centroid accurately (minimize valPeakTrackErrPx)
- criterion: Preserve arc-outage precursor drops (maximize valOutageAuroc on real t10 outage transitions)
- criterion: Keep equations physically interpretable, finite, and expose fitted constants via parameters()

| metric of `pulse700fps_arc_pool-v1` | value | better | unit |
|---|---|---|---|
| valRmse | 0.1557 | lower | field units |

