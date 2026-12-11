# Run inline-pulse700fps_arc_pool

Result: completed.

Iterations are counted from 1 within each dataset, here and in the run log; `trace.jsonl` and the KB count from 0.

## pulse700fps_arc_pool

- iterations: 6 of 6 iterations
- reported version: V4 (`pulse700fps_arc_pool-v4`)
- val RMSE 0.1253 (persistence 0.1557), test RMSE 0.1264 (fitted)
- selection score 0.3015 (the metric hook's objective; lower is better)
- fitted values (fit() return): nu=51.2761, gamma=380.142, v=33.89 fitted from train
- program: [attempts/c9f4aa2d-7994-409a-a15d-6e0eefa8be72/candidate.py](attempts/c9f4aa2d-7994-409a-a15d-6e0eefa8be72/candidate.py)
- write-up: [attempts/c9f4aa2d-7994-409a-a15d-6e0eefa8be72/reply_summary.md](attempts/c9f4aa2d-7994-409a-a15d-6e0eefa8be72/reply_summary.md)

Problem metrics of the reported version (validation):

| metric | value | persistence | better | unit | description |
|---|---|---|---|---|---|
| valArcRadianceRmse | 0.1789 | 0.2012 | lower | norm_intensity | Pooled RMSE over 32x32 normalized arc radiance across the 16-frame forecast horizon |
| valPeakTrackErrPx | 2.683 | 2.741 | lower | px | Mean Euclidean distance (px) between predicted and observed peak-radiance centroids |
| valPeakIntensityMae | 0.5316 | 0.4483 | lower | norm_intensity | Mean absolute error of per-frame peak radiance max(frame) |
| valOutageAuroc | 0.4333 | 0.5 | higher | 1 | Arc-outage detection AUROC on real t10 outage-transition trajectories |

> Physics: implements $\partial_t u = \nu \Delta u - \gamma u + v\,(-\hat r\cdot\nabla u)$ (diffusion, exponential decay, outward radial advection). Discretisation: 4‑point periodic Laplacian, central‑difference radial derivative, explicit Euler with 10 sub‑steps per frame, non‑negative clipping; $\nu,\gamma,v$ fitted by least‑squares on frame pairs (≈51,380,34). Why score: diffusion spreads the hotspot but advection is weak; high‑frequency rim details and small‑scale structure remain unmodelled, limiting RMSE and yielding low outage AUROC. Diff vs parent: metrics unchanged – adding radial adve…

Latest dataset description, written by the selection call of iteration 6 (full text: [attempts/2ddf0dc9-d609-42bb-bde9-a28a89ae9919/reply_selection.md](attempts/2ddf0dc9-d609-42bb-bde9-a28a89ae9919/reply_selection.md)):

> The task is to model the high‑speed (≈715 Hz) coaxial‑camera radiance field of a GMAW melt‑pool (32×32 px ROI, 24‑frame trajectories) so that the simulation captures hotspot expansion, peak intensity decay, centroid drift, and the onset of arc‑outage precursors. ...

## Run

- iterations: 6 (admitted 5, rejected 1)
- executing rate: 5/6 (83% produced comparable output)
- summary (pi:vllm/gpt-oss-120b@high): 6 calls, input 159,234 (cached 0), output 79,777
- generation (pi:vllm/gpt-oss-120b@high): 6 calls, input 600,310 (cached 0), output 43,158
- selection (pi:vllm/gpt-oss-120b@high): 5 calls, input 269,997 (cached 0), output 14,541
- analysis-content: 0 separate call(s), write-up sections: 4 mapped, 1 failed, 3 discoveries
- duration: 1192.3s

## Best simulation per dataset

| dataset | active simulations | best val_rmse |
|---|---|---|
| pulse700fps_arc_pool | 5 | 0.1253437039059645 |

## Reported version per dataset

Selection: the lowest selection score (objectiveScore, else valRmse) among the active versions whose validation rollout stayed finite, whose valDynamicsPenalty is below 0.7 and whose codeGenuine is not 0 (when no version passes the last two conditions, the lowest score among all of them).

| dataset | reported version |
|---|---|
| pulse700fps_arc_pool | V4 |

No version with a lower selection score was skipped.

## Exploration

Definitions: docs/exploration-measures.md in the AutoSim repository.

| dataset | attempts | roots | max depth | branch points | identical / parameter-only / structural | median structural tokens | within 1% of parent | improves >1% | repeated outcomes |
|---|---|---|---|---|---|---|---|---|---|
| pulse700fps_arc_pool | 6 | 1 | 2 | 1 | 0 / 0 / 5 | 281 | 0.75 (objectiveScore) | 0.25 | 1 of 5 |


## Scientific goal per dataset

### pulse700fps_arc_pool

- question: What interpretable coupled radiance-diffusion and arc-stability dynamics govern real 715 FPS coaxial melt-pool evolution and arc-outage onset across GMAW recordings?
- hypothesis: An explicit 2D thermal-radiance diffusion + arc-excitation relaxation model with fitted damping, advection, and precursor decay terms outperforms frame persistence on both spatial peak tracking and arc-outage onset detection.
- criterion: Beat persistence baseline on valArcRadianceRmse and valPeakIntensityMae without static-frame collapse
- criterion: Track the coaxial arc/melt centroid accurately (minimize valPeakTrackErrPx)
- criterion: Preserve arc-outage precursor drops (maximize valOutageAuroc on real t10 outage transitions)
- criterion: Keep equations physically interpretable, finite, and expose fitted constants via parameters()

| metric of `pulse700fps_arc_pool-v4` | value | better | unit |
|---|---|---|---|
| valRmse | 0.1253 | lower | field units |

