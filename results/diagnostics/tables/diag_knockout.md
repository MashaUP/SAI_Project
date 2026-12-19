### Whole episodes with one input group zeroed, against the same policy with all inputs

| Input zeroed | Δ steps Full model (RTX 5070 run) [95% CI] | p | Δ SPL [95% CI] | Δ steps Full model (RTX 5070 run), seed 1 [95% CI] | p | Δ SPL [95% CI] |
|---|---|---|---|---|---|---|
| guidepost | +3.0 [+0.6, +5.9] | 0.081 | -0.037 [-0.066, -0.009] | +3.3 [+0.7, +6.8] | 0.068 | -0.031 [-0.057, -0.005] |
| teammates | +0.7 [-0.1, +1.5] | 0.375 | -0.003 [-0.027, +0.020] | -0.1 [-1.1, +0.9] | 0.907 | +0.018 [-0.010, +0.044] |
| frontiers | +59.9 [+49.1, +70.4] | <0.001 | -0.309 [-0.372, -0.246] | +54.0 [+43.9, +64.3] | <0.001 | -0.278 [-0.337, -0.216] |
| visited | +0.2 [-0.3, +0.7] | 1.000 | -0.006 [-0.018, +0.005] | +0.4 [0.0, +0.9] | 0.334 | -0.006 [-0.020, +0.006] |
| prior | -0.2 [-1.1, +0.5] | 1.000 | +0.003 [-0.020, +0.026] | - |  | - |
| prior + rooms | +1.7 [+0.3, +3.4] | 0.098 | -0.038 [-0.077, +0.001] | +1.5 [-0.5, +3.4] | 0.334 | -0.044 [-0.085, -0.002] |

4 robots, ideal channel, paired over the 100 test episodes; p Holm-corrected within each training. Positive steps: the policy needs that input. Prior and prior + rooms: the evaluations with --zero-features in results/.
