### Training runs

| Run | Exp. | Hardware | Episodes | Sessions | Hours | s / update | GPU mem. (GB) | Success last 512 ep. | SPL last 512 ep. | Steps last 512 ep. |
|---|---|---|---|---|---|---|---|---|---|---|
| e1_pc | E1 | RTX 5070 Laptop, batch 128, 4 workers | 3,982 | 2 | 4.8 | 0.50 | 6.3 | 100% | 0.577 | 12.4 |
| e1_pc_s1 | E1 | RTX 5070 Laptop, batch 128, 8 workers | 3,985 | 1 | 2.3 | 0.53 | 6.6 | 100% | 0.587 | 12.5 |
| e2a | E2a | RTX 5070 Laptop, batch 128, 4 workers | 3,990 | 2 | 2.4 | 0.53 | 6.3 | 100% | 0.584 | 12.3 |
| e2a_s1 | E2a | RTX 5070 Laptop, batch 128, 8 workers | 3,985 | 1 | 2.3 | 0.52 | 6.6 | 100% | 0.594 | 12.5 |
| e2b | E2b | RTX 5070 Laptop, batch 128, 4 workers | 3,977 | 1 | 2.3 | 0.51 | 6.5 | 100% | 0.603 | 11.7 |
| e2b_s1 | E2b | RTX 5070 Laptop, batch 128, 8 workers | 3,986 | 1 | 2.3 | 0.52 | 6.5 | 100% | 0.575 | 12.9 |
| e4 | E4 | RTX 5070 Laptop, batch 128, 4 workers | 3,978 | 1 | 1.5 | 0.33 | 6.6 | 100% | 0.620 | 11.7 |
| e4_s1 | E4 | RTX 5070 Laptop, batch 128, 8 workers | 3,983 | 1 | 1.5 | 0.33 | 6.6 | 100% | 0.624 | 12.0 |
| e1 | E1 | Colab T4, batch 256, 2 workers | 3,997 | 2 | 9.8 | - | - | 100% | 0.591 | 12.2 |

Hours: sum of the training sessions in the TensorBoard logs (restarts excluded). Last 512 episodes: training episodes with exploration, not the test maps.
