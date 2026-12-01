## Success vs the training informed fraction p

Invocations: `pi0.1_20261130-133923` (p = 0.1), `pi0.2_20261130-132045` (p = 0.2), `pi0.5_20261130-130206` (p = 0.5); fully informed Exp3 `exp3_main`.

- [`psweep.png`](psweep.png): every rule type trained at p and tested at the same p, success rate (top) and success-and-collision-free (bottom), median over seeds / starts (Exp3: maps) with the spread; p = 1 holds the invocations' FI controls, the FI adaptive baseline and the fully informed Exp3. The hand-tuned rule (dashed) is not trained; it is tested at every p
- [`psweep.csv`](psweep.csv): every point

### pi_test_id: success rate, median over runs

| Rule | p = 0.1 | p = 0.2 | p = 0.5 | p = 1 |
|---|---|---|---|---|
| Fixed-5 | 0.34 (3) | 0.60 (3) | 0.82 (3) | 0.90 (9) |
| Fixed-4, no alignment | 0.00 (3) | 0.04 (3) | 0.34 (3) | 0.26 (9) |
| Fixed-4, no cohesion | 0.00 (3) | 0.00 (3) | 0.06 (3) | 0.90 (9) |
| Fixed-3 | 0.00 (3) | 0.00 (3) | 0.00 (3) | 0.24 (9) |
| Adaptive-25 | 0.54 (1) | 0.62 (1) | 0.82 (1) | 0.90 (1) |
| hand-tuned | 0.00 (1) | 0.02 (1) | 0.22 (1) | 0.90 (1) |
