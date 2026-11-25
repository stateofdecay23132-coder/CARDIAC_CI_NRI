# Reptile Meta-Learning Benchmark (4D Cardiac Neural Fields)

Meta-trained on **33** ACDC patients (heart-centred canonical coordinates, ED phase-aligned, `[0, 99.5]` percentile normalisation). Strictly held-out test patients: patient016, patient022, patient041, patient051.

## E2: Hidden Frames (stride=4) — Final Quality & Convergence Speed

| patient | group | interp. | random @500 | meta @500 | random final | meta final | meta+VarPro+reg | meta+VarPro blend |
|---|---|---|---|---|---|---|---|---|
| patient016 | DCM | 32.77 | 26.74 | 28.23 | 32.14 | 31.55 | 31.91 | 32.81 |
| patient022 | HCM | 25.34 | 22.79 | 24.31 | 25.76 | 25.90 | 25.50 | 25.69 |
| patient041 | MINF | 25.02 | 24.43 | 24.22 | 22.66 | 22.43 | 24.56 | 25.10 |
| patient051 | MINF | 26.05 | 23.35 | 24.19 | 26.07 | 25.86 | 25.97 | 26.34 |

## E1: Hidden Slices (20 mm gap, ED frame)

| patient | interp. | random SIREN | Reptile Meta-SIREN | gain (Meta - Random) |
|---|---|---|---|---|
| patient016 | 17.97 | 17.95 | 17.69 | -0.26 dB |
| patient022 | 15.14 | 13.35 | 14.35 | +1.00 dB |
| patient041 | 19.02 | 15.25 | 17.05 | +1.80 dB |
| patient051 | 16.66 | 16.04 | 15.81 | -0.23 dB |
