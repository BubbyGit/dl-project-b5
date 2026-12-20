# table6

reference: arXiv:2404.00498v2, Table 6

## epochs = 10, translate = 0

### Accuracy without TTA

| flip | n | mean, % | std, pp | 95% CI, pp | paper, % | ours − paper, pp |
|---|---|---|---|---|---|---|
| none | 50 | 91.195 | 0.149 | ±0.042 | — | — |
| random | 50 | 92.511 | 0.190 | ±0.054 | — | — |
| alternating | 50 | 92.794 | 0.153 | ±0.043 | — | — |

| contrast | pairs | mean diff, pp | 95% CI, pp | p (paired t) | p (Welch) | corr |
|---|---|---|---|---|---|---|
| alternating − random | 50 | 0.283 | [0.207, 0.359] | 1.1e-09 | 1.2e-12 | -0.20 |
| random − none | 50 | 1.316 | [1.251, 1.381] | 1.5e-39 | 7.6e-59 | 0.12 |
| alternating − none | 50 | 1.599 | [1.540, 1.657] | 1.1e-45 | 5.3e-74 | 0.07 |

### Accuracy with TTA

| flip | n | mean, % | std, pp | 95% CI, pp | paper, % | ours − paper, pp |
|---|---|---|---|---|---|---|
| none | 50 | 92.367 | 0.137 | ±0.039 | — | — |
| random | 50 | 93.492 | 0.146 | ±0.042 | — | — |
| alternating | 50 | 93.686 | 0.102 | ±0.029 | — | — |

| contrast | pairs | mean diff, pp | 95% CI, pp | p (paired t) | p (Welch) | corr |
|---|---|---|---|---|---|---|
| alternating − random | 50 | 0.195 | [0.141, 0.248] | 2.7e-09 | 1.7e-11 | -0.14 |
| random − none | 50 | 1.125 | [1.076, 1.173] | 2.1e-42 | 5.1e-62 | 0.29 |
| alternating − none | 50 | 1.319 | [1.268, 1.371] | 2.5e-44 | 4.5e-71 | -0.13 |

mean wall time per run, s: 6.8 (n=150)

## epochs = 10, translate = 2

### Accuracy without TTA

| flip | n | mean, % | std, pp | 95% CI, pp | paper, % | ours − paper, pp |
|---|---|---|---|---|---|---|
| none | 50 | 92.293 | 0.133 | ±0.038 | 92.31 | -0.013 |
| random | 50 | 93.140 | 0.201 | ±0.057 | 93.10 | 0.041 |
| alternating | 50 | 93.301 | 0.171 | ±0.049 | 93.28 | 0.021 |

| contrast | pairs | mean diff, pp | 95% CI, pp | p (paired t) | p (Welch) | corr |
|---|---|---|---|---|---|---|
| alternating − random | 50 | 0.161 | [0.090, 0.232] | 3.3e-05 | 3.9e-05 | 0.11 |
| random − none | 50 | 0.847 | [0.791, 0.904] | 2.6e-33 | 8.0e-41 | 0.35 |
| alternating − none | 50 | 1.008 | [0.952, 1.065] | 7.7e-37 | 8.3e-53 | 0.16 |

### Accuracy with TTA

| flip | n | mean, % | std, pp | 95% CI, pp | paper, % | ours − paper, pp |
|---|---|---|---|---|---|---|
| none | 50 | 93.411 | 0.121 | ±0.035 | 93.41 | 0.004 |
| random | 50 | 93.951 | 0.138 | ±0.039 | 93.95 | 0.002 |
| alternating | 50 | 94.034 | 0.117 | ±0.033 | 94.02 | 0.016 |

| contrast | pairs | mean diff, pp | 95% CI, pp | p (paired t) | p (Welch) | corr |
|---|---|---|---|---|---|---|
| alternating − random | 50 | 0.084 | [0.029, 0.138] | 0.003 | 0.001 | -0.13 |
| random − none | 50 | 0.539 | [0.487, 0.592] | 9.6e-26 | 2.7e-37 | -0.02 |
| alternating − none | 50 | 0.623 | [0.577, 0.669] | 2.4e-31 | 5.5e-46 | 0.08 |

mean wall time per run, s: 6.9 (n=150)

## epochs = 10, translate = 4

### Accuracy without TTA

| flip | n | mean, % | std, pp | 95% CI, pp | paper, % | ours − paper, pp |
|---|---|---|---|---|---|---|
| none | 50 | 92.245 | 0.143 | ±0.041 | — | — |
| random | 50 | 92.967 | 0.164 | ±0.047 | — | — |
| alternating | 50 | 93.143 | 0.167 | ±0.047 | — | — |

| contrast | pairs | mean diff, pp | 95% CI, pp | p (paired t) | p (Welch) | corr |
|---|---|---|---|---|---|---|
| alternating − random | 50 | 0.176 | [0.112, 0.240] | 1.2e-06 | 6.8e-07 | 0.08 |
| random − none | 50 | 0.722 | [0.664, 0.781] | 1.7e-29 | 1.2e-41 | 0.11 |
| alternating − none | 50 | 0.898 | [0.835, 0.962] | 4.7e-32 | 4.3e-49 | -0.04 |

### Accuracy with TTA

| flip | n | mean, % | std, pp | 95% CI, pp | paper, % | ours − paper, pp |
|---|---|---|---|---|---|---|
| none | 50 | 93.446 | 0.147 | ±0.042 | — | — |
| random | 50 | 93.863 | 0.130 | ±0.037 | — | — |
| alternating | 50 | 93.933 | 0.127 | ±0.036 | — | — |

| contrast | pairs | mean diff, pp | 95% CI, pp | p (paired t) | p (Welch) | corr |
|---|---|---|---|---|---|---|
| alternating − random | 50 | 0.070 | [0.025, 0.116] | 0.003 | 0.008 | 0.22 |
| random − none | 50 | 0.417 | [0.369, 0.465] | 1.2e-22 | 5.2e-27 | 0.26 |
| alternating − none | 50 | 0.487 | [0.436, 0.538] | 1.6e-24 | 4.7e-32 | 0.16 |

mean wall time per run, s: 6.9 (n=150)

## epochs = 20, translate = 2

### Accuracy without TTA

| flip | n | mean, % | std, pp | 95% CI, pp | paper, % | ours − paper, pp |
|---|---|---|---|---|---|---|
| none | 50 | 92.785 | 0.145 | ±0.041 | 92.82 | -0.032 |
| random | 50 | 93.772 | 0.124 | ±0.035 | 93.74 | 0.027 |
| alternating | 50 | 93.861 | 0.144 | ±0.041 | 93.87 | -0.004 |

| contrast | pairs | mean diff, pp | 95% CI, pp | p (paired t) | p (Welch) | corr |
|---|---|---|---|---|---|---|
| alternating − random | 50 | 0.089 | [0.031, 0.147] | 0.003 | 0.001 | -0.15 |
| random − none | 50 | 0.987 | [0.938, 1.035] | 1.7e-39 | 4.9e-58 | 0.20 |
| alternating − none | 50 | 1.076 | [1.019, 1.132] | 3.2e-38 | 1.4e-59 | 0.06 |

### Accuracy with TTA

| flip | n | mean, % | std, pp | 95% CI, pp | paper, % | ours − paper, pp |
|---|---|---|---|---|---|---|
| none | 50 | 93.850 | 0.140 | ±0.040 | 93.85 | -0.003 |
| random | 50 | 94.593 | 0.151 | ±0.043 | 94.56 | 0.036 |
| alternating | 50 | 94.638 | 0.124 | ±0.035 | 94.65 | -0.015 |

| contrast | pairs | mean diff, pp | 95% CI, pp | p (paired t) | p (Welch) | corr |
|---|---|---|---|---|---|---|
| alternating − random | 50 | 0.045 | [-0.003, 0.094] | 0.066 | 0.103 | 0.24 |
| random − none | 50 | 0.743 | [0.680, 0.805] | 1.1e-28 | 6.1e-45 | -0.14 |
| alternating − none | 50 | 0.788 | [0.731, 0.845] | 1.0e-31 | 1.7e-50 | -0.15 |

mean wall time per run, s: 13.3 (n=150)
