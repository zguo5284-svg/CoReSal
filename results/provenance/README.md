# Model directory

All 17 files contain only the trained model tensors. Each file was checked against its original epoch-150 checkpoint using exact tensor equality and a strict state-dictionary load. Each also passed a ten-step CPU inference smoke test. The original CUDA results are recorded in the [experiment index](../index.csv).

| Dataset | Variant | Training seed | Updates | File |
|:--|:--|--:|--:|:--|
| ORSSD | C | 42 | 45000 | [CoReSal-ORSSD.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-ORSSD.safetensors) |
| EORSSD | C | 42 | 105000 | [CoReSal-EORSSD.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD.safetensors) |
| ORSI-4199 | C | 42 | 150000 | [CoReSal-ORSI-4199.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-ORSI-4199.safetensors) |
| EORSSD | R0 | 42 | 105000 | [CoReSal-EORSSD-R0-42.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R0-42.safetensors) |
| EORSSD | R1 | 42 | 105000 | [CoReSal-EORSSD-R1-42.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R1-42.safetensors) |
| EORSSD | R2 | 42 | 105000 | [CoReSal-EORSSD-R2-42.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R2-42.safetensors) |
| EORSSD | C | 123 | 105000 | [CoReSal-EORSSD-C-123.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-C-123.safetensors) |
| EORSSD | R0 | 123 | 105000 | [CoReSal-EORSSD-R0-123.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R0-123.safetensors) |
| EORSSD | R1 | 123 | 105000 | [CoReSal-EORSSD-R1-123.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R1-123.safetensors) |
| EORSSD | R2 | 123 | 105000 | [CoReSal-EORSSD-R2-123.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R2-123.safetensors) |
| EORSSD | C | 2026 | 105000 | [CoReSal-EORSSD-C-2026.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-C-2026.safetensors) |
| EORSSD | R0 | 2026 | 105000 | [CoReSal-EORSSD-R0-2026.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R0-2026.safetensors) |
| EORSSD | R1 | 2026 | 105000 | [CoReSal-EORSSD-R1-2026.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R1-2026.safetensors) |
| EORSSD | R2 | 2026 | 105000 | [CoReSal-EORSSD-R2-2026.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-R2-2026.safetensors) |
| ORSI-4199 | R0 | 42 | 150000 | [CoReSal-ORSI-4199-R0-42.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-ORSI-4199-R0-42.safetensors) |
| EORSSD | A | 42 | 105000 | [CoReSal-EORSSD-A-42.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-A-42.safetensors) |
| EORSSD | B | 42 | 105000 | [CoReSal-EORSSD-B-42.safetensors](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD-B-42.safetensors) |

[File digests](SHA256SUMS) · [Original-to-public checkpoint mapping](checkpoints.csv) · [Numerical source digests](source_sha256.json)

C is the full model. A and B change the trajectory weight. R0, R1 and R2 are retrained variants. Frozen inference interventions all use the EORSSD C file at seed 42. For `predict.py`, pass the experiment variant in addition to its matching file. For `reproduce.py`, the run ID resolves both.
