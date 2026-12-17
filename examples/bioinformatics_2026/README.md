# Reproducibility Scripts for *idopNetwork Web* (*Bioinformatics* Application Note)

This directory contains self-contained, path-portable scripts that reproduce all case studies, robustness validations, scalability benchmarks, and publication figures from the bundled datasets inside `idopnetwork-app`:

```bash
pip install -e packages/idopnetwork
pip install -e packages/idopnetwork-app

python examples/bioinformatics_2026/run_case_studies.py
python examples/bioinformatics_2026/run_validation_and_benchmarks.py
python examples/bioinformatics_2026/generate_figures.py
```

Outputs are written to `examples/bioinformatics_2026/output/` (override via `--out-dir` / `--results-dir` / `--figures-dir`).

- `run_case_studies.py`: End-to-end 4-module *Boechera stricta* leaf/root microbiome analysis (88 paired plants × 84 core OTUs), 12-lead 100 Hz ECG dynamic ODE + GLMY analysis, and single-layer scalability benchmark ($p = 10, 20, 40, 84$).
- `run_validation_and_benchmarks.py`: Plant-level bootstrap stability ($B = 20$), denser `LASSO+ODE` ($\beta_1$) check, ECG split-half reproducibility and Fourier-order ablation, synthetic 6-channel coupled signal benchmark, and $p = 500$ FunClu multilayer scalability test.
- `generate_figures.py`: Generates Figures 1, 2, and Supplementary Figure S1 in vector PDF and 300 DPI PNG formats.

Both bundled datasets (`boechera_microbiome_example.zip` and `ecg_100hz.csv`) can also be loaded with one click in the public web application at [https://yuwang.space/idopnetwork/](https://yuwang.space/idopnetwork/).
