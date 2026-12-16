# Reproducibility Scripts for *idopNetwork Web* (*Bioinformatics* Application Note)

This directory contains the scripts used to generate all quantitative case-study results, robustness validations, scalability benchmarks, and publication figures for the *idopNetwork Web* manuscript:

- `run_case_studies.py`: End-to-end 4-module *Boechera stricta* leaf/root microbiome analysis (88 paired plants × 84 core OTUs), 12-lead 100 Hz ECG dynamic ODE + GLMY analysis, and single-layer scalability benchmark.
- `run_validation_and_benchmarks.py`: Plant-level bootstrap stability ($B=20$), denser `LASSO+ODE` ($\beta_1$) check, synthetic coupled-signal benchmark, and 500-OTU FunClu multilayer scalability benchmark.
- `generate_figures.py`: Generates Figures 1, 2, and Supplementary Figure S1 in vector PDF and 300 DPI PNG formats.

The paired *Boechera stricta* leaf and root microbiome example (`boechera_microbiome_example.zip`) and the 12-lead 100 Hz ECG recording (`ecg_100hz.csv`) are bundled directly inside `packages/idopnetwork-app/src/idopnetwork_app/data/` and can also be loaded with one click in the web interface at [https://yuwang.space/idopnetwork/](https://yuwang.space/idopnetwork/).
