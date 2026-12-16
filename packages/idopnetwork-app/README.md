# idopNetwork App

Interactive Streamlit web application for the **idopNetwork v2.0** platform.

- **Hosted Web Server:** [https://yuwang.space/idopnetwork/](https://yuwang.space/idopnetwork/)
- **Source Repository:** [https://github.com/Yu-Wang-0923/idopNetworkAPP](https://github.com/Yu-Wang-0923/idopNetworkAPP)

## Installation

```bash
pip install idopnetwork-app
```

## Usage

```bash
idopnetwork-app
```

## Workflow Summary

1. **Curve Fitting**: Upload CSV tables and fit quasi-dynamic power-law curves or denoise continuous time series via SWT; export `curve_fitting_export.zip`.
2. **FunClu**: Upload `curve_fitting_export.zip`, run BIC scan and EM clustering, and export `funclu_k_export.zip`.
3. **NetRecon**: Reconstruct single-layer (`curve_fitting_export.zip`) or multi-layer (`funclu_k_export.zip`) IDOP networks, inspect interactive network graphs and **Multilayer network overview** (SVG/HTML export), and export network ZIPs.
4. **NetAnal**: Upload single- or multi-layer NetRecon ZIPs to compute GLMY regular persistent path homology ($\beta_0$–$\beta_2$), barcodes, filtration processes, and homology representatives.
