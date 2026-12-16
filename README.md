# idopNetwork v2.0

[![CI](https://github.com/Yu-Wang-0923/idopNetworkAPP/actions/workflows/ci.yml/badge.svg)](https://github.com/Yu-Wang-0923/idopNetworkAPP/actions/workflows/ci.yml)
[![PyPI - idopnetwork](https://img.shields.io/pypi/v/idopnetwork?label=pypi%20idopnetwork)](https://pypi.org/project/idopnetwork/)
[![PyPI - idopnetwork-app](https://img.shields.io/pypi/v/idopnetwork-app?label=pypi%20idopnetwork-app)](https://pypi.org/project/idopnetwork-app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**idopNetwork v2.0** is an open-source Python toolkit and interactive web platform for reconstructing and topologically dissecting **Informative, Dynamic, Omnidirectional, and Personalized (IDOP) networks** from static cross-sectional omics/phenotypic data and continuous biomedical time-series data.

- **Public Web Server (free, no registration required):** [https://yuwang.space/idopnetwork/](https://yuwang.space/idopnetwork/)
- **English User Guide:** [docs/user_manual_en.md](docs/user_manual_en.md)
- **Chinese Manual (LaTeX / PDF):** [docs/user_manual.pdf](docs/user_manual.pdf)

---

## Key Capabilities

idopNetwork v2.0 unifies four sequential, reproducible modules available both through a no-code web interface and a programmatic Python API:

1. **Curve Fitting (`Curve Fitting`)**
   - *Quasi-dynamic mode*: column transformations (`Z_min_add1`, `Log10_1p`, `Minmax_0_1`), row-sum ordering into habitat/niche index, and allometric power-law fitting ($y = a x^b$).
   - *Dynamic mode*: per-channel stationary wavelet transform (SWT) soft-threshold denoising for continuous multi-channel time-series recordings (e.g., 12-lead ECG).
   - Interactive publication-grade SVG/PNG figure panel with physical millimeter sizing.

2. **Functional Clustering (`FunClu`)**
   - Multivariate Gaussian mixture EM clustering with power-mean trajectories and SAD(1) covariance structure across multiple conditions.
   - Multi-seed BIC / Silhouette Index (SI) scan with elbow-based optimal $K$ recommendation to partition high-dimensional features into functional modules.

3. **Network Reconstruction (`NetRecon`)**
   - **ASGL + BIC**: Legendre polynomial basis expansion with constrained multi-task sparse regression (`IDOPRegressor`) and BIC order selection.
   - **LASSO + ODE (static idop)**: multi-window LASSO frequency thresholding coupled with a monotone constrained ODE solver (`StaticIDOPRegressor`).
   - **idopECG(4) (dynamic / Shapley)**: full-record dynamic ODE solver (`DynamicIDOPRegressor`) combining sliding-window LASSO edge selection, centered Legendre cross-terms, interaction-first sequential orthogonalization with Shapley averaging, and integrated Fourier self-terms.
   - **Single-layer & Multi-layer networks**: inter-module and intra-module reconstruction, interactive HTML network & degree-distribution views, effect decomposition, and combined multi-layer overview SVG export.

4. **Topological Network Analysis (`NetAnal`)**
   - Native Python **GLMY regular persistent path homology** over $\mathbb{F}_2$ ($\beta_0, \beta_1, \beta_2$) for directed weighted networks without undirected symmetrization.
   - Supports signed-edge coloring (`all_edges_colored`) and signed subgraph decomposition (`separate_signs`), batch multi-layer execution, persistence barcodes, filtration-stage visualization, and $\beta_1/\beta_2$ homology representatives.

---

## Repository Structure

This monorepo contains two independently installable Python packages:

- `packages/idopnetwork/` — Core scientific computing library (`idopnetwork` on PyPI)
- `packages/idopnetwork-app/` — Streamlit web application and CLI (`idopnetwork-app` on PyPI)
- `tests/` — Unit, workflow, and Streamlit UI test suite (`pytest`)
- `docs/` — English user guide, Chinese LaTeX manual, and solver specifications

---

## Installation

### From PyPI (recommended)

```bash
# Core Python library only
pip install idopnetwork

# Core library + local web application (CLI)
pip install idopnetwork-app
```

Optional PyTorch extras for FunClu:

```bash
pip install "idopnetwork[ml]"
```

### From Source (development)

```bash
git clone https://github.com/Yu-Wang-0923/idopNetworkAPP.git
cd idopNetworkAPP
pip install -e packages/idopnetwork
pip install -e packages/idopnetwork-app
```

---

## Quick Start

### 1. Launch the Local Web Application

```bash
idopnetwork-app
```

Or run the monorepo entrypoint directly:

```bash
streamlit run Home.py
```

The interface opens in English by default (`?lang=en`) and supports one-click switching between English and Chinese (`?lang=zh`) in the sidebar.

### 2. Minimal Python API Example

```python
import numpy as np
import pandas as pd
from idopnetwork.curve_fitting import power_fitting, preprocess
from idopnetwork.clustering import FunClu
from idopnetwork.network import IDOPRegressor
from idopnetwork.analysis.regular_glmy.workflow import run_regular_glmy

# 1. Quasi-dynamic power-law fitting
rng = np.random.default_rng(42)
raw = pd.DataFrame(rng.uniform(1, 20, size=(30, 8)), columns=[f"G{i}" for i in range(8)])
transformed = preprocess(preprocess(raw, "Z_min_add1"), "Log10_1p")
sums = transformed.sum(axis=1).to_numpy()
order = np.argsort(sums, kind="stable")
quasi = transformed.iloc[order].copy()
quasi.index = pd.Index(np.log1p(sums[order]), name="quasi time")
params, samples = power_fitting(quasi, n_samples=30)

# 2. Functional clustering (EM with SAD1 covariance)
funclu = FunClu(n_components=2, random_state=42).fit([samples])
labels = funclu.labels_

# 3. Single-layer IDOP network reconstruction
model = IDOPRegressor(max_order=1, nonneg_self=True).fit(samples, quasi)
adj = model.adjacency_matrix(samples)

# 4. GLMY regular persistent path homology (F_2, beta_0 - beta_2)
edges = adj.stack().reset_index()
edges.columns = ["from", "to", "weight"]
edges = edges[edges["weight"].abs() > 0]
glmy = run_regular_glmy(edges, mode="all_edges_colored")
```

For full-record dynamic time-series reconstruction (e.g., 12-lead ECG):

```python
from importlib.resources import files
from idopnetwork_app.curve_fitting_workflow import fit_uploaded_csv
from idopnetwork.network.dynamic_idop import DynamicIDOPRegressor

ecg_bytes = (files("idopnetwork_app") / "data" / "ecg_100hz.csv").read_bytes()
tables = fit_uploaded_csv(ecg_bytes, data_mode="dynamic")
dyn_model = DynamicIDOPRegressor().fit(tables["curve_sample"])
network_table = dyn_model.network_
```

---

## Running Tests

```bash
pip install pytest
pytest -v
```

---

## Citation

If you use **idopNetwork** in your research, please cite:

- Dong, A., Wu, S., Che, J., Wang, Y., & Wu, R. (2023). idopNetwork: A network tool to dissect spatial community ecology. *Methods in Ecology and Evolution*, 14(9), 2272–2283. https://doi.org/10.1111/2041-210X.14172
- Wu, R., & Jiang, L. (2021). Recovering dynamic networks in big static datasets. *Physics Reports*, 912, 1–57. https://doi.org/10.1016/j.physrep.2021.01.003
- Yang, D., Jin, Y., He, X., et al. (2021). Inferring multilayer interactome networks shaping phenotypic plasticity and evolution. *Nature Communications*, 12, 5305. https://doi.org/10.1038/s41467-021-25086-5

---

## License

Released under the [MIT License](LICENSE). Maintained by the Beijing Key Laboratory of Topological Statistics and Applications for Complex Systems, Beijing Institute of Mathematical Sciences and Applications (BIMSA).
