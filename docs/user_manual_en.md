# idopNetwork v2.0 User Manual

- **Public Web Server:** [https://yuwang.space/idopnetwork/](https://yuwang.space/idopnetwork/)
- **Source Repository:** [https://github.com/Yu-Wang-0923/idopNetworkAPP](https://github.com/Yu-Wang-0923/idopNetworkAPP)
- **PyPI Packages:** `idopnetwork` (core library) and `idopnetwork-app` (web application)

No account or registration is required to use the hosted web server. The interface opens in English by default (`?lang=en`) and can be switched to Chinese (`?lang=zh`) at any time from the top of the sidebar.

---

## 1. Workflow Overview

idopNetwork v2.0 implements a four-stage modular pipeline with versioned ZIP archives passed between stages for full reproducibility:

```text
CSV observations ──► [1. Curve Fitting] ──► curve_fitting_export.zip
                                                │
                       ┌────────────────────────┴────────────────────────┐
                       ▼ (multi-layer route)                             ▼ (single-layer route)
                [2. FunClu] ──► funclu_k_export.zip ──► [3. NetRecon] ◄──┘
                                                              │
                                        single_layer / multi_layer_idopnetwork_export.zip
                                                              │
                                                              ▼
                                                        [4. NetAnal] (GLMY Path Homology)
```

---

## 2. Module 1 — Curve Fitting

### Input Format
Upload one or more `.csv` files where:
- The **first column** is the sample ID (quasi-dynamic mode) or time index in seconds (dynamic mode).
- The **remaining columns** are numeric features (genes, taxa, metabolites, traits, or signal channels) with unique column names.

Bundled example datasets can be downloaded from the **Sample data & instructions** expander on the Curve Fitting page.

### Analysis Modes
1. **Quasi-dynamic (default)**:
   - Applies up to two sequential column transforms (`None`, `Z_min_add1`, `Log10_1p`, `Minmax_0_1`).
   - Orders samples by $\log(1 + \sum_j y_{ij})$ into a habitat/niche index, trims the lowest percentage of rows if requested, and fits power-law curves $y = a \cdot x^b$ sampled at `Sample points`.
2. **Dynamic**:
   - Applies per-channel Stationary Wavelet Transform (SWT) soft-threshold denoising (`Wavelet`, `SWT level`, `Threshold alpha`).
   - Keeps the same three-table export contract (`quasi_dynamic.csv` = raw signal, `curve_sample.csv` = SWT-denoised signal, `curve_params.csv` = per-channel SWT diagnostics).

### Outputs
- Interactive publication-grade SVG/PNG figure panel (with physical mm canvas sizing, typography controls, and pagination) or per-channel ECG fitting plots.
- `curve_fitting_export.zip` for downstream **FunClu** or single-layer **NetRecon**.

---

## 3. Module 2 — Functional Clustering (FunClu)

Upload `curve_fitting_export.zip` under the **Data** tab.

- **FunClu-BIC**: Scans $K \in [2, \lfloor\sqrt{n}\rfloor]$ across multiple random seeds and aggregates BIC and Silhouette Index (SI) to recommend an optimal cluster count $K$.
- **FunClu-K**: Fits a multivariate Gaussian mixture EM model with SAD(1) covariance for the chosen $K$, displaying cluster sizes, weights, and interactive multi-condition cluster profile figures (SVG/PNG export).
- **Export**: Download `funclu_k_export.zip`, containing cluster labels (`labels.csv`), sizes (`cluster_sizes.csv`), cluster-center trajectories (`cluster_centers/`), and per-module member trajectories (`cluster_members/`) for multi-layer network reconstruction.

---

## 4. Module 3 — Network Reconstruction (NetRecon)

NetRecon supports both **Single-layer (`IdopNetwork`)** (input: `curve_fitting_export.zip`) and **Multi-layer (`Multi-Layer IdopNetwork`)** (input: `funclu_k_export.zip`) reconstruction.

### Single-layer batches
When the input ZIP contains multiple conditions, choose **Run all conditions** to fit an independent network for each condition using the same settings. To fit just one, select it in **Data Overview** and choose **Run only**. Each run replaces the previous results.

Use **View results for condition** to inspect a network without refitting. **Export** downloads one ZIP with a folder for each successful condition. Network Analysis accepts this ZIP directly. Failed conditions are listed on the construction page. Individual runs keep the original flat ZIP layout.

If two or more networks were built, click **Compare all condition networks**. Each cell shows one condition. The initial layout uses pooled out-degree, and shared nodes move together. Edge widths and the weight filter use a common scale across all conditions. The view includes nonzero interactions between distinct nodes. Adjust **Columns** to reflow the grid. **Edge width** scales all edge widths together from 10% to 300% of the original thickness. Both the interactive HTML and the static SVG retain this setting.

### Construction Algorithms
1. **ASGL + BIC (default)**: Legendre polynomial basis expansion with adaptive sparse group LASSO and `cvxpy`-constrained effect decomposition over a BIC grid for `max_order`.
2. **LASSO + ODE (static idop)**: Multi-window LASSO frequency thresholding on raw data for cross-edge support selection, coupled with a monotone constrained ODE solver.
3. **idopECG(4) (dynamic / Shapley)**: Full-record dynamic ODE solver designed for continuous time-series outputs from Dynamic Curve Fitting. Uses sliding-window LASSO for edge selection, centered Legendre polynomials ($P_1$–$P_3$) for cross-terms with interaction-first sequential orthogonalization and Shapley averaging, and an integrated Fourier basis for self-terms. Edge weights represent signed energy shares (`sign * weight`).

For both static algorithms, the diagonal of `adjacency_matrix.csv` and the self-loops in `from_to.csv` include the fitted initial value. With `mean`, the weight is the initial value plus the mean self-effect increment. With `integral`, it is the initial value times the time span plus the trapezoidal integral of the increment. The exported `effect/*.csv` tables keep the increments. When `params.csv` reports `self_loop_includes_initial=True`, do not add the initial value to the matrix again.

### Visualizations & Export
- **Interaction Network**: Interactive HTML network plot with edge-weight threshold slider, node/edge styling, and synchronized in/out-degree distributions.
- **Multilayer network overview** (multi-layer tab): Combined cross-condition inter-module and intra-module matrix view with drag-and-drop layout editing and SVG/HTML export.
- **Effect Decomposition**: Independent self-effect and interaction-effect curves per target node (including windowed ECG effect decomposition).
- **Adjacency Matrix & Heatmap**: Raw or separately normalized off-diagonal/diagonal heatmaps.
- **Export ZIP**: `single_layer_idopnetwork_export.zip` or `multi_layer_idopnetwork_export.zip` containing `adjacency_matrix.csv`, `from_to.csv`, `params.csv`, and `effect/*.csv` (plus `dynamic/` diagnostics in dynamic mode).

---

## 5. Module 4 — Network Analysis (NetAnal / GLMY Path Homology)

Upload `single_layer_idopnetwork_export.zip` or `multi_layer_idopnetwork_export.zip` in the **Uploaded Data** tab.

- Computes **GLMY regular persistent path homology** over $\mathbb{F}_2$ for dimensions $\beta_0, \beta_1, \beta_2$ under filtration $G_t = (V, \{(u,v) : |w(u,v)| \le t\})$, preserving edge directionality without symmetrization.
- **Modes**:
  - `all_edges_colored`: Computes homology on all directed edges simultaneously while coloring positive (red) and negative (blue) edges.
  - `separate_signs`: Additionally computes homology separately on the positive-edge and negative-edge subgraphs.
- **Batch Multi-layer Mode**: Automatically detects all inter-cluster and intra-cluster sub-networks in a multi-layer ZIP and runs GLMY across all selected sub-networks in one pass, exporting a unified summary table (`summary.csv`), PNG/SVG/PDF figures, and per-stage tables (`barcode.csv`, `snapshots.csv`, `paths.csv`).

---

## 6. Local Installation & Python API

```bash
pip install idopnetwork-app
idopnetwork-app
```

For headless scripting and reproducible pipelines, see the Python API examples in [README.md](../README.md).
