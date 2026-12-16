# idopNetwork

Core Python library for **Informative, Dynamic, Omnidirectional, and Personalized (IDOP) network** reconstruction and topological data analysis:

- **Curve Fitting**: Quasi-dynamic power-law fitting (`y = a·x^b`) and SWT soft-threshold denoising for continuous time-series data
- **Functional Clustering (`FunClu`)**: EM Gaussian mixture clustering with SAD(1) covariance and multi-seed BIC/SI selection
- **Network Reconstruction (`NetRecon`)**: ASGL + BIC (`IDOPRegressor`), multi-window LASSO + constrained monotone ODE (`StaticIDOPRegressor`), and full-record dynamic Fourier–Legendre / Shapley ODE (`DynamicIDOPRegressor`)
- **Topological Network Analysis (`NetAnal`)**: GLMY regular persistent path homology over $\mathbb{F}_2$ ($\beta_0$–$\beta_2$)

## Web Platform

Try the free, no-registration web application at: [https://yuwang.space/idopnetwork/](https://yuwang.space/idopnetwork/)

## Installation

```bash
pip install idopnetwork
```

For optional PyTorch extras:

```bash
pip install "idopnetwork[ml]"
```

## Usage

```python
from idopnetwork.curve_fitting import power_fitting, get_power_function_sample
from idopnetwork.clustering import FunClu
from idopnetwork.network import IDOPRegressor
from idopnetwork.network.dynamic_idop import DynamicIDOPRegressor
from idopnetwork.analysis.regular_glmy.workflow import run_regular_glmy
```

## Citation

If you use `idopnetwork` in your research, please cite:

> Dong, A., Wu, S., Che, J., Wang, Y., & Wu, R. (2023). idopNetwork: A network tool to dissect spatial community ecology. *Methods in Ecology and Evolution*, 14(9), 2272–2283. https://doi.org/10.1111/2041-210X.14172
