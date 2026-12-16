# idopNetwork

A Python toolkit for complex systems data analysis, implementing:

- **Curve Fitting**: Power-law fitting `y = a·x^b` with data transformation and quasi-dynamic ranking
- **Functional Clustering (FunClu)**: EM Gaussian mixture clustering with power-mean models
- **Network Reconstruction (NetRecon)**: Legendre basis expansion + constrained sparse regression (IDOPRegressor)
- **Network Analysis (NetAnal)**: GLMY persistent path homology

## Installation

```bash
pip install idopnetwork
```

For PyTorch-based clustering (FunClu) extras:

```bash
pip install idopnetwork[ml]
```

## Usage

```python
from idopnetwork.curve_fitting import power_fitting, get_power_function_sample
from idopnetwork.clustering import FunClu
from idopnetwork.network import IDOPRegressor
from idopnetwork.analysis.regular_glmy.workflow import run_regular_glmy
```

## Citation

If you use idopNetwork in your research, please cite:

> Wang, Y. et al. "idopNetwork: An integrative platform for complex systems analysis." (in preparation)
