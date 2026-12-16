"""Monotone state-basis effect decomposition solver.

The supplied power-law trajectories are the inputs to the rate functions. For a
target with initial value ``x0``, fit ``y - x0`` against integrals of the rates
over the union of the sampled knots and observation grid. The constant drift
belongs to the target's self term.
"""

from __future__ import annotations

import csv
from typing import Any

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import legvander
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import Bounds, LinearConstraint, minimize

# Power-law trajectories can be almost collinear. On the unit-norm design,
# a singular direction smaller than this fraction of the leading direction
# is not distinguished by the unpenalized fit.
RANK_RTOL = 1e-10


def _time_grid(time: np.ndarray) -> np.ndarray:
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or time.size == 0 or not np.all(np.isfinite(time)):
        raise ValueError("time must be a nonempty finite one-dimensional grid")
    if np.any(np.diff(time) <= 0):
        raise ValueError("time must be strictly increasing")
    return time


def _rate_basis(
    time: np.ndarray,
    states: np.ndarray,
    order: int,
    kind: str,
    *,
    state_min: np.ndarray,
    state_max: np.ndarray,
    time_min: float,
    time_max: float,
) -> np.ndarray:
    """Return rate values with axes (time, source, polynomial)."""
    time = _time_grid(time)
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[0] != len(time) or not np.isfinite(states).all():
        raise ValueError("states must be a finite time-by-source matrix")
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("basis order must be a positive integer")

    if kind == "S":
        lower = np.asarray(state_min, dtype=float)
        upper = np.asarray(state_max, dtype=float)
        if lower.shape != (states.shape[1],) or upper.shape != lower.shape:
            raise ValueError("state limits must have one value per source")
        width = upper - lower
        if not (np.isfinite(lower).all() and np.isfinite(width).all()) or (width < 0).any():
            raise ValueError("state scaling limits must be finite and ordered")
        scaled = 2 * ((states - lower) / np.where(width > 0, width, 1.0)) - 1
        scaled[:, width == 0] = 0.0
        rates = legvander(scaled, order)[..., 1:]
        rates[:, width == 0, :] = 0.0
    elif kind == "T":
        if not (np.isfinite(time_min) and np.isfinite(time_max) and time_max > time_min):
            raise ValueError("training time limits must be finite and increasing")
        scaled = 2 * ((time - time_min) / (time_max - time_min)) - 1
        rates = states[:, :, None] * legvander(scaled, order - 1)[:, None, :]
    else:
        raise ValueError("basis kind must be 'S' or 'T'")

    return rates


def integrated_basis(
    time: np.ndarray,
    states: np.ndarray,
    order: int,
    kind: str,
    *,
    state_min: np.ndarray,
    state_max: np.ndarray,
    time_min: float,
    time_max: float,
    at: np.ndarray | None = None,
    monotone_effects: bool = False,
) -> np.ndarray:
    """Integrate nodal rates, optionally sampling their primitive within the grid."""
    rates = _rate_basis(
        time,
        states,
        order,
        kind,
        state_min=state_min,
        state_max=state_max,
        time_min=time_min,
        time_max=time_max,
    )
    if monotone_effects:
        if kind != "S" or order != 1:
            raise ValueError("monotone effects require first-order S state bases")
        rates = (rates + 1.0) / 2.0
        rates[:, np.asarray(state_max) == np.asarray(state_min), :] = 0.0
    integrals = cumulative_trapezoid(rates, time, axis=0, initial=0.0)
    if at is not None:
        at = _time_grid(at)
        time = np.asarray(time)
        if at[0] < time[0] or at[-1] > time[-1]:
            raise ValueError("integral sampling times must lie inside the rate grid")
        left = np.searchsorted(time, at, side="right") - 1
        right = np.minimum(left + 1, len(time) - 1)
        delta = at - time[left]
        integrals = integrals[left]
        partial = delta > 0
        if np.any(partial):
            i, j = left[partial], right[partial]
            h = delta[partial, None, None]
            fraction = h / (time[j] - time[i])[:, None, None]
            average = (1 - 0.5 * fraction) * rates[i] + 0.5 * fraction * rates[j]
            integrals[partial] += h * average
    if not np.isfinite(integrals).all():
        raise ValueError("basis integrals exceeded the finite numerical range")
    return integrals


def solve_target(
    time: np.ndarray,
    y: np.ndarray,
    x0: float,
    self_basis: np.ndarray,
    cross_basis: np.ndarray,
    *,
    ridge: float = 0.0,
    nonneg_self: bool = False,
    observed_rows: np.ndarray | None = None,
    shape_rates: np.ndarray | None = None,
    self_direction: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Estimate [drift, self coefficients, source-major cross coefficients]."""
    time = _time_grid(time)
    n = len(time)
    y = np.asarray(y, dtype=float)
    self_basis = np.asarray(self_basis, dtype=float)
    cross_basis = np.asarray(cross_basis, dtype=float)
    if observed_rows is None:
        observed_rows = np.arange(n)
    observed_rows = np.asarray(observed_rows)
    if (
        observed_rows.ndim != 1
        or not np.issubdtype(observed_rows.dtype, np.integer)
        or np.any(observed_rows < 0)
        or np.any(observed_rows >= n)
    ):
        raise ValueError("observed_rows must be one grid index per observation")
    if (
        n < 2
        or len(observed_rows) < 2
        or y.shape != observed_rows.shape
        or not np.isfinite(y).all()
        or not np.isfinite(x0)
    ):
        raise ValueError(
            "a target needs at least two finite observations and a finite initial value"
        )
    if self_basis.ndim != 2 or self_basis.shape[0] != n:
        raise ValueError("self_basis must be a time-by-order matrix")
    if cross_basis.ndim != 3 or cross_basis.shape[0] != n:
        raise ValueError("cross_basis must have axes (time, selected source, order)")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and nonnegative")
    if (nonneg_self or shape_rates is not None) and x0 < 0:
        raise ValueError(
            "nonnegative self trajectory is infeasible at the supplied negative initial value"
        )

    design = np.column_stack((time - time[0], self_basis, cross_basis.reshape(n, -1)))
    if not np.isfinite(design).all():
        raise ValueError("the integrated design contains nonfinite values")
    peak = np.max(np.abs(design), axis=0)
    peak[peak == 0] = 1.0
    design /= peak
    norms = np.linalg.norm(design[observed_rows], axis=0)
    norms[norms == 0] = 1.0
    design /= norms
    response = y - x0
    if not np.isfinite(response).all():
        raise ValueError("target displacement exceeded the finite numerical range")
    response_scale = max(float(np.max(np.abs(response))), abs(x0)) or 1.0
    response /= response_scale
    initial = x0 / response_scale

    observed_design = design[observed_rows]
    if ridge == 0:
        weights, _, rank, singular_values = np.linalg.lstsq(
            observed_design, response, rcond=RANK_RTOL
        )
    else:
        drift, body = observed_design[:, 0], observed_design[:, 1:]
        drift_norm2 = drift @ drift
        projected = (
            body - np.outer(drift, (drift @ body) / drift_norm2) if drift_norm2 else body
        )
        u, s, vt = np.linalg.svd(projected, full_matrices=False)
        augmented = np.hypot(s, np.sqrt(ridge))
        resolved = augmented > RANK_RTOL * max(1.0, augmented.max(initial=0.0))
        factors = (s[resolved] / augmented[resolved]) / augmented[resolved]
        residual = (
            response - drift * ((drift @ response) / drift_norm2)
            if drift_norm2
            else response
        )
        body_weights = vt[resolved].T @ (factors * (u[:, resolved].T @ residual))
        drift_weight = (
            drift @ (response - body @ body_weights) / drift_norm2 if drift_norm2 else 0.0
        )
        weights = np.r_[drift_weight, body_weights]
        singular_values = np.linalg.svd(observed_design, compute_uv=False)
        rank = np.count_nonzero(singular_values > RANK_RTOL * singular_values[0])
    condition = (
        singular_values[0] / singular_values[-1] if rank == design.shape[1] else np.inf
    )

    if shape_rates is not None:
        weights = _monotone_weights(
            observed_design,
            response,
            ridge,
            initial,
            design[-1],
            shape_rates,
            self_direction,
            peak,
            norms,
        )
    elif nonneg_self:
        own = np.zeros_like(design)
        own[:, : 1 + self_basis.shape[1]] = design[:, : 1 + self_basis.shape[1]]
        if np.min(initial + own @ weights) < -1e-10:
            factor = np.hypot(1.0, np.sqrt(ridge))
            fit_design = observed_design.copy()
            fit_design[:, 1:] /= factor
            own[:, 1:] /= factor
            penalty = (np.sqrt(ridge) / factor) ** 2

            def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
                residual = fit_design @ w - response
                gradient = fit_design.T @ residual
                gradient[1:] += penalty * w[1:]
                loss = (residual @ residual) + penalty * (w[1:] @ w[1:])
                return 0.5 * loss, gradient

            fit = minimize(
                objective,
                np.zeros_like(weights),
                jac=True,
                method="SLSQP",
                constraints=[LinearConstraint(own[1:], -initial, np.inf)],
                options={"ftol": 1e-12, "maxiter": 1000},
            )
            if not fit.success or np.min(initial + own @ fit.x) < -1e-8:
                raise RuntimeError(
                    f"nonnegative self trajectory fit failed: {fit.message}"
                )
            weights = fit.x
            weights[1:] /= factor

    wf, we = np.frexp(weights / norms)
    yf, ye = np.frexp(response_scale)
    pf, pe = np.frexp(peak)
    coefficients = np.ldexp(wf * yf / pf, we + ye - pe)
    if not np.isfinite(coefficients).all():
        raise ValueError("fitted rate coefficients exceeded the finite numerical range")
    return coefficients, int(rank), float(condition)


def _monotone_weights(
    observed: np.ndarray,
    response: np.ndarray,
    ridge: float,
    initial: float,
    final: np.ndarray,
    rates: np.ndarray,
    direction: int | None,
    peak: np.ndarray,
    norms: np.ndarray,
) -> np.ndarray:
    """Optimize both convex aggregate-rate branches; zero contributions are feasible."""
    rates = np.asarray(rates, dtype=float)
    if direction not in (-1, 0, 1) or rates.ndim != 2 or rates.shape[1] != observed.shape[1] - 1:
        raise ValueError("invalid monotone rate constraints")
    if not np.isfinite(rates).all() or rates.min() < -1e-12:
        raise ValueError("nonnegative rate bases required on the training trajectory")
    width = observed.shape[1]
    rate_design = np.column_stack((np.ones(len(rates)), rates)) / peak / norms
    own = np.zeros((3, width))
    own[0, :2] = direction * rate_design[np.argmin(rates[:, 0]), :2]
    own[1, :2] = direction * rate_design[np.argmax(rates[:, 0]), :2]
    own[2, :2] = final[:2]
    cross = rate_design.copy()
    cross[:, :2] = 0.0
    zero = np.zeros(width)
    lower, upper = np.full(width, -np.inf), np.full(width, np.inf)
    if direction == 0:
        lower[:2] = upper[:2] = 0.0
    cap = 2 * float(np.ptp(response))
    if cap == 0 or np.all(lower == upper):
        return zero
    for idx in range(2, width):
        if final[idx] > 0:
            upper[idx] = cap / final[idx]
            lower[idx] = -upper[idx]

    def score(candidate: np.ndarray) -> tuple[float, np.ndarray]:
        residual = observed @ candidate - response
        gradient = observed.T @ residual
        gradient[1:] += ridge * candidate[1:]
        return (
            float(residual @ residual + ridge * (candidate[1:] @ candidate[1:])) / 2,
            gradient,
        )

    best_score = np.inf
    best = None
    for sign in (1, -1) if np.any(cross) else (1,):
        constraints = np.vstack((own, -own[2], sign * cross))
        lb = np.r_[0.0, 0.0, -min(initial, cap), -cap, np.zeros(len(cross))]
        scale = np.max(np.abs(constraints), axis=1)
        active = scale > 0
        normalized = constraints[active] / scale[active, None]
        lb = lb[active] / scale[active]
        constraint = [LinearConstraint(normalized, lb, np.inf)] if len(lb) else []
        fit = minimize(
            score,
            zero,
            jac=True,
            method="SLSQP",
            bounds=Bounds(lower, upper),
            constraints=constraint,
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        feasible = lambda x: (not len(lb)) or (np.min(normalized @ x - lb) >= -1e-7)
        x_sol = fit.x
        fun_sol = float(fit.fun)
        if not fit.success or not feasible(x_sol):
            # Fallback 1: relaxed SLSQP tolerance (avoids linesearch stalls at machine eps).
            fit_rel = minimize(
                score,
                zero,
                jac=True,
                method="SLSQP",
                bounds=Bounds(lower, upper),
                constraints=constraint,
                options={"ftol": 1e-9, "maxiter": 2000},
            )
            if fit_rel.success and feasible(fit_rel.x):
                x_sol, fun_sol = fit_rel.x, float(fit_rel.fun)
            else:
                # Fallback 2: exact convex QP via cvxpy.
                import cvxpy as cp

                var = cp.Variable(width)
                obj = 0.5 * cp.sum_squares(observed @ var - response) + 0.5 * ridge * cp.sum_squares(var[1:])
                qp_cons = []
                if len(lb):
                    qp_cons.append(normalized @ var >= lb)
                finite_lo = np.isfinite(lower)
                if np.any(finite_lo):
                    qp_cons.append(var[finite_lo] >= lower[finite_lo])
                finite_hi = np.isfinite(upper)
                if np.any(finite_hi):
                    qp_cons.append(var[finite_hi] <= upper[finite_hi])
                prob = cp.Problem(cp.Minimize(obj), qp_cons)
                solved = False
                for solver in (cp.CLARABEL, cp.OSQP, cp.SCS):
                    try:
                        prob.solve(solver=solver)
                        if var.value is not None and np.all(np.isfinite(var.value)) and feasible(var.value):
                            x_sol = np.asarray(var.value, dtype=float)
                            fun_sol = float(score(x_sol)[0])
                            solved = True
                            break
                    except Exception:
                        continue
                if not solved:
                    raise RuntimeError(
                        f"monotone effect optimization failed for cross branch {sign}: {fit.message}"
                    )
        if fun_sol < best_score:
            best_score, best = fun_sol, x_sol
    return best


def _matrix(value: pd.DataFrame | str, label: str) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        data = value.copy()
    else:
        with open(value, encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream))
        if len(set(header[1:])) != len(header) - 1:
            raise ValueError(f"{label}: duplicate node names")
        data = pd.read_csv(value, index_col=0, float_precision="round_trip")
    data.columns = data.columns.map(str)
    if data.empty or not data.columns.is_unique or any(not name for name in data.columns):
        raise ValueError(f"{label}: expected unique, nonempty node columns")
    data = data.astype(float)
    data.index = pd.Index(np.asarray(data.index, dtype=float), name="quasi_time")
    if not np.isfinite(data.index).all() or not np.isfinite(data.to_numpy()).all():
        raise ValueError(f"{label}: missing or nonfinite value")
    return data


def _supports(value: dict | pd.DataFrame | str, names: pd.Index) -> dict[str, list[str]]:
    if isinstance(value, dict):
        pairs = [(str(src), str(target)) for target, sources in value.items() for src in sources]
        if set(map(str, value)) - set(names):
            raise ValueError("Unknown target in support")
    else:
        table = (
            value
            if isinstance(value, pd.DataFrame)
            else pd.read_csv(value, dtype=str, keep_default_na=False)
        )
        if not {"source", "target"} <= set(table.columns):
            raise ValueError("Support needs columns source,target")
        pairs = []
        for first, last in table[["source", "target"]].itertuples(index=False, name=None):
            text = str(first).strip()
            target = str(last)
            if target not in names:
                raise ValueError(f"Unknown support target: {target}")
            if text.startswith("{") and text.endswith("}"):
                sources = next(csv.reader([text[1:-1]], skipinitialspace=True))
            else:
                sources = [text]
            pairs.extend((source, target) for source in sources)
    support = {name: set() for name in names}
    for source, target in pairs:
        if source not in support or target not in support or source == target:
            raise ValueError(f"Invalid cross edge: {source} -> {target}")
        support[target].add(source)
    return {
        target: [source for source in names if source in sources]
        for target, sources in support.items()
    }


def fit_higher_order(
    time: np.ndarray,
    states: np.ndarray,
    minima: np.ndarray,
    maxima: np.ndarray,
    observed_rows: np.ndarray,
    response: np.ndarray,
    initial: float,
    direction: int,
    ridge: float,
    degrees: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit self/cross SS monomial rate bases on the given knots, conditional on fixed support."""
    time = np.asarray(time, dtype=float)
    states = np.asarray(states, dtype=float)
    minima, maxima = np.asarray(minima, dtype=float), np.asarray(maxima, dtype=float)
    response, observed_rows = np.asarray(response, dtype=float), np.asarray(observed_rows)
    if len(degrees) != 2 or any(
        isinstance(order, bool) or not isinstance(order, (int, np.integer)) or not 1 <= order <= 20
        for order in degrees
    ):
        raise ValueError("degrees must specify two integer basis orders from 1 to 20")
    if (
        time.ndim != 1
        or len(time) < 2
        or np.any(np.diff(time) <= 0)
        or states.ndim != 2
        or states.shape[0] != len(time)
        or states.shape[1] == 0
        or minima.shape != states.shape[1:]
        or maxima.shape != minima.shape
        or np.any(maxima < minima)
        or not np.isfinite(ridge)
        or ridge < 0
        or direction not in (-1, 0, 1)
        or not np.isfinite(initial)
        or initial < 0
        or not all(np.isfinite(array).all() for array in (time, states, minima, maxima, response))
    ):
        raise ValueError(
            "invalid grid, scaling bounds, initial value, or ridge for monotone fitting"
        )
    if (
        observed_rows.ndim != 1
        or not np.issubdtype(observed_rows.dtype, np.integer)
        or response.shape != observed_rows.shape
        or len(response) < 2
        or np.unique(observed_rows).size < 2
        or np.any(observed_rows < 0)
        or np.any(observed_rows >= len(time))
    ):
        raise ValueError("invalid observation rows")
    width = maxima - minima
    unit = (states - minima) / np.where(width > 0, width, 1.0)
    if np.any((unit < -1e-10) | (unit > 1 + 1e-10)):
        raise ValueError("curve lies outside its training bounds")
    unit[:, width == 0] = 0.0
    unit = unit.clip(0.0, 1.0)
    blocks, groups = [np.ones((len(time), 1))], []
    cursor = 1
    for node in range(states.shape[1]):
        order = degrees[0] if node == 0 else degrees[1]
        blocks.append(unit[:, node, None] ** np.arange(1, order + 1))
        groups.append(slice(0 if node == 0 else cursor, cursor + order))
        cursor += order
    raw_rates = np.column_stack(blocks)
    primitives = cumulative_trapezoid(raw_rates, time, axis=0, initial=0.0)
    scale = np.max(np.abs(primitives), axis=0)
    scale[scale == 0] = 1.0
    design = primitives / scale
    norms = np.linalg.norm(design[observed_rows], axis=0)
    norms[norms == 0] = 1.0
    design /= norms
    rates = raw_rates / scale / norms
    obs = design[observed_rows]
    norm_y = max(np.max(np.abs(response - initial)), abs(initial)) or 1.0
    target = (response - initial) / norm_y
    cap = 2 * np.ptp(response) / norm_y
    if cap == 0:
        return np.zeros(len(time)), np.zeros((len(time), states.shape[1] - 1))
    penalties = np.ones(cursor)
    penalties[0] = 0.0
    pilot = np.linalg.lstsq(
        np.vstack((obs, np.diag(np.sqrt(ridge * penalties)))),
        np.r_[target, np.zeros(cursor)],
        rcond=1e-10,
    )[0]

    def score(weights: np.ndarray) -> tuple[float, np.ndarray]:
        residual = obs @ weights - target
        return (
            0.5 * (residual @ residual + ridge * np.dot(penalties * weights, weights)),
            obs.T @ residual + ridge * penalties * weights,
        )

    positive_rows, lower_bounds = [], []

    def add_rows(block: slice, values: np.ndarray, lower: float) -> None:
        values = np.atleast_2d(values)
        expanded = np.zeros((len(values), cursor))
        expanded[:, block] = values
        positive_rows.append(expanded)
        lower_bounds.append(np.broadcast_to(lower, (len(values),)))

    for node, block in enumerate(groups):
        sign = direction if node == 0 else (1 if design[-1, block] @ pilot[block] >= 0 else -1)
        if sign != 0:
            add_rows(block, sign * rates[:, block], 0.0)
        add_rows(
            block,
            design[-1, block],
            -min(initial / norm_y, cap) if node == 0 else -cap,
        )
        add_rows(block, -design[-1, block], -cap)
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * cursor
    if direction == 0:
        bounds[groups[0]] = [(0.0, 0.0)] * (groups[0].stop - groups[0].start)
    for index in np.where(~np.any(design, axis=0))[0]:
        bounds[index] = (0.0, 0.0)
    if all(item == (0.0, 0.0) for item in bounds):
        return np.zeros(len(time)), np.zeros((len(time), states.shape[1] - 1))
    base_rules = np.vstack(positive_rows)
    base_lows = np.concatenate(lower_bounds)
    aggregate = rates.copy()
    aggregate[:, groups[0]] = 0.0
    best = None
    for branch in (1, -1) if np.any(aggregate) else (1,):
        rules = np.vstack((base_rules, branch * aggregate))
        lower = np.r_[base_lows, np.zeros(len(time))]
        size = np.max(np.abs(rules), axis=1)
        use = size > 0
        rules = rules[use] / size[use, None]
        lower = lower[use] / size[use]
        weights = np.zeros(cursor)
        active = np.flatnonzero(lower < 0).tolist()
        for _ in range(len(lower) + 1):
            constraints = (
                [LinearConstraint(rules[active], lower[active], np.inf)] if active else []
            )
            for tolerance in (1e-13, 1e-11):
                fit = minimize(
                    score,
                    weights,
                    method="SLSQP",
                    jac=True,
                    bounds=bounds,
                    constraints=constraints,
                    options={"ftol": tolerance, "maxiter": 1000},
                )
                if fit.success:
                    break
                weights = np.zeros(cursor)
            if not fit.success:
                raise RuntimeError(
                    f"higher-order monotone fit failed for branch {branch}: {fit.message}"
                )
            weights = fit.x
            violation = lower - rules @ weights
            if not len(violation) or np.max(violation) <= 1e-10:
                break
            missing = np.array(
                [idx for idx in np.flatnonzero(violation > 1e-10) if idx not in active],
                dtype=int,
            )
            if not len(missing):
                raise RuntimeError("solver returned an infeasible monotone fit")
            active.extend(missing[np.argsort(violation[missing])[-8:]].tolist())
        else:
            raise RuntimeError("unable to satisfy nodal monotonicity constraints")
        candidate = float(score(weights)[0])
        if best is None or candidate < best[0]:
            best = (candidate, weights.copy())
    traces = np.column_stack([design[:, block] @ best[1][block] for block in groups]) * norm_y
    return traces[:, 0], traces[:, 1:]


def solve_effects(
    observations: pd.DataFrame | str,
    power_samples: pd.DataFrame | str,
    support: dict | pd.DataFrame | str,
    target: str,
    *,
    order: int = 1,
    self_order: int | None = None,
    cross_order: int | None = None,
    ridge: float = 1e-6,
    abs_floor: float = 0.0,
    span_fraction: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit one target; return plotted curves, audit of pruning and fit diagnostics."""
    obs = _matrix(observations, "observations")
    curves = _matrix(power_samples, "power_samples")
    if set(obs.columns) != set(curves.columns):
        raise ValueError("Matrix node names differ")
    if target not in curves:
        raise ValueError(f"Unknown target: {target}")
    for degree in (order, self_order, cross_order):
        if degree is not None and (
            isinstance(degree, bool)
            or not isinstance(degree, (int, np.integer))
            or not 1 <= degree <= 20
        ):
            raise ValueError("Basis orders must be integers from 1 to 20")
    degrees = (int(self_order or order), int(cross_order or order))
    if not all(np.isfinite(value) and value >= 0 for value in (ridge, abs_floor, span_fraction)):
        raise ValueError("ridge and pruning thresholds must be finite and nonnegative")
    sources = _supports(support, curves.columns)[target]
    knots = curves.index.to_numpy()
    if len(knots) < 2 or np.any(np.diff(knots) <= 0):
        raise ValueError("Power sample times must be strictly increasing")
    measured = obs.index.to_numpy()
    if measured.min() < knots[0] - 4 * abs(np.spacing(knots[0])) or measured.max() > knots[
        -1
    ] + 4 * abs(np.spacing(knots[-1])):
        raise ValueError("Observation times outside the sampled power curve")
    measured = np.clip(measured, knots[0], knots[-1])
    if len(np.unique(measured)) < 2:
        raise ValueError("Need at least two distinct observation times")
    time = np.union1d(knots, measured)
    rows = np.searchsorted(time, measured)
    plot_rows = np.searchsorted(time, knots)
    response = obs[target].to_numpy()
    initial = float(curves[target].iloc[0])
    if initial < 0:
        raise ValueError("Negative initial value incompatible with nonnegative self level")
    direction = int(np.sign(curves[target].iloc[-1] - initial))
    cutoff = max(abs_floor, span_fraction * np.ptp(response))
    pruned: list[tuple[str, float]] = []
    while True:
        local = curves[[target, *sources]]
        states = np.column_stack(
            [np.interp(time, knots, series) for series in local.to_numpy().T]
        )
        minima = local.min().to_numpy()
        maxima = local.max().to_numpy()
        if degrees == (1, 1):
            width = maxima - minima
            basis = integrated_basis(
                time,
                states,
                1,
                "S",
                state_min=minima,
                state_max=maxima,
                time_min=float(time[0]),
                time_max=float(time[-1]),
                monotone_effects=True,
            )
            weights, _, _ = solve_target(
                time,
                response,
                initial,
                basis[:, 0, :],
                basis[:, 1:, :],
                ridge=ridge,
                observed_rows=rows,
                shape_rates=(states - minima) / np.where(width > 0, width, 1),
                self_direction=direction,
            )
            own = (time - time[0]) * weights[0] + basis[:, 0, 0] * weights[1]
            cross = basis[:, 1:, 0] * weights[2:]
        else:
            own, cross = fit_higher_order(
                time, states, minima, maxima, rows, response, initial, direction, ridge, degrees
            )
        mean = cross[plot_rows].mean(axis=0)
        remove = (
            (np.abs(mean) <= cutoff)
            if abs_floor or span_fraction
            else np.zeros(len(sources), dtype=bool)
        )
        if not remove.any():
            break
        pruned.extend(
            (src, float(weight)) for src, weight, drop in zip(sources, mean, remove) if drop
        )
        sources = [src for src, drop in zip(sources, remove) if not drop]
    prediction = initial + own + cross.sum(axis=1)
    tolerance = 1e-7 * max(1.0, np.ptp(response))
    for trace in [own, *cross.T, cross.sum(axis=1)]:
        delta = np.diff(trace)
        if (
            not np.isfinite(trace).all()
            or min(max(0.0, -delta.min()), max(0.0, delta.max())) > tolerance
        ):
            raise ArithmeticError("Decomposition failed monotonicity check")
    if (
        np.min(initial + own) < -tolerance
        or np.abs(np.column_stack((own, cross))).max() > 2 * np.ptp(response) + tolerance
    ):
        raise ArithmeticError("Decomposition violated level or amplitude bounds")
    table = pd.DataFrame(
        {"Predicted": prediction[plot_rows], "Self + intercept": initial + own[plot_rows]},
        index=curves.index,
    )
    for idx, src in enumerate(sources):
        table["from:" + src] = cross[plot_rows, idx]
    return table, dict(
        target=target,
        self_order=int(degrees[0]),
        cross_order=int(degrees[1]),
        ridge=ridge,
        initial=initial,
        cutoff=cutoff,
        retained=sources,
        pruned=pruned,
        n_observations=len(obs),
        rmse=float(np.sqrt(np.mean((prediction[rows] - response) ** 2))),
    )
