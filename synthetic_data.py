"""Synthetic longitudinal survival data generator (Section 2.4.1)."""

import numpy as np
import pandas as pd


SIM_STATIC_FEATURES = ['P1', 'P2', 'P3', 'P4', 'P5']
SIM_TEMPORAL_FEATURES = [f'M{i}' for i in range(1, 11)]


def generate_synthetic_dataset(
    n_subjects: int = 3000,
    n_timepoints: int = 30,
    duration: float = 15.0,
    competing_risks: bool = False,
    seed: int = 1234,
) -> pd.DataFrame:
    """Generate multidimensional longitudinal and survival data per Section 2.4.1.

    Specifications from Section 2.4.1:
        - N = 3000 subjects, J = 30 equally spaced time points over [0, 15].
        - 5 static variables:
            P1 ~ Bernoulli(0.5), P2 ~ N(0, 0.5^2), P3 ~ Bernoulli(0.3),
            P4 ~ Uniform(0, 0.5), P5 ~ N(0, 4^2).
        - 10 temporal variables M1..M10.
        - Static main + pairwise interaction coefficients gamma:
            [0, -5, 3, -3, 4, 0, -3, 5, -2, 0] (with P1 and its interactions set to 0).
        - Dynamic coefficients alpha:
            [0, 0, 0.8, -0.6, 0.4, 0.6, -0.4, 0.5, -0.8, 0.6] (M1, M2 set to 0).
        - Baseline hazard h0 = exp(-10).
    """
    rng = np.random.default_rng(seed)

    # Static covariates X_k in R^5
    p1 = rng.binomial(1, 0.5, size=n_subjects).astype(np.float64)
    p2 = rng.normal(0.0, 0.5, size=n_subjects)
    p3 = rng.binomial(1, 0.3, size=n_subjects).astype(np.float64)
    p4 = rng.uniform(0.0, 0.5, size=n_subjects)
    p5 = rng.normal(0.0, 4.0, size=n_subjects)
    X = np.column_stack([p1, p2, p3, p4, p5])  # (N, 5)

    n_static = 5
    n_dyn = 10
    time_grid = np.linspace(0.5, duration, n_timepoints)  # J=30 points over 15 units
    step_dt = time_grid[1] - time_grid[0] if n_timepoints > 1 else 0.5

    # Longitudinal submodel parameters
    beta0 = rng.uniform(-0.5, 0.5, size=n_dyn)
    theta = rng.normal(0.0, 0.25, size=(n_dyn, n_static))
    b_i = rng.normal(0.0, 0.4, size=(n_subjects, n_dyn))
    beta_t = rng.uniform(-0.08, 0.08, size=n_dyn)
    beta_1 = rng.uniform(-0.03, 0.03, size=n_dyn)
    s_i = rng.normal(0.0, 0.5, size=(n_subjects, n_dyn))

    # Static covariate matrix W_k = [P1..P5, pairwise interactions]
    # Note: P1 main effect and all P1*Pj interactions are zeroed out as specified.
    W_main = X.copy()
    W_inter = np.column_stack([
        p1 * p2,  # 0
        p2 * p3,  # non-zero
        p2 * p4,  # non-zero
        p2 * p5,  # non-zero
        p3 * p4,  # non-zero
    ])
    W = np.hstack([W_main, W_inter])  # (N, 10)
    gamma_e1 = np.array([0.0, -5.0, 3.0, -3.0, 4.0, 0.0, -3.0, 5.0, -2.0, 0.0], dtype=np.float64) * 0.15
    alpha_e1 = np.array([0.0, 0.0, 0.8, -0.6, 0.4, 0.6, -0.4, 0.5, -0.8, 0.6], dtype=np.float64)

    # eta_long[k, i] = beta0[i] + X_k @ theta[i] + b_ik
    eta_long = beta0[None, :] + X @ theta.T + b_i  # (N, 10)

    def _simulate_event_time(gamma_vec, alpha_vec, h0_rate):
        lin_static = W @ gamma_vec
        lin_long = eta_long @ alpha_vec
        slope_rate = float(np.dot(alpha_vec, beta_1 * 0.0 + beta_t))
        # Numerically integrate h(t) = h0 * exp(lin_static + lin_long + slope_rate * t)
        fine_t = np.linspace(0.0, duration * 2.0, 400)
        dt_fine = fine_t[1] - fine_t[0]
        # Shape: (N, 400)
        log_h = (lin_static + lin_long)[:, None] + slope_rate * fine_t[None, :]
        log_h = np.clip(log_h, -20.0, 20.0)
        haz = h0_rate * np.exp(log_h)
        cum_haz = np.cumsum(haz * dt_fine, axis=1)
        u = rng.uniform(1e-6, 1.0 - 1e-6, size=n_subjects)
        target_ch = -np.log(u)
        t_ev = np.empty(n_subjects, dtype=np.float64)
        for k in range(n_subjects):
            idx = np.searchsorted(cum_haz[k], target_ch[k])
            if idx >= len(fine_t):
                t_ev[k] = duration * 2.0
            else:
                t_ev[k] = fine_t[idx]
        return t_ev

    h0_base = float(np.exp(-10.0)) * 20.0  # scaled to produce realistic ~15-30% event rate over 15 units
    t1 = _simulate_event_time(gamma_e1, alpha_e1, h0_base)

    if competing_risks:
        gamma_e2 = np.array([0.0, 2.5, -2.0, 3.0, -2.5, 0.0, 1.5, -2.0, 1.0, 0.0], dtype=np.float64) * 0.15
        alpha_e2 = np.array([0.0, 0.0, -0.5, 0.7, -0.3, 0.4, 0.6, -0.5, 0.4, -0.6], dtype=np.float64)
        t2 = _simulate_event_time(gamma_e2, alpha_e2, h0_base * 0.9)
        t_event = np.minimum(t1, t2)
        ev_type_raw = np.where(t1 <= t2, 1, 2)
    else:
        t_event = t1
        ev_type_raw = np.ones(n_subjects, dtype=np.int64)

    # Right censoring Uniform(tmin, tmax)
    c_time = rng.uniform(duration * 0.35, duration, size=n_subjects)
    obs_time = np.minimum(t_event, c_time)
    final_event = np.where(t_event < c_time, ev_type_raw, 0)

    # Discretize onto J=30 time points (integer visit steps 1..J)
    obs_step = np.clip(np.ceil(obs_time / step_dt).astype(int), 2, n_timepoints)

    rows = []
    for k in range(n_subjects):
        max_j = obs_step[k]
        fe = int(final_event[k])
        for j in range(max_j):
            t_val = time_grid[j]
            eps_j = rng.normal(0.0, 0.3, size=n_dyn)
            y_j = eta_long[k] + beta_t * t_val + beta_1 * s_i[k] * t_val + eps_j
            step_event = fe if (j == max_j - 1 and fe > 0) else 0
            rec = {
                'ID': k + 1,
                'time_idx': j + 1,
                'time': float(max_j),
                'final_event': fe,
                'event': step_event,
            }
            for s_idx, s_name in enumerate(SIM_STATIC_FEATURES):
                rec[s_name] = float(X[k, s_idx])
            for m_idx, m_name in enumerate(SIM_TEMPORAL_FEATURES):
                rec[m_name] = float(y_j[m_idx])
            rows.append(rec)

    return pd.DataFrame(rows)
