"""Time-dependent survival evaluation metrics and patient-level bootstrap CIs (Section 2.5)."""

import numpy as np
import pandas as pd


def kaplan_meier_censoring_survival(durations: np.ndarray, events: np.ndarray):
    """Estimate censoring survival probability G(t) = P(C > t) via Kaplan-Meier.

    In survival analysis, censoring indicator is I(event == 0).
    Returns a callable G(t, left_limit=False) returning P(C > t) or P(C >= t).
    """
    durations = np.asarray(durations, dtype=np.float64)
    cens_ind = (np.asarray(events) == 0).astype(np.int64)

    order = np.argsort(durations)
    t_sorted = durations[order]
    c_sorted = cens_ind[order]

    uniq_t = np.unique(t_sorted)
    n = len(t_sorted)
    surv_vals = []
    s_cur = 1.0
    idx = 0
    for ut in uniq_t:
        while idx < n and t_sorted[idx] < ut:
            idx += 1
        at_risk = n - idx
        c_at_t = 0
        while idx < n and t_sorted[idx] == ut:
            c_at_t += int(c_sorted[idx])
            idx += 1
        if at_risk > 0 and c_at_t > 0:
            s_cur *= max(0.0, 1.0 - c_at_t / float(at_risk))
        surv_vals.append(s_cur)
    surv_vals = np.asarray(surv_vals, dtype=np.float64)

    def eval_g(t_query: float, left_limit: bool = False) -> float:
        if len(uniq_t) == 0:
            return 1.0
        if left_limit:
            pos = np.searchsorted(uniq_t, t_query, side='left') - 1
        else:
            pos = np.searchsorted(uniq_t, t_query, side='right') - 1
        if pos < 0:
            return 1.0
        return float(max(surv_vals[pos], 1e-6))

    return eval_g


def hazards_to_cif_numpy(hazards: np.ndarray) -> np.ndarray:
    """Convert cause-specific hazards (N, pred_time, n_events) to CIF F_e(t+s)."""
    hazards = np.clip(hazards, 0.0, 1.0)
    h_sum = np.clip(hazards.sum(axis=-1), 0.0, 1.0 - 1e-12)
    no_ev = 1.0 - h_sum
    surv = np.cumprod(no_ev, axis=-1)
    prev_surv = np.concatenate([np.ones((surv.shape[0], 1)), surv[:, :-1]], axis=1)
    return np.cumsum(hazards * prev_surv[..., None], axis=1)


def time_dependent_cindex(
    durations: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
    eval_horizon: float,
    event_of_interest: int = 1,
) -> float:
    """Antolini cause-specific time-dependent C-index at prediction horizon eval_horizon.

    Args:
        durations: Observed time from prediction landmark until event or censoring (N,).
        events: Observed event indicator (0=censored, 1..E=event type) (N,).
        risk_scores: Predicted cumulative incidence F_e(eval_horizon | X) (N,).
        eval_horizon: Forward horizon Delta t.
        event_of_interest: Target event code (1-based).

    Returns:
        Concordance index in [0, 1], or np.nan if undefined (no comparable pairs or
        no subjects remaining at risk at eval_horizon).
    """
    durations = np.asarray(durations, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    risk_scores = np.asarray(risk_scores, dtype=np.float64)

    # Check if any subjects remain at risk beyond eval_horizon
    if not np.any(durations > eval_horizon):
        return np.nan

    cases = np.where((events == event_of_interest) & (durations <= eval_horizon))[0]
    if len(cases) == 0:
        return np.nan

    concordant = 0.0
    comparable = 0.0
    for i in cases:
        t_i = durations[i]
        # Controls: subjects still event-free at t_i (durations > t_i) or competing event after t_i
        # Also under competing risks (Fine-Gray / Antolini extension), subjects experiencing
        # competing event before t_i are not event-free at t_i; controls have durations > t_i.
        ctrl_mask = durations > t_i
        if not np.any(ctrl_mask):
            continue
        r_i = risk_scores[i]
        r_j = risk_scores[ctrl_mask]
        concordant += np.sum(r_i > r_j) + 0.5 * np.sum(r_i == r_j)
        comparable += len(r_j)

    if comparable == 0:
        return np.nan
    return float(concordant / comparable)


def time_dependent_brier_score(
    durations: np.ndarray,
    events: np.ndarray,
    pred_cif: np.ndarray,
    eval_horizon: float,
    event_of_interest: int = 1,
    g_func=None,
) -> float:
    """IPCW time-dependent Brier score (Graf estimator) for competing risks.

    Remains estimable even when no subjects survive past eval_horizon, provided
    uncensored subjects exist and censoring weights G(t) are non-zero.
    """
    durations = np.asarray(durations, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    pred_cif = np.asarray(pred_cif, dtype=np.float64)

    if len(durations) == 0:
        return np.nan
    if g_func is None:
        g_func = kaplan_meier_censoring_survival(durations, events)

    g_horizon = g_func(eval_horizon, left_limit=False)
    losses = np.zeros(len(durations), dtype=np.float64)

    for i in range(len(durations)):
        t_i = durations[i]
        e_i = events[i]
        p_i = pred_cif[i]
        if t_i <= eval_horizon and e_i == event_of_interest:
            w = 1.0 / g_func(t_i, left_limit=True)
            losses[i] = w * ((1.0 - p_i) ** 2)
        elif t_i <= eval_horizon and e_i > 0 and e_i != event_of_interest:
            # Competing event occurred before horizon => target event cannot occur by horizon
            w = 1.0 / g_func(t_i, left_limit=True)
            losses[i] = w * ((0.0 - p_i) ** 2)
        elif t_i > eval_horizon:
            w = 1.0 / g_horizon
            losses[i] = w * ((0.0 - p_i) ** 2)
        else:
            # Censored at or before eval_horizon: weight 0
            losses[i] = 0.0

    return float(np.mean(losses))


def time_dependent_auc(
    durations: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
    eval_horizon: float,
    event_of_interest: int = 1,
    g_func=None,
) -> float:
    """Cumulative/dynamic IPCW time-dependent AUC at eval_horizon for competing risks."""
    durations = np.asarray(durations, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    risk_scores = np.asarray(risk_scores, dtype=np.float64)

    if not np.any(durations > eval_horizon):
        return np.nan

    if g_func is None:
        g_func = kaplan_meier_censoring_survival(durations, events)

    cases = np.where((events == event_of_interest) & (durations <= eval_horizon))[0]
    controls = np.where(durations > eval_horizon)[0]
    if len(cases) == 0 or len(controls) == 0:
        return np.nan

    case_weights = np.array([1.0 / g_func(durations[i], left_limit=True) for i in cases], dtype=np.float64)
    r_cases = risk_scores[cases][:, None]
    r_ctrls = risk_scores[controls][None, :]

    comp = (r_cases > r_ctrls).astype(np.float64) + 0.5 * (r_cases == r_ctrls).astype(np.float64)
    num = np.sum(case_weights[:, None] * comp)
    den = np.sum(case_weights) * len(controls)
    if den <= 0:
        return np.nan
    return float(num / den)


def evaluate_predictions_with_bootstrap(
    records_df: pd.DataFrame,
    eval_horizons,
    event_codes,
    n_bootstrap: int = 1000,
    seed: int = 1234,
):
    """Evaluate C-index, Brier score, and dynamic AUC with patient-level bootstrap 95% CIs.

    Args:
        records_df: DataFrame with columns ['patient_id', 'duration', 'event'] and
            predicted CIF columns 'cif_e{e}_dt{dt}' for each event code e and horizon dt.
        eval_horizons: List of integer prediction horizons (e.g., [1, 3, 5]).
        event_codes: List of event codes (e.g., [1, 2]).
        n_bootstrap: Number of patient-level bootstrap replicates (default 1000).
        seed: Random seed for reproducible bootstrap sampling.

    Returns:
        dict keyed by (metric_name, event_code, horizon) -> {'point': float, 'ci_low': float, 'ci_high': float}
    """
    patient_ids = records_df['patient_id'].unique()
    grouped = {pid: records_df[records_df['patient_id'] == pid] for pid in patient_ids}
    n_patients = len(patient_ids)

    def _compute_all(df_sub: pd.DataFrame):
        dur = df_sub['duration'].to_numpy(dtype=np.float64)
        ev = df_sub['event'].to_numpy(dtype=np.int64)
        g_func = kaplan_meier_censoring_survival(dur, ev)
        res = {}
        for e in event_codes:
            for dt in eval_horizons:
                col = f'cif_e{e}_dt{dt}'
                pred = df_sub[col].to_numpy(dtype=np.float64)
                res[('cindex', e, dt)] = time_dependent_cindex(dur, ev, pred, dt, e)
                res[('brier', e, dt)] = time_dependent_brier_score(dur, ev, pred, dt, e, g_func=g_func)
                res[('auc', e, dt)] = time_dependent_auc(dur, ev, pred, dt, e, g_func=g_func)
        return res

    point_res = _compute_all(records_df)
    boot_vals = {k: [] for k in point_res}

    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        sampled_pids = rng.choice(patient_ids, size=n_patients, replace=True)
        boot_df = pd.concat([grouped[pid] for pid in sampled_pids], ignore_index=True)
        b_res = _compute_all(boot_df)
        for k, v in b_res.items():
            if not np.isnan(v):
                boot_vals[k].append(v)

    summary = {}
    for k, pt in point_res.items():
        vals = boot_vals[k]
        if np.isnan(pt) or len(vals) == 0:
            summary[k] = {'point': np.nan, 'ci_low': np.nan, 'ci_high': np.nan}
        else:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            summary[k] = {'point': float(pt), 'ci_low': float(lo), 'ci_high': float(hi)}
    return summary


def format_ci(entry: dict, decimals: int = 3) -> str:
    """Format {'point', 'ci_low', 'ci_high'} as '0.901 (0.885, 0.919)' or 'NA'."""
    if np.isnan(entry['point']):
        return 'NA'
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(entry['point'])} ({fmt.format(entry['ci_low'])}, {fmt.format(entry['ci_high'])})"
