"""End-to-end verification test suite for TransVSurv repository."""

import sys
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, '.')

from baselines import build_deep_model, run_classical_baseline
from Data_utils import TimeSeriesDataset
from engine import (
    CLASSICAL_MODEL_NAMES,
    DEEP_MODEL_NAMES,
    make_loader,
    predict_deep_model,
    train_deep_model,
)
from experiment_config import patient_stratified_kfold, patient_stratified_split, subset_by_ids
from losses import CompositeSurvivalLoss, compute_survival_and_cif
from metrics import (
    evaluate_predictions_with_bootstrap,
    format_ci,
    time_dependent_auc,
    time_dependent_brier_score,
    time_dependent_cindex,
)
from synthetic_data import SIM_STATIC_FEATURES, SIM_TEMPORAL_FEATURES, generate_synthetic_dataset


def test_composite_loss():
    torch.manual_seed(0)
    hazards = torch.softmax(torch.randn(16, 5, 3), dim=-1)[..., :2]
    hazards.requires_grad_(True)
    y_true = torch.tensor([
        [0, 0, 1, -1, -1],
        [0, 2, -1, -1, -1],
        [0, 0, 0, 0, 0],
        [0, 0, 0, -1, -1],
    ] * 4, dtype=torch.long)

    surv, cif = compute_survival_and_cif(hazards)
    assert surv.shape == (16, 5)
    assert cif.shape == (16, 5, 2)
    assert torch.all((cif >= 0) & (cif <= 1.0 + 1e-5))

    comp_loss = CompositeSurvivalLoss(alpha=0.5, l2_lambda=1e-4, use_composite=True)
    loss, d = comp_loss(hazards, y_true)
    assert torch.isfinite(loss) and loss.item() > 0
    assert d['nll'] > 0 and d['ranking'] >= 0
    loss.backward()
    assert hazards.grad is not None and torch.isfinite(hazards.grad).all()
    print("[PASS] test_composite_loss:", d)


def test_metrics_and_boundary_behavior():
    # Normal horizon
    dur = np.array([1.0, 2.0, 4.0, 6.0, 7.0, 3.0])
    ev = np.array([1, 2, 0, 1, 0, 1])
    pred = np.array([0.8, 0.3, 0.2, 0.4, 0.1, 0.7])
    c = time_dependent_cindex(dur, ev, pred, eval_horizon=5.0, event_of_interest=1)
    b = time_dependent_brier_score(dur, ev, pred, eval_horizon=5.0, event_of_interest=1)
    a = time_dependent_auc(dur, ev, pred, eval_horizon=5.0, event_of_interest=1)
    assert 0.0 <= c <= 1.0 and 0.0 <= b <= 1.0 and 0.0 <= a <= 1.0

    # 10-year boundary behavior: no subjects remain at risk beyond eval_horizon=5.0
    dur_bound = np.array([1.0, 2.0, 3.0, 5.0, 5.0, 5.0])
    ev_bound = np.array([1, 2, 0, 0, 1, 0])
    c_b = time_dependent_cindex(dur_bound, ev_bound, pred, eval_horizon=5.0, event_of_interest=1)
    a_b = time_dependent_auc(dur_bound, ev_bound, pred, eval_horizon=5.0, event_of_interest=1)
    b_b = time_dependent_brier_score(dur_bound, ev_bound, pred, eval_horizon=5.0, event_of_interest=1)
    assert np.isnan(c_b) and np.isnan(a_b) and np.isfinite(b_b)
    print(f"[PASS] test_metrics_and_boundary_behavior: c={c:.3f}, b={b:.3f}, a={a:.3f} | boundary brier={b_b:.3f}")


def test_end_to_end_models_and_bootstrap():
    # Generate small synthetic multi-event cohort
    df_single = generate_synthetic_dataset(n_subjects=120, n_timepoints=15, duration=15.0, competing_risks=False, seed=42)
    assert df_single['ID'].nunique() == 120

    df = generate_synthetic_dataset(n_subjects=160, n_timepoints=15, duration=15.0, competing_risks=True, seed=1234)
    rest_ids, test_ids = patient_stratified_split(df, test_size=0.25, seed=1234)
    folds = patient_stratified_kfold(df, rest_ids, n_splits=2, seed=1234)
    tr_df = subset_by_ids(df, folds[0][0])
    va_df = subset_by_ids(df, folds[0][1])
    te_df = subset_by_ids(df, test_ids)

    scaler = StandardScaler()
    scaler.fit(tr_df[SIM_TEMPORAL_FEATURES].to_numpy(dtype=np.float64))

    lookback, pred_time = 5, 5
    eval_horizons = [1, 3, 5]
    event_codes = [1, 2]

    _, tr_loader = make_loader(tr_df, SIM_TEMPORAL_FEATURES, SIM_STATIC_FEATURES, lookback, pred_time, 1, scaler, 64, True)
    _, va_loader = make_loader(va_df, SIM_TEMPORAL_FEATURES, SIM_STATIC_FEATURES, lookback, pred_time, 1, scaler, 64, False)
    te_ds, te_loader = make_loader(te_df, SIM_TEMPORAL_FEATURES, SIM_STATIC_FEATURES, lookback, pred_time, 1, scaler, 64, False)

    # Test all deep models and ablation variants
    for m_name in DEEP_MODEL_NAMES + ['wo_vsl', 'wo_grc']:
        model = build_deep_model(
            m_name, len(SIM_TEMPORAL_FEATURES), len(SIM_STATIC_FEATURES),
            lookback, pred_time, len(event_codes),
            temporal_names=SIM_TEMPORAL_FEATURES, static_names=SIM_STATIC_FEATURES,
        )
        loss_fn = CompositeSurvivalLoss(alpha=0.5, l2_lambda=1e-4, use_composite=True)
        model, _, _ = train_deep_model(model, tr_loader, va_loader, loss_fn, lr=1e-3, weight_decay=1e-4, max_epochs=1, patience=2)
        preds_df, extras = predict_deep_model(model, te_ds, te_loader, eval_horizons, event_codes)
        assert len(preds_df) == len(te_ds)
        if m_name == 'transvsurv':
            assert 'temporal_weights' in extras and 'static_weights' in extras and 'attentions' in extras
            summary = evaluate_predictions_with_bootstrap(preds_df, eval_horizons, event_codes, n_bootstrap=20, seed=1234)
            print("[PASS] TransVSurv bootstrap sample CI (e1, dt=1):", format_ci(summary[('cindex', 1, 1)]))
        print(f"[PASS] Deep model: {m_name}")

    # Test all classical baselines
    feature_cols = SIM_STATIC_FEATURES + SIM_TEMPORAL_FEATURES
    meta = te_ds.get_window_metadata()
    for c_name in CLASSICAL_MODEL_NAMES:
        preds_df = run_classical_baseline(c_name, tr_df, te_df, meta, feature_cols, eval_horizons, event_codes, seed=1234)
        assert len(preds_df) == len(te_ds)
        for e in event_codes:
            for dt in eval_horizons:
                col = f'cif_e{e}_dt{dt}'
                assert np.all(np.isfinite(preds_df[col]))
        print(f"[PASS] Classical baseline: {c_name}")


if __name__ == '__main__':
    test_composite_loss()
    test_metrics_and_boundary_behavior()
    test_end_to_end_models_and_bootstrap()
    print("\nALL TESTS PASSED!")
