"""Shared training, inference, and cross-validation pipeline for TransVSurv."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from Data_utils import TimeSeriesDataset
from baselines import build_deep_model, run_classical_baseline
from losses import CompositeSurvivalLoss
from metrics import (
    evaluate_predictions_with_bootstrap,
    format_ci,
    hazards_to_cif_numpy,
)


# Hyperparameters from Supplementary Table 1
DEEP_OPT_CONFIG = {
    'transvsurv': dict(lr=2.010254896e-4, weight_decay=1.154852664e-3, l2_lambda=1.2548796315e-4),
    'full': dict(lr=2.010254896e-4, weight_decay=1.154852664e-3, l2_lambda=1.2548796315e-4),
    'wo_vsl': dict(lr=2.010254896e-4, weight_decay=1.154852664e-3, l2_lambda=1.2548796315e-4),
    'wo_grc': dict(lr=2.010254896e-4, weight_decay=1.154852664e-3, l2_lambda=1.2548796315e-4),
    'rnn': dict(lr=1.98547523e-4, weight_decay=1.259635418e-3, l2_lambda=1.8963541e-4),
    'gru': dict(lr=1.98547523e-4, weight_decay=1.259635418e-3, l2_lambda=1.8963541e-4),
    'lstm': dict(lr=1.98547523e-4, weight_decay=1.259635418e-3, l2_lambda=1.8963541e-4),
    'deephit': dict(lr=2.23698541e-4, weight_decay=1.59632012e-3, l2_lambda=1.59863254e-4),
    'survtimesurvival': dict(lr=1.87563298e-4, weight_decay=1.00235485e-3, l2_lambda=1.478963e-4),
    'dynamic-deephit': dict(lr=2.6254783e-4, weight_decay=1.3695214e-3, l2_lambda=1.9632451e-4),
}

DEEP_MODEL_NAMES = [
    'rnn', 'gru', 'lstm', 'deephit', 'survtimesurvival', 'dynamic-deephit', 'transvsurv'
]
CLASSICAL_MODEL_NAMES = ['td_cox', 'rsf', 'gbm', 'fine_gray']


def apply_scaler_to_df(df: pd.DataFrame, scaler, temporal_features: list) -> pd.DataFrame:
    df = df.copy()
    arr = df[temporal_features].to_numpy(dtype=np.float64)
    df[temporal_features] = scaler.transform(arr)
    return df


def make_loader(
    df: pd.DataFrame,
    temporal_features: list,
    static_features: list,
    lookback: int,
    pred_time: int,
    stride: int = 1,
    scaler=None,
    batch_size: int = 256,
    shuffle=None,
    num_workers: int = 0,
    pin_memory: bool = False,
):
    """Build TimeSeriesDataset and DataLoader for a longitudinal cohort dataframe."""
    if scaler is not None:
        df = apply_scaler_to_df(df, scaler, temporal_features)
    ds = TimeSeriesDataset(
        df, temporal_features, static_features, 'ID', 'time_idx',
        lookback, pred_time, 'event', 'time', 'final_event', stride
    )
    do_shuffle = (stride > 0) if shuffle is None else shuffle
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=do_shuffle,
        collate_fn=TimeSeriesDataset.collate_fn,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        pin_memory=pin_memory,
    )
    return ds, loader


def train_deep_model(
    model,
    train_loader,
    val_loader,
    loss_fn: CompositeSurvivalLoss,
    lr: float,
    weight_decay: float,
    max_epochs: int = 100,
    patience: int = 5,
    fixed_epochs: int = None,
    device=None,
    log_prefix: str = '',
):
    """Train a deep survival model with early stopping or fixed retrain epochs."""
    if device is None:
        device = next(model.parameters()).device
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float('inf')
    best_state = None
    best_epoch = 0
    no_improve = 0
    n_epochs = max_epochs if fixed_epochs is None else fixed_epochs

    for epoch in range(n_epochs):
        model.train()
        train_ld = None
        for batch in train_loader:
            tf, sf, ev, ti, tg, tm, sm, st, fe, mask = [x.to(device) for x in batch]
            opt.zero_grad()
            pred, _ = model(tf, sf, mask, ti, temporal_missing_mask=tm, static_missing_mask=sm)
            loss, train_ld = loss_fn(pred, tg, model=model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                tf, sf, ev, ti, tg, tm, sm, st, fe, mask = [x.to(device) for x in batch]
                pred, _ = model(tf, sf, mask, ti, temporal_missing_mask=tm, static_missing_mask=sm)
                l, _ = loss_fn(pred, tg, model=model)
                val_loss += float(l.item())
        val_loss /= max(len(val_loader), 1)

        if train_ld is not None:
            print(
                f"{log_prefix}Ep {epoch + 1}/{n_epochs}: val={val_loss:.4f} | "
                f"nll={train_ld['nll']:.4f} rank={train_ld['ranking']:.4f} l2={train_ld['l2']:.5f}",
                flush=True,
            )

        if fixed_epochs is None:
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch + 1
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val, max(best_epoch, 1)


@torch.no_grad()
def predict_deep_model(
    model,
    dataset: TimeSeriesDataset,
    loader: DataLoader,
    eval_horizons: list,
    event_codes: list,
    device=None,
):
    """Run deterministic inference on a DataLoader and return CIF predictions DataFrame."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    hazards_list = []
    temp_w_list = []
    stat_w_list = []
    attn_list = []

    for batch in loader:
        tf, sf, ev, ti, tg, tm, sm, st, fe, mask = [x.to(device) for x in batch]
        pred, extras = model(tf, sf, mask, ti, temporal_missing_mask=tm, static_missing_mask=sm)
        hazards_list.append(pred.cpu().numpy())
        if isinstance(extras, dict):
            if extras.get('temporal_selection_weights') is not None:
                temp_w_list.append(extras['temporal_selection_weights'].cpu().numpy())
            if extras.get('static_selection_weights') is not None:
                stat_w_list.append(extras['static_selection_weights'].cpu().numpy())
            if extras.get('encoder_attentions'):
                attn_list.append([a.cpu().numpy() for a in extras['encoder_attentions']])

    hazards = np.concatenate(hazards_list, axis=0)  # (N_win, pred_time, n_events)
    cif = hazards_to_cif_numpy(hazards)

    meta_df = pd.DataFrame(dataset.get_window_metadata())
    out_df = meta_df[['patient_id', 'duration', 'event']].copy()
    for e_idx, e_code in enumerate(event_codes):
        for dt in eval_horizons:
            step_idx = min(dt - 1, cif.shape[1] - 1)
            out_df[f'cif_e{e_code}_dt{dt}'] = cif[:, step_idx, e_idx]

    extras_out = {}
    if temp_w_list:
        extras_out['temporal_weights'] = np.concatenate(temp_w_list, axis=0)
    if stat_w_list:
        extras_out['static_weights'] = np.concatenate(stat_w_list, axis=0)
    if attn_list:
        n_layers = len(attn_list[0])
        extras_out['attentions'] = [
            np.concatenate([b[l] for b in attn_list], axis=0) for l in range(n_layers)
        ]
    return out_df, extras_out


def prepare_external_cohort(train_pool_df: pd.DataFrame, ext_df: pd.DataFrame,
                            temporal_features: list, static_features: list) -> pd.DataFrame:
    """Impute unavailable external predictors using training-cohort statistics (Section 2.5).

    Deep models receive training means (converted to 0 after standardization) with
    missingness masks handled automatically by TimeSeriesDataset via NaNs, or filled
    means when explicitly required. Keeping NaNs preserves the missingness indicators
    for VSL and deep baselines, while classical models impute training medians.
    """
    ext = ext_df.copy()
    for col in temporal_features + static_features:
        if col not in ext.columns:
            ext[col] = np.nan
    return ext


def run_deep_experiment(
    model_name: str,
    train_pool_df: pd.DataFrame,
    folds: list,
    internal_test_df: pd.DataFrame,
    temporal_features: list,
    static_features: list,
    lookback: int,
    pred_time: int,
    eval_horizons: list,
    event_codes: list,
    fit_scaler_fn,
    subset_fn,
    external_test_df: pd.DataFrame = None,
    use_composite_loss: bool = True,
    alpha: float = 0.5,
    max_epochs: int = 100,
    patience: int = 5,
    batch_size: int = 256,
    n_bootstrap: int = 1000,
    seed: int = 1234,
    device=None,
    num_workers: int = 0,
):
    """Run 5-fold CV epoch selection, full training-pool retrain, and bootstrap evaluation."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = DEEP_OPT_CONFIG[model_name.lower()]
    loss_fn = CompositeSurvivalLoss(
        alpha=alpha, l2_lambda=cfg['l2_lambda'], use_composite=use_composite_loss
    )

    best_epochs = []
    for f, (tr_ids, va_ids) in enumerate(folds):
        tr_df = subset_fn(train_pool_df, tr_ids)
        va_df = subset_fn(train_pool_df, va_ids)
        scaler = fit_scaler_fn(tr_df)
        _, tr_loader = make_loader(
            tr_df, temporal_features, static_features, lookback, pred_time,
            stride=1, scaler=scaler, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=(device.type == 'cuda'),
        )
        _, va_loader = make_loader(
            va_df, temporal_features, static_features, lookback, pred_time,
            stride=1, scaler=scaler, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=(device.type == 'cuda'),
        )
        model = build_deep_model(
            model_name, len(temporal_features), len(static_features),
            lookback, pred_time, len(event_codes),
            temporal_names=temporal_features, static_names=static_features,
        ).to(device)
        _, _, bep = train_deep_model(
            model, tr_loader, va_loader, loss_fn,
            lr=cfg['lr'], weight_decay=cfg['weight_decay'],
            max_epochs=max_epochs, patience=patience,
            device=device, log_prefix=f'[{model_name}] F{f + 1} ',
        )
        best_epochs.append(bep)

    retrain_epochs = int(np.median(best_epochs))
    print(f"[{model_name}] CV best_epochs={best_epochs} -> retrain_epochs={retrain_epochs}")

    full_scaler = fit_scaler_fn(train_pool_df)
    _, full_loader = make_loader(
        train_pool_df, temporal_features, static_features, lookback, pred_time,
        stride=1, scaler=full_scaler, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device.type == 'cuda'),
    )
    _, mon_loader = make_loader(
        subset_fn(train_pool_df, folds[0][1]), temporal_features, static_features,
        lookback, pred_time, stride=1, scaler=full_scaler, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
    )
    final_model = build_deep_model(
        model_name, len(temporal_features), len(static_features),
        lookback, pred_time, len(event_codes),
        temporal_names=temporal_features, static_names=static_features,
    ).to(device)
    final_model, _, _ = train_deep_model(
        final_model, full_loader, mon_loader, loss_fn,
        lr=cfg['lr'], weight_decay=cfg['weight_decay'],
        fixed_epochs=retrain_epochs, device=device,
        log_prefix=f'[{model_name}] Retrain ',
    )

    results = {'retrain_epochs': retrain_epochs, 'model': final_model, 'scaler': full_scaler}

    int_ds, int_loader = make_loader(
        internal_test_df, temporal_features, static_features, lookback, pred_time,
        stride=1, scaler=full_scaler, batch_size=batch_size, shuffle=False,
    )
    int_preds, int_extras = predict_deep_model(
        final_model, int_ds, int_loader, eval_horizons, event_codes, device=device
    )
    results['internal_preds'] = int_preds
    results['internal_extras'] = int_extras
    results['internal_metrics'] = evaluate_predictions_with_bootstrap(
        int_preds, eval_horizons, event_codes, n_bootstrap=n_bootstrap, seed=seed
    )

    if external_test_df is not None:
        ext_prep = prepare_external_cohort(
            train_pool_df, external_test_df, temporal_features, static_features
        )
        ext_ds, ext_loader = make_loader(
            ext_prep, temporal_features, static_features, lookback, pred_time,
            stride=1, scaler=full_scaler, batch_size=batch_size, shuffle=False,
        )
        ext_preds, ext_extras = predict_deep_model(
            final_model, ext_ds, ext_loader, eval_horizons, event_codes, device=device
        )
        results['external_preds'] = ext_preds
        results['external_extras'] = ext_extras
        results['external_metrics'] = evaluate_predictions_with_bootstrap(
            ext_preds, eval_horizons, event_codes, n_bootstrap=n_bootstrap, seed=seed
        )

    return results


def run_classical_experiment(
    model_name: str,
    train_pool_df: pd.DataFrame,
    internal_test_df: pd.DataFrame,
    temporal_features: list,
    static_features: list,
    lookback: int,
    pred_time: int,
    eval_horizons: list,
    event_codes: list,
    external_test_df: pd.DataFrame = None,
    n_bootstrap: int = 1000,
    seed: int = 1234,
):
    """Evaluate a classical survival baseline on the identical window sets."""
    feature_cols = static_features + temporal_features
    results = {}

    int_ds = TimeSeriesDataset(
        internal_test_df, temporal_features, static_features, 'ID', 'time_idx',
        lookback, pred_time, 'event', 'time', 'final_event', stride=1
    )
    int_preds = run_classical_baseline(
        model_name, train_pool_df, internal_test_df, int_ds.get_window_metadata(),
        feature_cols, eval_horizons, event_codes, seed=seed
    )
    results['internal_preds'] = int_preds
    results['internal_metrics'] = evaluate_predictions_with_bootstrap(
        int_preds, eval_horizons, event_codes, n_bootstrap=n_bootstrap, seed=seed
    )

    if external_test_df is not None:
        ext_prep = prepare_external_cohort(
            train_pool_df, external_test_df, temporal_features, static_features
        )
        ext_ds = TimeSeriesDataset(
            ext_prep, temporal_features, static_features, 'ID', 'time_idx',
            lookback, pred_time, 'event', 'time', 'final_event', stride=1
        )
        ext_preds = run_classical_baseline(
            model_name, train_pool_df, ext_prep, ext_ds.get_window_metadata(),
            feature_cols, eval_horizons, event_codes, seed=seed
        )
        results['external_preds'] = ext_preds
        results['external_metrics'] = evaluate_predictions_with_bootstrap(
            ext_preds, eval_horizons, event_codes, n_bootstrap=n_bootstrap, seed=seed
        )

    return results


def metrics_to_rows(model_label: str, metrics_dict: dict, cohort_name: str,
                    eval_horizons: list, event_codes: list, decimals: int = 3) -> list:
    """Convert bootstrap summary dictionary into flat table rows."""
    rows = []
    for metric_name in ('cindex', 'brier', 'auc'):
        for e_code in event_codes:
            row = {'model': model_label, 'cohort': cohort_name, 'metric': metric_name, 'event': e_code}
            for dt in eval_horizons:
                entry = metrics_dict[(metric_name, e_code, dt)]
                row[f'dt_{dt}'] = format_ci(entry, decimals=decimals)
            rows.append(row)
    return rows
