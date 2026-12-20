"""Interpretability analysis: VSL weights, permutation importance, attention maps, dynamic trajectories."""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from Data_utils import TimeSeriesDataset
from baselines import build_deep_model
from engine import DEEP_OPT_CONFIG, make_loader, predict_deep_model, train_deep_model
from experiment_config import (
    EVAL_TIMES,
    EVENT_CODES,
    LOOKBACK,
    PRED_TIME,
    STATIC_FEATURES,
    TEMPORAL_FEATURES,
    fit_temporal_scaler,
    load_aligned_data,
    patient_stratified_kfold,
    patient_stratified_split,
    subset_by_ids,
)
from losses import CompositeSurvivalLoss
from metrics import time_dependent_cindex


def compute_permutation_importance(
    model,
    test_df: pd.DataFrame,
    scaler,
    temporal_features: list,
    static_features: list,
    lookback: int,
    pred_time: int,
    eval_horizon: int = 3,
    event_code: int = 1,
    n_repeats: int = 5,
    seed: int = 1234,
    device=None,
) -> pd.DataFrame:
    """Compute normalized permutation importance via C-index drop on test_df (Supp Table 8)."""
    rng = np.random.default_rng(seed)
    base_ds, base_loader = make_loader(
        test_df, temporal_features, static_features, lookback, pred_time,
        stride=1, scaler=scaler, batch_size=256, shuffle=False,
    )
    base_preds, _ = predict_deep_model(
        model, base_ds, base_loader, [eval_horizon], [event_code], device=device
    )
    base_c = time_dependent_cindex(
        base_preds['duration'].to_numpy(),
        base_preds['event'].to_numpy(),
        base_preds[f'cif_e{event_code}_dt{eval_horizon}'].to_numpy(),
        eval_horizon,
        event_code,
    )

    rows = []
    for group_name, cols in [('temporal', temporal_features), ('static', static_features)]:
        raw_drops = []
        for col in cols:
            drops = []
            for _ in range(n_repeats):
                perm_df = test_df.copy()
                perm_df[col] = rng.permutation(perm_df[col].to_numpy())
                p_ds, p_loader = make_loader(
                    perm_df, temporal_features, static_features, lookback, pred_time,
                    stride=1, scaler=scaler, batch_size=256, shuffle=False,
                )
                p_preds, _ = predict_deep_model(
                    model, p_ds, p_loader, [eval_horizon], [event_code], device=device
                )
                p_c = time_dependent_cindex(
                    p_preds['duration'].to_numpy(),
                    p_preds['event'].to_numpy(),
                    p_preds[f'cif_e{event_code}_dt{eval_horizon}'].to_numpy(),
                    eval_horizon,
                    event_code,
                )
                drops.append(max(0.0, float(base_c - p_c)))
            raw_drops.append(float(np.mean(drops)))
        max_drop = max(raw_drops) if raw_drops and max(raw_drops) > 0 else 1.0
        for col, d in zip(cols, raw_drops):
            rows.append({
                'group': group_name,
                'variable': col,
                'raw_cindex_drop': d,
                'normalized_importance': d / max_drop,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='TransVSurv Interpretability Analysis')
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--output_dir', type=str, default='results/interpretability')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = DEEP_OPT_CONFIG['transvsurv']

    wt, _ = load_aligned_data()
    rest_ids, test_ids = patient_stratified_split(wt, 0.2, args.seed)
    train_pool_df = subset_by_ids(wt, rest_ids)
    internal_test_df = subset_by_ids(wt, test_ids)
    folds = patient_stratified_kfold(wt, rest_ids, 5, args.seed)

    vsl_rows = []
    best_epochs = []
    for f_idx, (tr_ids, va_ids) in enumerate(folds):
        tr_df = subset_by_ids(train_pool_df, tr_ids)
        va_df = subset_by_ids(train_pool_df, va_ids)
        scaler = fit_temporal_scaler(tr_df)
        _, tr_loader = make_loader(tr_df, TEMPORAL_FEATURES, STATIC_FEATURES, LOOKBACK, PRED_TIME, 1, scaler, 256, True)
        va_ds, va_loader = make_loader(va_df, TEMPORAL_FEATURES, STATIC_FEATURES, LOOKBACK, PRED_TIME, 1, scaler, 256, False)
        model = build_deep_model(
            'transvsurv', len(TEMPORAL_FEATURES), len(STATIC_FEATURES),
            LOOKBACK, PRED_TIME, len(EVENT_CODES), TEMPORAL_FEATURES, STATIC_FEATURES
        ).to(device)
        loss_fn = CompositeSurvivalLoss(alpha=0.5, l2_lambda=cfg['l2_lambda'], use_composite=True)
        model, _, bep = train_deep_model(
            model, tr_loader, va_loader, loss_fn, cfg['lr'], cfg['weight_decay'],
            max_epochs=args.max_epochs, patience=args.patience, device=device,
            log_prefix=f'[Interp] F{f_idx + 1} '
        )
        best_epochs.append(bep)
        _, extras = predict_deep_model(model, va_ds, va_loader, EVAL_TIMES, EVENT_CODES, device=device)
        tw = extras['temporal_weights'].mean(axis=(0, 1))
        sw = extras['static_weights'].mean(axis=0)
        for name, w in zip(TEMPORAL_FEATURES, tw):
            vsl_rows.append({'fold': f_idx + 1, 'group': 'temporal', 'variable': name, 'weight': float(w)})
        for name, w in zip(STATIC_FEATURES, sw):
            vsl_rows.append({'fold': f_idx + 1, 'group': 'static', 'variable': name, 'weight': float(w)})

    vsl_df = pd.DataFrame(vsl_rows)
    vsl_pivot = vsl_df.pivot_table(index=['group', 'variable'], columns='fold', values='weight')
    vsl_pivot['Mean'] = vsl_pivot.mean(axis=1)
    vsl_pivot.to_csv(os.path.join(args.output_dir, 'real_world_vsl_weights.csv'))

    # Retrain on 80% pool for attention extraction & permutation importance on internal test
    full_scaler = fit_temporal_scaler(train_pool_df)
    _, full_loader = make_loader(train_pool_df, TEMPORAL_FEATURES, STATIC_FEATURES, LOOKBACK, PRED_TIME, 1, full_scaler, 256, True)
    test_ds, test_loader = make_loader(internal_test_df, TEMPORAL_FEATURES, STATIC_FEATURES, LOOKBACK, PRED_TIME, 1, full_scaler, 256, False)
    final_model = build_deep_model(
        'transvsurv', len(TEMPORAL_FEATURES), len(STATIC_FEATURES),
        LOOKBACK, PRED_TIME, len(EVENT_CODES), TEMPORAL_FEATURES, STATIC_FEATURES
    ).to(device)
    loss_fn = CompositeSurvivalLoss(alpha=0.5, l2_lambda=cfg['l2_lambda'], use_composite=True)
    final_model, _, _ = train_deep_model(
        final_model, full_loader, test_loader, loss_fn, cfg['lr'], cfg['weight_decay'],
        fixed_epochs=int(np.median(best_epochs)), device=device, log_prefix='[Interp] Retrain '
    )

    _, test_extras = predict_deep_model(final_model, test_ds, test_loader, EVAL_TIMES, EVENT_CODES, device=device)
    for l_idx, attn in enumerate(test_extras.get('attentions', [])):
        mean_attn = attn.mean(axis=0)
        np.save(os.path.join(args.output_dir, f'attention_layer{l_idx + 1}.npy'), mean_attn)

    perm_df = compute_permutation_importance(
        final_model, internal_test_df, full_scaler, TEMPORAL_FEATURES, STATIC_FEATURES,
        LOOKBACK, PRED_TIME, eval_horizon=3, event_code=1, device=device
    )
    perm_df.to_csv(os.path.join(args.output_dir, 'permutation_importance.csv'), index=False)
    print(f"Saved interpretability outputs to {args.output_dir}")


if __name__ == '__main__':
    main()
