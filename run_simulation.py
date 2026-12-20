"""Simulation benchmark script reproducing Supplementary Tables 4, 5, and 6."""

import argparse
import os
import random
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from baselines import build_deep_model, run_classical_baseline
from Data_utils import TimeSeriesDataset
from engine import (
    CLASSICAL_MODEL_NAMES,
    DEEP_MODEL_NAMES,
    DEEP_OPT_CONFIG,
    make_loader,
    predict_deep_model,
    train_deep_model,
)
from experiment_config import patient_stratified_kfold, subset_by_ids
from losses import CompositeSurvivalLoss
from metrics import time_dependent_cindex
from synthetic_data import (
    SIM_STATIC_FEATURES,
    SIM_TEMPORAL_FEATURES,
    generate_synthetic_dataset,
)


SIM_LOOKBACK = 5
SIM_PRED_TIME = 10
SIM_EVAL_TIMES = [1, 3, 5, 7, 9]


def fit_sim_scaler(df: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[SIM_TEMPORAL_FEATURES].to_numpy(dtype=np.float64))
    return scaler


def run_simulation_benchmark(
    competing_risks: bool,
    models: list,
    n_subjects: int = 3000,
    max_epochs: int = 100,
    patience: int = 5,
    batch_size: int = 256,
    seed: int = 1234,
    output_dir: str = 'results/simulation',
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    df = generate_synthetic_dataset(
        n_subjects=n_subjects, n_timepoints=30, duration=15.0,
        competing_risks=competing_risks, seed=seed
    )
    event_codes = [1, 2] if competing_risks else [1]
    setting_tag = 'multi_event' if competing_risks else 'single_event'
    print(f"\n=== Synthetic ({setting_tag}): {df['ID'].nunique()} subjects, "
          f"event counts={df.groupby('ID')['final_event'].first().value_counts().to_dict()} ===")

    all_ids = df['ID'].unique()
    folds = patient_stratified_kfold(df, all_ids, n_splits=5, seed=seed)

    summary_rows = []
    vsl_rows = []

    for name in models:
        key = name.lower()
        fold_scores = {(e, dt): [] for e in event_codes for dt in SIM_EVAL_TIMES}

        for f_idx, (tr_ids, va_ids) in enumerate(folds):
            tr_df = subset_by_ids(df, tr_ids)
            va_df = subset_by_ids(df, va_ids)

            if key in DEEP_MODEL_NAMES:
                cfg = DEEP_OPT_CONFIG[key]
                scaler = fit_sim_scaler(tr_df)
                _, tr_loader = make_loader(
                    tr_df, SIM_TEMPORAL_FEATURES, SIM_STATIC_FEATURES,
                    SIM_LOOKBACK, SIM_PRED_TIME, stride=1, scaler=scaler,
                    batch_size=batch_size, shuffle=True,
                )
                va_ds, va_loader = make_loader(
                    va_df, SIM_TEMPORAL_FEATURES, SIM_STATIC_FEATURES,
                    SIM_LOOKBACK, SIM_PRED_TIME, stride=1, scaler=scaler,
                    batch_size=batch_size, shuffle=False,
                )
                model = build_deep_model(
                    key, len(SIM_TEMPORAL_FEATURES), len(SIM_STATIC_FEATURES),
                    SIM_LOOKBACK, SIM_PRED_TIME, len(event_codes),
                    temporal_names=SIM_TEMPORAL_FEATURES, static_names=SIM_STATIC_FEATURES,
                ).to(device)
                loss_fn = CompositeSurvivalLoss(alpha=0.5, l2_lambda=cfg['l2_lambda'], use_composite=True)
                model, _, _ = train_deep_model(
                    model, tr_loader, va_loader, loss_fn,
                    lr=cfg['lr'], weight_decay=cfg['weight_decay'],
                    max_epochs=max_epochs, patience=patience,
                    device=device, log_prefix=f'[{setting_tag}:{name}] F{f_idx + 1} ',
                )
                preds_df, extras = predict_deep_model(
                    model, va_ds, va_loader, SIM_EVAL_TIMES, event_codes, device=device
                )

                if key == 'transvsurv' and not competing_risks:
                    tw = extras['temporal_weights'].mean(axis=(0, 1))
                    sw = extras['static_weights'].mean(axis=0)
                    for m_name, w in zip(SIM_TEMPORAL_FEATURES, tw):
                        vsl_rows.append({'fold': f_idx + 1, 'group': 'temporal', 'variable': m_name, 'weight': float(w)})
                    for s_name, w in zip(SIM_STATIC_FEATURES, sw):
                        vsl_rows.append({'fold': f_idx + 1, 'group': 'static', 'variable': s_name, 'weight': float(w)})

            elif key in CLASSICAL_MODEL_NAMES:
                va_ds = TimeSeriesDataset(
                    va_df, SIM_TEMPORAL_FEATURES, SIM_STATIC_FEATURES, 'ID', 'time_idx',
                    SIM_LOOKBACK, SIM_PRED_TIME, 'event', 'time', 'final_event', stride=1
                )
                preds_df = run_classical_baseline(
                    key, tr_df, va_df, va_ds.get_window_metadata(),
                    SIM_STATIC_FEATURES + SIM_TEMPORAL_FEATURES,
                    SIM_EVAL_TIMES, event_codes, seed=seed
                )
            else:
                raise ValueError(f"Unknown model: {name}")

            dur = preds_df['duration'].to_numpy(dtype=np.float64)
            ev = preds_df['event'].to_numpy(dtype=np.int64)
            for e in event_codes:
                for dt in SIM_EVAL_TIMES:
                    c_val = time_dependent_cindex(dur, ev, preds_df[f'cif_e{e}_dt{dt}'].to_numpy(), dt, e)
                    if not np.isnan(c_val):
                        fold_scores[(e, dt)].append(c_val)

        row = {'model': name, 'setting': setting_tag}
        for e in event_codes:
            for dt in SIM_EVAL_TIMES:
                vals = fold_scores[(e, dt)]
                if vals:
                    row[f'e{e}_dt{dt}'] = f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"
                else:
                    row[f'e{e}_dt{dt}'] = 'NA'
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    out_csv = os.path.join(output_dir, f'simulation_{setting_tag}.csv')
    summary_df.to_csv(out_csv, index=False)
    print(f"\nSaved {setting_tag} results to {out_csv}")
    print(summary_df.to_string(index=False))

    if vsl_rows:
        vsl_df = pd.DataFrame(vsl_rows)
        pivot = vsl_df.pivot_table(index=['group', 'variable'], columns='fold', values='weight')
        pivot['Mean'] = pivot.mean(axis=1)
        vsl_path = os.path.join(output_dir, 'simulation_vsl_weights.csv')
        pivot.to_csv(vsl_path)
        print(f"\nSaved 5-fold VSL weights to {vsl_path}")
        print(pivot)


def main():
    parser = argparse.ArgumentParser(description='TransVSurv Simulation Studies (Supp Tables 4-6)')
    parser.add_argument('--setting', choices=['single', 'multi', 'both'], default='both')
    parser.add_argument('--models', nargs='+', default=DEEP_MODEL_NAMES + CLASSICAL_MODEL_NAMES)
    parser.add_argument('--n_subjects', type=int, default=3000)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--output_dir', type=str, default='results/simulation')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.setting in ('single', 'both'):
        run_simulation_benchmark(
            False, args.models, args.n_subjects, args.max_epochs,
            args.patience, args.batch_size, args.seed, args.output_dir
        )
    if args.setting in ('multi', 'both'):
        run_simulation_benchmark(
            True, args.models, args.n_subjects, args.max_epochs,
            args.patience, args.batch_size, args.seed, args.output_dir
        )


if __name__ == '__main__':
    main()
