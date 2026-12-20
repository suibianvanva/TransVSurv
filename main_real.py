"""Main training and benchmarking script for the real-world cohorts (Weitang & Kunshan).

Implements the full experimental protocol from Section 2.5:
  1. Patient-level 80/20 stratified split on Weitang (internal cohort).
  2. 5-fold patient-stratified cross-validation inside the 80% training pool to select
     the median optimal epoch under the Section 2.3 Composite Loss.
  3. Retraining on the entire 80% training pool for the median optimal epoch.
  4. Evaluation on both internal (Weitang 20% test) and external (Kunshan) cohorts across
     all baselines using time-dependent C-index, IPCW Brier score, and dynamic AUC with
     1,000-replicate patient-level bootstrap 95% confidence intervals.
"""

import argparse
import os
import random
import sys
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from engine import (
    CLASSICAL_MODEL_NAMES,
    DEEP_MODEL_NAMES,
    metrics_to_rows,
    run_classical_experiment,
    run_deep_experiment,
)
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


def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description='TransVSurv Real-World Benchmark')
    parser.add_argument(
        '--models', nargs='+',
        default=DEEP_MODEL_NAMES + CLASSICAL_MODEL_NAMES,
        help='Models to run (default: all deep and classical models)',
    )
    parser.add_argument('--alpha', type=float, default=0.5, help='Composite loss balance alpha')
    parser.add_argument('--loss', choices=['composite', 'nll'], default='composite')
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--n_bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--num_workers', type=int, default=int(os.environ.get('TRANSVSURV_WORKERS', '0')))
    parser.add_argument('--output_dir', type=str, default='results/real_world')
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    wt, ks = load_aligned_data()
    print(f"Weitang: {wt['ID'].nunique()} subjects, {len(wt)} records | "
          f"Kunshan: {ks['ID'].nunique()} subjects, {len(ks)} records")

    rest_ids, test_ids = patient_stratified_split(wt, 0.2, args.seed)
    train_pool_df = subset_by_ids(wt, rest_ids)
    internal_test_df = subset_by_ids(wt, test_ids)
    folds = patient_stratified_kfold(wt, rest_ids, 5, args.seed)

    all_rows = []
    for name in args.models:
        key = name.lower()
        print(f"\n=== Running {name} ===")
        if key in DEEP_MODEL_NAMES:
            res = run_deep_experiment(
                model_name=key,
                train_pool_df=train_pool_df,
                folds=folds,
                internal_test_df=internal_test_df,
                temporal_features=TEMPORAL_FEATURES,
                static_features=STATIC_FEATURES,
                lookback=LOOKBACK,
                pred_time=PRED_TIME,
                eval_horizons=EVAL_TIMES,
                event_codes=EVENT_CODES,
                fit_scaler_fn=fit_temporal_scaler,
                subset_fn=subset_by_ids,
                external_test_df=ks,
                use_composite_loss=(args.loss == 'composite'),
                alpha=args.alpha,
                max_epochs=args.max_epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
                device=device,
                num_workers=args.num_workers,
            )
            if key == 'transvsurv':
                torch.save(res['model'].state_dict(), os.path.join(args.output_dir, 'transvsurv_final.pt'))
        elif key in CLASSICAL_MODEL_NAMES:
            res = run_classical_experiment(
                model_name=key,
                train_pool_df=train_pool_df,
                internal_test_df=internal_test_df,
                temporal_features=TEMPORAL_FEATURES,
                static_features=STATIC_FEATURES,
                lookback=LOOKBACK,
                pred_time=PRED_TIME,
                eval_horizons=EVAL_TIMES,
                event_codes=EVENT_CODES,
                external_test_df=ks,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            )
        else:
            raise ValueError(f"Unsupported model: {name}")

        all_rows.extend(metrics_to_rows(name, res['internal_metrics'], 'internal', EVAL_TIMES, EVENT_CODES))
        all_rows.extend(metrics_to_rows(name, res['external_metrics'], 'external', EVAL_TIMES, EVENT_CODES))

    summary_df = pd.DataFrame(all_rows)
    out_csv = os.path.join(args.output_dir, 'benchmark_summary.csv')
    summary_df.to_csv(out_csv, index=False)
    print(f"\nSaved complete benchmark summary to {out_csv}")
    print(summary_df.to_string(index=False))


if __name__ == '__main__':
    main()
