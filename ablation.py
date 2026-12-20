"""Ablation study script reproducing Table 7 (Full, w/o VSL, w/o GRC, w/o Composite Loss)."""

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

from engine import run_deep_experiment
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


def main():
    parser = argparse.ArgumentParser(description='TransVSurv Ablation Study (Table 7)')
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--n_bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--output_dir', type=str, default='results/ablation')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    wt, ks = load_aligned_data()
    rest_ids, test_ids = patient_stratified_split(wt, 0.2, args.seed)
    train_pool_df = subset_by_ids(wt, rest_ids)
    internal_test_df = subset_by_ids(wt, test_ids)
    folds = patient_stratified_kfold(wt, rest_ids, 5, args.seed)

    variants = [
        ('Full', 'full', True),
        ('w/o VSL', 'wo_vsl', True),
        ('w/o GRC', 'wo_grc', True),
        ('w/o Composite Loss', 'full', False),
    ]

    rows = []
    for label, model_key, use_comp in variants:
        print(f"\n=== Ablation Variant: {label} ===")
        res = run_deep_experiment(
            model_name=model_key,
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
            use_composite_loss=use_comp,
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            device=device,
        )
        row = {'Variant': label}
        for dt in EVAL_TIMES:
            v_int = res['internal_metrics'][('cindex', 1, dt)]['point']
            v_ext = res['external_metrics'][('cindex', 1, dt)]['point']
            row[f'Int_dt{dt}'] = round(v_int, 3) if not np.isnan(v_int) else 'NA'
            row[f'Ext_dt{dt}'] = round(v_ext, 3) if not np.isnan(v_ext) else 'NA'
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(args.output_dir, 'ablation_table7.csv')
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved ablation results to {out_path}")
    print(out_df.to_string(index=False))


if __name__ == '__main__':
    main()
