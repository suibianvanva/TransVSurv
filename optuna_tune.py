"""Hyperparameter optimization script via Optuna (Section 2.5 & Supplementary Table 1)."""

import argparse
import os
import sys
import warnings

import numpy as np
import optuna
import torch

warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from baselines import build_deep_model
from engine import make_loader, train_deep_model
from experiment_config import (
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


def main():
    parser = argparse.ArgumentParser(description='Optuna Hyperparameter Search for TransVSurv')
    parser.add_argument('--model', type=str, default='transvsurv')
    parser.add_argument('--n_trials', type=int, default=30)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    wt, _ = load_aligned_data()
    rest_ids, _ = patient_stratified_split(wt, 0.2, args.seed)
    train_pool_df = subset_by_ids(wt, rest_ids)
    folds = patient_stratified_kfold(wt, rest_ids, 5, args.seed)

    def objective(trial: optuna.Trial):
        lr = trial.suggest_float('lr', 1e-4, 5e-4, log=True)
        weight_decay = trial.suggest_float('weight_decay', 5e-4, 3e-3, log=True)
        l2_lambda = trial.suggest_float('l2_lambda', 1e-5, 5e-4, log=True)
        dropout = trial.suggest_float('dropout', 0.1, 0.4)

        val_losses = []
        for tr_ids, va_ids in folds:
            tr_df = subset_by_ids(train_pool_df, tr_ids)
            va_df = subset_by_ids(train_pool_df, va_ids)
            scaler = fit_temporal_scaler(tr_df)
            _, tr_loader = make_loader(tr_df, TEMPORAL_FEATURES, STATIC_FEATURES, LOOKBACK, PRED_TIME, 1, scaler, 256, True)
            _, va_loader = make_loader(va_df, TEMPORAL_FEATURES, STATIC_FEATURES, LOOKBACK, PRED_TIME, 1, scaler, 256, False)

            model = build_deep_model(
                args.model, len(TEMPORAL_FEATURES), len(STATIC_FEATURES),
                LOOKBACK, PRED_TIME, len(EVENT_CODES), TEMPORAL_FEATURES, STATIC_FEATURES
            ).to(device)
            if hasattr(model, 'dropout'):
                model.dropout.p = dropout
            loss_fn = CompositeSurvivalLoss(alpha=0.5, l2_lambda=l2_lambda, use_composite=True)
            _, bvl, _ = train_deep_model(
                model, tr_loader, va_loader, loss_fn,
                lr=lr, weight_decay=weight_decay, max_epochs=50, patience=5, device=device
            )
            val_losses.append(bvl)
        return float(np.mean(val_losses))

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.n_trials)
    print('Best trial:', study.best_trial.value)
    print('Best params:', study.best_trial.params)


if __name__ == '__main__':
    main()
