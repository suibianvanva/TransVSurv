"""Baseline survival models from Section 2.5 and Supplementary Table 1.

Deep learning baselines:
    - RNN, GRU, LSTM (sequence models with LinearDecoder)
    - DeepHit (flattened sliding-window MLP with LinearDecoder)
    - Dynamic-DeepHit (recurrent encoder + temporal attention + residual + LinearDecoder)
    - SurvTimeSurvival (Transformer encoder without VSL or GRC)

Classical survival baselines:
    - Time-dependent Cox (counting-process start-stop formulation via lifelines)
    - Random Survival Forest (RSF via scikit-survival)
    - Gradient Boosting Machine (GBM via scikit-survival)
    - Fine-Gray subdistribution hazard model (IPCW competing-risk weighted Cox)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer import LinearDecoder, PositionalEncoding


# ---------------------------------------------------------------------------
# Deep Learning Dynamic Survival Baselines
# ---------------------------------------------------------------------------

def _flatten_sequence_inputs(temporal_features, static_features, mask, time_idx,
                             temporal_missing_mask=None, static_missing_mask=None):
    """Flatten (B, T, M, 1), (B, S, 1), time_idx (B, T) into (B, T, M + S + 1)."""
    bsz, seq_len, _, _ = temporal_features.shape
    tf = temporal_features.squeeze(-1)
    if temporal_missing_mask is not None:
        tf = tf.masked_fill(temporal_missing_mask, 0.0)
    sf = static_features.squeeze(-1)
    if static_missing_mask is not None:
        sf = sf.masked_fill(static_missing_mask, 0.0)
    sf_exp = sf.unsqueeze(1).expand(bsz, seq_len, -1)
    ti = time_idx.float().unsqueeze(-1)
    x = torch.cat([tf, sf_exp, ti], dim=-1)
    if mask is not None:
        x = x * (~mask).unsqueeze(-1).float()
    return x


class RecurrentSurvivalNet(nn.Module):
    """RNN / GRU / LSTM dynamic competing-risks survival baseline."""

    def __init__(
        self,
        rnn_type: str,
        temporal_len: int,
        static_len: int,
        lookback_time: int,
        pred_time: int,
        n_events: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        in_dim = temporal_len + static_len + 1
        rnn_cls = {'rnn': nn.RNN, 'gru': nn.GRU, 'lstm': nn.LSTM}[rnn_type.lower()]
        self.rnn = rnn_cls(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.linear_decoder = LinearDecoder(lookback_time, hidden_dim, pred_time, n_events)

    def forward(self, temporal_features, static_features, mask, time_idx,
                temporal_missing_mask=None, static_missing_mask=None):
        x = _flatten_sequence_inputs(
            temporal_features, static_features, mask, time_idx,
            temporal_missing_mask, static_missing_mask
        )
        out, _ = self.rnn(x)
        out = self.dropout(out)
        hazards = self.linear_decoder(out)
        return hazards, {}


class DeepHitWindowMLP(nn.Module):
    """DeepHit adapted for longitudinal data via flattened sliding-window MLP (Section 2.5)."""

    def __init__(
        self,
        temporal_len: int,
        static_len: int,
        lookback_time: int,
        pred_time: int,
        n_events: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.27,
    ):
        super().__init__()
        in_dim = lookback_time * (temporal_len + static_len + 1)
        layers = []
        cur = in_dim
        for _ in range(num_layers):
            layers.extend([nn.Linear(cur, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
            cur = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.linear_decoder = LinearDecoder(1, hidden_dim, pred_time, n_events)

    def forward(self, temporal_features, static_features, mask, time_idx,
                temporal_missing_mask=None, static_missing_mask=None):
        x = _flatten_sequence_inputs(
            temporal_features, static_features, mask, time_idx,
            temporal_missing_mask, static_missing_mask
        )
        h = self.mlp(x.reshape(x.size(0), -1)).unsqueeze(1)
        hazards = self.linear_decoder(h)
        return hazards, {}


class DynamicDeepHitBaseline(nn.Module):
    """Dynamic-DeepHit baseline: LSTM sequence encoder + temporal attention + residual."""

    def __init__(
        self,
        temporal_len: int,
        static_len: int,
        lookback_time: int,
        pred_time: int,
        n_events: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        in_dim = temporal_len + static_len + 1
        self.rnn = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden_dim, 1)
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear_decoder = LinearDecoder(lookback_time, hidden_dim, pred_time, n_events)

    def forward(self, temporal_features, static_features, mask, time_idx,
                temporal_missing_mask=None, static_missing_mask=None):
        x = _flatten_sequence_inputs(
            temporal_features, static_features, mask, time_idx,
            temporal_missing_mask, static_missing_mask
        )
        h_seq, _ = self.rnn(x)  # (B, T, H)
        scores = self.attn(torch.tanh(h_seq)).squeeze(-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)
        alpha = torch.softmax(scores, dim=-1).unsqueeze(-1)
        context = (h_seq * alpha).sum(dim=1, keepdim=True).expand_as(h_seq)
        combined = self.dropout(F.relu(self.proj(torch.cat([h_seq, context], dim=-1))))
        hazards = self.linear_decoder(combined)
        return hazards, {'temporal_attention': alpha.squeeze(-1)}


class SurvTimeSurvivalBaseline(nn.Module):
    """Transformer baseline on concatenated longitudinal + static features (without VSL/GRC)."""

    def __init__(
        self,
        temporal_len: int,
        static_len: int,
        lookback_time: int,
        pred_time: int,
        n_events: int,
        num_heads: int = 16,
        num_layers: int = 2,
        hidden_dim: int = 128,
        d_model: int = 512,
        dropout: float = 0.106,
    ):
        super().__init__()
        in_dim = temporal_len + static_len + 1
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, lookback_time)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.linear_decoder = LinearDecoder(lookback_time, hidden_dim, pred_time, n_events)

    def forward(self, temporal_features, static_features, mask, time_idx,
                temporal_missing_mask=None, static_missing_mask=None):
        x = _flatten_sequence_inputs(
            temporal_features, static_features, mask, time_idx,
            temporal_missing_mask, static_missing_mask
        )
        h = self.pos_enc(self.input_proj(x))
        h = self.encoder(h, src_key_padding_mask=mask)
        h = self.fc(h)
        hazards = self.linear_decoder(h)
        return hazards, {}


def build_deep_model(
    model_name: str,
    temporal_len: int,
    static_len: int,
    lookback_time: int,
    pred_time: int,
    n_events: int,
    temporal_names=None,
    static_names=None,
):
    """Factory returning a deep survival model configured per Supplementary Table 1."""
    from VSL_transformer import VSL_Transformer

    key = model_name.lower()
    if key in ('transvsurv', 'full'):
        return VSL_Transformer(
            temporal_len=temporal_len, static_len=static_len,
            lookback_time=lookback_time, pred_time=pred_time, n_events=n_events,
            num_heads=16, num_layers=2, hidden_dim=256, d_model=512, dropout=0.2071,
            temporal_variable_names=temporal_names, static_variable_names=static_names,
            use_residual=True, use_vsl=True,
        )
    if key == 'wo_vsl':
        return VSL_Transformer(
            temporal_len=temporal_len, static_len=static_len,
            lookback_time=lookback_time, pred_time=pred_time, n_events=n_events,
            num_heads=16, num_layers=2, hidden_dim=256, d_model=512, dropout=0.2071,
            temporal_variable_names=temporal_names, static_variable_names=static_names,
            use_residual=True, use_vsl=False,
        )
    if key == 'wo_grc':
        return VSL_Transformer(
            temporal_len=temporal_len, static_len=static_len,
            lookback_time=lookback_time, pred_time=pred_time, n_events=n_events,
            num_heads=16, num_layers=2, hidden_dim=256, d_model=512, dropout=0.2071,
            temporal_variable_names=temporal_names, static_variable_names=static_names,
            use_residual=False, use_vsl=True,
        )
    if key in ('rnn', 'gru', 'lstm'):
        return RecurrentSurvivalNet(
            rnn_type=key, temporal_len=temporal_len, static_len=static_len,
            lookback_time=lookback_time, pred_time=pred_time, n_events=n_events,
            hidden_dim=256, num_layers=2, dropout=0.19632,
        )
    if key == 'deephit':
        return DeepHitWindowMLP(
            temporal_len=temporal_len, static_len=static_len,
            lookback_time=lookback_time, pred_time=pred_time, n_events=n_events,
            hidden_dim=128, num_layers=3, dropout=0.269853,
        )
    if key in ('dynamic-deephit', 'dynamic_deephit'):
        return DynamicDeepHitBaseline(
            temporal_len=temporal_len, static_len=static_len,
            lookback_time=lookback_time, pred_time=pred_time, n_events=n_events,
            hidden_dim=256, num_layers=2, dropout=0.100259,
        )
    if key in ('survtimesurvival', 'transformer'):
        return SurvTimeSurvivalBaseline(
            temporal_len=temporal_len, static_len=static_len,
            lookback_time=lookback_time, pred_time=pred_time, n_events=n_events,
            num_heads=16, num_layers=2, hidden_dim=128, d_model=512, dropout=0.105986,
        )
    raise ValueError(f"Unknown deep model name: {model_name}")


# ---------------------------------------------------------------------------
# Classical Survival Baselines (Time-dependent Cox, RSF, GBM, Fine-Gray)
# ---------------------------------------------------------------------------

def _baseline_patient_table(df: pd.DataFrame, feature_cols, id_col='ID', time_col='time_idx',
                           surv_col='time', final_event_col='final_event', medians=None):
    """Extract one baseline row per patient with median imputation."""
    df_sorted = df.sort_values([id_col, time_col])
    first_rows = df_sorted.groupby(id_col, as_index=False).first()
    X = first_rows[feature_cols].copy()
    if medians is None:
        medians = X.median(numeric_only=True).fillna(0.0)
    X = X.fillna(medians).fillna(0.0)
    return first_rows[[id_col, surv_col, final_event_col]].copy(), X, medians


def _to_counting_process(df: pd.DataFrame, feature_cols, event_code: int,
                         id_col='ID', time_col='time_idx', surv_col='time',
                         final_event_col='final_event', medians=None):
    """Convert longitudinal dataframe into counting-process (start, stop] intervals."""
    df_sorted = df.sort_values([id_col, time_col]).copy()
    if medians is None:
        medians = df_sorted[feature_cols].median(numeric_only=True).fillna(0.0)
    df_sorted[feature_cols] = df_sorted[feature_cols].fillna(medians).fillna(0.0)

    records = []
    for pid, grp in df_sorted.groupby(id_col):
        grp = grp.reset_index(drop=True)
        surv_t = float(grp[surv_col].iloc[0])
        fe = int(grp[final_event_col].iloc[0])
        times = grp[time_col].to_numpy(dtype=np.float64)
        for idx in range(len(grp)):
            start = float(times[idx])
            if idx + 1 < len(grp):
                stop = float(times[idx + 1])
                ev = 0
            else:
                stop = max(start + 1e-3, surv_t)
                ev = 1 if fe == event_code else 0
            if stop <= start:
                stop = start + 1e-3
            row = {id_col: pid, 'start': start, 'stop': stop, 'event_ind': ev}
            for c in feature_cols:
                row[c] = float(grp[c].iloc[idx])
            records.append(row)
    return pd.DataFrame(records), medians


def run_classical_baseline(
    model_name: str,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    eval_windows_meta: list,
    feature_cols: list,
    eval_horizons: list,
    event_codes: list,
    seed: int = 1234,
) -> pd.DataFrame:
    """Fit a classical survival baseline on train_df and predict CIF on eval_windows_meta.

    Returns a DataFrame ready for metrics.evaluate_predictions_with_bootstrap.
    """
    from lifelines import CoxTimeVaryingFitter, CoxPHFitter
    from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    from sksurv.util import Surv
    from metrics import kaplan_meier_censoring_survival

    key = model_name.lower()
    meta_df = pd.DataFrame(eval_windows_meta)
    out_df = meta_df[['patient_id', 'duration', 'event']].copy()

    # Patient-level baseline tables
    tr_pat, X_tr, medians = _baseline_patient_table(train_df, feature_cols)
    # Build landmark feature rows aligned with eval_windows_meta
    eval_sorted = eval_df.sort_values(['ID', 'time_idx'])
    eval_grouped = {pid: g.reset_index(drop=True) for pid, g in eval_sorted.groupby('ID')}

    # Precompute baseline/landmark covariates for eval windows
    ev_cov_rows = []
    for row in eval_windows_meta:
        g = eval_grouped[row['patient_id']]
        if key == 'td_cox':
            # Latest observed covariates at landmark
            idx = max(0, min(len(g) - 1, row['pred_start'] - 1))
            vals = g.iloc[idx][feature_cols]
        else:
            vals = g.iloc[0][feature_cols]
        ev_cov_rows.append(vals.fillna(medians).fillna(0.0).to_dict())
    X_ev_win = pd.DataFrame(ev_cov_rows, columns=feature_cols).fillna(0.0)

    # Drop zero-variance columns in training to stabilize classical solvers
    non_const = [c for c in feature_cols if X_tr[c].std() > 1e-8]
    if not non_const:
        non_const = feature_cols

    for e in event_codes:
        if key == 'td_cox':
            cp_tr, cp_medians = _to_counting_process(train_df, non_const, event_code=e, medians=medians)
            ctv = CoxTimeVaryingFitter(penalizer=1.0)
            ctv.fit(cp_tr[['ID', 'start', 'stop', 'event_ind'] + non_const],
                    id_col='ID', start_col='start', stop_col='stop', event_col='event_ind')
            # Breslow baseline cumulative hazard increments
            base_cumhaz = ctv.baseline_cumulative_hazard_
            log_hr = np.clip(ctv.predict_log_partial_hazard(X_ev_win[non_const]).to_numpy(), -20.0, 20.0)
            hr = np.exp(log_hr)
            t_grid = base_cumhaz.index.to_numpy(dtype=np.float64)
            h0_vals = base_cumhaz.iloc[:, 0].to_numpy(dtype=np.float64)
            for dt in eval_horizons:
                # H0(t + dt) - H0(t) averaged across landmarks or H0(dt)
                h0_dt = np.array([
                    max(0.0, float(np.interp(lm + dt, t_grid, h0_vals) - np.interp(lm, t_grid, h0_vals)))
                    for lm in meta_df['landmark_time'].to_numpy(dtype=np.float64)
                ])
                cif_vals = 1.0 - np.exp(-h0_dt * hr)
                out_df[f'cif_e{e}_dt{dt}'] = np.clip(cif_vals, 0.0, 1.0)

        elif key in ('rsf', 'gbm'):
            y_tr = Surv.from_arrays(
                event=(tr_pat['final_event'].to_numpy() == e),
                time=np.maximum(tr_pat['time'].to_numpy(dtype=np.float64), 1e-3),
            )
            if key == 'rsf':
                clf = RandomSurvivalForest(
                    n_estimators=200, max_depth=5, min_samples_split=10,
                    n_jobs=-1, random_state=seed,
                )
            else:
                clf = GradientBoostingSurvivalAnalysis(
                    n_estimators=200, max_depth=3, learning_rate=0.159821,
                    random_state=seed,
                )
            clf.fit(X_tr[non_const].to_numpy(dtype=np.float64), y_tr)
            surv_funcs = clf.predict_survival_function(X_ev_win[non_const].to_numpy(dtype=np.float64))
            max_train_t = max(float(f.x[-1]) for f in surv_funcs)
            for dt in eval_horizons:
                t_q = min(float(dt), max_train_t)
                cif_vals = np.array([1.0 - float(fn(t_q)) for fn in surv_funcs])
                out_df[f'cif_e{e}_dt{dt}'] = np.clip(cif_vals, 0.0, 1.0)

        elif key == 'fine_gray':
            # Fine-Gray subdistribution hazard approximation via IPCW-weighted risk set
            # Subjects with competing event e' != e stay in risk set up to max follow-up
            # with weight G(T_max) / G(T_i) approximated by G(censoring)
            dur_tr = np.maximum(tr_pat['time'].to_numpy(dtype=np.float64), 1e-3)
            ev_tr = tr_pat['final_event'].to_numpy(dtype=np.int64)
            g_func = kaplan_meier_censoring_survival(dur_tr, ev_tr)
            max_t = float(np.max(dur_tr))
            fg_dur = np.where((ev_tr > 0) & (ev_tr != e), max_t + 1e-3, dur_tr)
            fg_ev = (ev_tr == e).astype(np.int64)
            fg_weights = np.array([
                (g_func(max_t) / g_func(dur_tr[i], left_limit=True)) if (ev_tr[i] > 0 and ev_tr[i] != e) else 1.0
                for i in range(len(dur_tr))
            ], dtype=np.float64)
            fg_weights = np.clip(fg_weights, 0.05, 10.0)

            fg_df = X_tr[non_const].copy()
            fg_df['T'] = fg_dur
            fg_df['E'] = fg_ev
            fg_df['W'] = fg_weights
            cph = CoxPHFitter(penalizer=1.0)
            cph.fit(fg_df, duration_col='T', event_col='E', weights_col='W', robust=True)
            sf = cph.predict_survival_function(X_ev_win[non_const], times=eval_horizons)
            for dt in eval_horizons:
                cif_vals = 1.0 - sf.loc[dt].to_numpy(dtype=np.float64)
                out_df[f'cif_e{e}_dt{dt}'] = np.clip(cif_vals, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown classical baseline: {model_name}")

    return out_df
