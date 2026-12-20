# TransVSurv: A Transformer-Based Framework for Dynamic Survival Analysis

Official implementation of **TransVSurv**, a Transformer-based dynamic competing-risks survival analysis framework with an embedded Variable Selection Layer (VSL), Gated Residual Connection (GRC), and composite focal/time-weighted NLL + pairwise ranking C-index loss.

## Repository Structure

| File | Description |
| --- | --- |
| `VSL.py` | Variable Selection Layer (`GRN`, `GLU`, `VariableSelectionNetwork`, `StaticCovariateEncoder`, `VSL`) |
| `transformer.py` | Positional encodings, `LinearDecoder`, and vanilla `Transformer` module |
| `VSL_transformer.py` | `VSL_Transformer` (`TransVSurv` architecture + `use_vsl` / `use_residual` ablation switches) |
| `losses.py` | Section 2.3 Composite Loss (`focal_time_weighted_nll_loss`, `pairwise_ranking_cindex_loss`, `CompositeSurvivalLoss`) |
| `metrics.py` | Time-dependent C-index, IPCW Graf Brier score, dynamic AUC, and patient-level bootstrap 95% CI |
| `baselines.py` | Deep (`RNN`, `GRU`, `LSTM`, `DeepHit`, `Dynamic-DeepHit`, `SurvTimeSurvival`) and classical (`Time-dependent Cox`, `RSF`, `GBM`, `Fine-Gray`) baselines |
| `Data_utils.py` | Longitudinal sliding-window `TimeSeriesDataset` with padding and missingness masks |
| `experiment_config.py` | Cohort feature definitions and patient-stratified train/test and 5-fold CV splits |
| `engine.py` | Shared 5-fold CV epoch selection, full training-pool retraining, and bootstrap evaluation pipeline |
| `main_real.py` | Full benchmark across all models on internal (Weitang) and external (Kunshan) cohorts |
| `ablation.py` | Ablation study (`Full`, `w/o VSL`, `w/o GRC`, `w/o Composite Loss`) |
| `synthetic_data.py` | Synthetic longitudinal & survival data generator (single-event and competing-risks, Section 2.4.1) |
| `run_simulation.py` | 5-fold CV simulation benchmark and VSL weight extraction |
| `interpretability.py` | 5-fold VSL feature weights, Transformer attention extraction, and permutation importance |
| `optuna_tune.py` | Optuna hyperparameter optimization |
| `test_pipeline.py` | End-to-end verification suite on synthetic data |

## Installation

```bash
pip install -r requirements.txt
```

## Quick Verification (Synthetic Data)

Run the end-to-end verification test (synthetic data generation, composite loss, all deep & classical baselines, metrics, and patient-level bootstrap):

```bash
python test_pipeline.py
```

Run the full simulation study (Supplementary Tables 4–6):

```bash
python run_simulation.py --setting both
```

## Real-World Cohort Evaluation

Place the aligned cohort CSV files (`Data/相城训练数据.csv` and `Data/昆山外部验证数据.csv`, available upon reasonable request due to clinical privacy/ethics restrictions) in `Data/`, then run:

```bash
# Full benchmark across TransVSurv and all 10 baselines with 1,000-replicate patient-level bootstrap
python main_real.py

# Ablation study (Table 7)
python ablation.py

# Interpretability analysis (VSL weights, attention heatmaps, permutation importance)
python interpretability.py
```
