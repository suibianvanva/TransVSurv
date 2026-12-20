"""Loss functions for TransVSurv and baseline deep survival models (Section 2.3)."""

import torch
import torch.nn as nn


def compute_survival_and_cif(hazards: torch.Tensor, eps: float = 1e-7):
    """Compute overall survival S(t+s) and event-specific CIF F_e(t+s) from hazards.

    Args:
        hazards: Tensor of shape (B, pred_time, n_events) with cause-specific hazards
            in [0, 1] such that sum_e h_e <= 1 at each step.
        eps: Numerical stability floor.

    Returns:
        survival: Tensor (B, pred_time), S(t+s | X) = prod_{s'=1..s} (1 - sum_e h_e(s')).
        cif: Tensor (B, pred_time, n_events), F_e(t+s | X) = sum_{s'=1..s} h_e(s') * S(s'-1).
    """
    hazards = torch.clamp(hazards, min=eps, max=1.0 - eps)
    total_hazard = torch.clamp(hazards.sum(dim=-1), max=1.0 - eps)  # (B, w)
    no_event_prob = torch.clamp(1.0 - total_hazard, min=eps)       # (B, w)

    survival = torch.cumprod(no_event_prob, dim=-1)                # (B, w)
    ones = torch.ones_like(survival[:, :1])
    prev_survival = torch.cat([ones, survival[:, :-1]], dim=-1)    # S(s'-1), S(0)=1
    cif = torch.cumsum(hazards * prev_survival.unsqueeze(-1), dim=1)
    return survival, cif


def focal_time_weighted_nll_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    use_focal: bool = True,
    use_time_weight: bool = True,
    focal_gamma: float = 2.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Focal-weighted and time-weighted multi-event negative log-likelihood (Eq. in Section 2.3).

    Args:
        y_pred: Predicted cause-specific hazards (B, pred_time, n_events).
        y_true: Discrete target tensor (B, pred_time), where -1 = masked/beyond observation,
            0 = no event at step s, and 1..E = event e at step s.
        use_focal: Whether to apply focal adjustment factor (1 - p_{b,s})^gamma.
        use_time_weight: Whether to apply linear time weighting w_s = 1 + (s - 1)/(w - 1).
        focal_gamma: Focusing parameter for focal weighting (default 2.0).
        eps: Numerical clamping constant.
    """
    y_pred = torch.clamp(y_pred, min=eps, max=1.0 - eps)
    h_sum = torch.clamp(y_pred.sum(dim=-1), max=1.0 - eps)
    survive_prob = torch.clamp(1.0 - h_sum, min=eps)

    valid_mask = (y_true != -1)
    event_mask = (y_true > 0) & valid_mask
    no_event_mask = (y_true == 0) & valid_mask

    event_indices = (y_true - 1).clamp(min=0).long()
    event_hazards = y_pred.gather(-1, event_indices.unsqueeze(-1)).squeeze(-1)

    p_obs = torch.where(event_mask, event_hazards, survive_prob)
    raw_nll = -torch.log(p_obs + eps)

    weights = torch.ones_like(raw_nll)
    if use_focal:
        focal_factor = (1.0 - p_obs).pow(focal_gamma)
        weights = weights * focal_factor

    if use_time_weight:
        pred_time = y_pred.size(1)
        if pred_time > 1:
            s_idx = torch.arange(pred_time, device=y_pred.device, dtype=y_pred.dtype)
            w_s = 1.0 + s_idx / float(pred_time - 1)
            weights = weights * w_s.unsqueeze(0)

    masked_loss = raw_nll * weights * valid_mask.float()
    return masked_loss.sum() / (valid_mask.sum().float() + eps)


def pairwise_ranking_cindex_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    sigma: float = 0.1,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Pairwise ranking-based C-index loss over permissible pairs at each step s and event e.

    For each event e and horizon step s, a pair (i, j) is permissible if subject i
    experiences event e at some step t_i <= s while subject j remains observed and
    event-free through at least t_i (i.e., j's event/censoring occurs strictly after t_i).
    The loss penalizes F_e(s | X_i) <= F_e(s | X_j) via log(1 + exp(-(F_i - F_j)/sigma)).
    """
    _, cif = compute_survival_and_cif(y_pred, eps=eps)  # (B, w, E)
    batch_size, pred_time, n_events = cif.shape

    # Determine each subject's observed horizon inside the prediction window:
    # last_valid_step[b] = largest step index where y_true[b, s] != -1 (-1 if none)
    valid = (y_true != -1)
    steps = torch.arange(pred_time, device=y_pred.device).unsqueeze(0).expand(batch_size, -1)
    valid_steps = torch.where(valid, steps, torch.full_like(steps, -1))
    last_valid_step = valid_steps.max(dim=1).values  # (B,)

    total_loss = torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)
    total_pairs = 0

    for e_idx in range(n_events):
        e_code = e_idx + 1
        event_e_mask = (y_true == e_code)  # (B, w)
        has_event_e = event_e_mask.any(dim=1)  # (B,)
        if not has_event_e.any():
            continue

        # Step where event e occurred (since at most one event occurs per window)
        event_step = torch.where(
            has_event_e,
            event_e_mask.float().argmax(dim=1),
            torch.full((batch_size,), pred_time, device=y_pred.device, dtype=torch.long),
        )  # (B,)

        for s in range(pred_time):
            # Subject i experienced event e at step <= s
            i_mask = has_event_e & (event_step <= s)
            if not i_mask.any():
                continue

            # Permissible pair (i, j): i had event e at t_i <= s, and j was still
            # validly observed at step t_i with no event at or before t_i
            # (equivalently: j's last_valid_step > t_i, or last_valid_step == t_i and j had no event at t_i).
            t_i = event_step.unsqueeze(1)  # (B, 1)
            j_last = last_valid_step.unsqueeze(0)  # (1, B)
            j_had_any_event_by_ti = torch.zeros((batch_size, batch_size), dtype=torch.bool, device=y_pred.device)
            # Check if j had any event <= t_i
            any_event = (y_true > 0)
            j_has_event = any_event.any(dim=1)
            j_event_step = torch.where(
                j_has_event,
                any_event.float().argmax(dim=1),
                torch.full((batch_size,), pred_time, device=y_pred.device, dtype=torch.long),
            )
            j_had_any_event_by_ti = (j_has_event.unsqueeze(0)) & (j_event_step.unsqueeze(0) <= t_i)

            permissible = (
                i_mask.unsqueeze(1)
                & (j_last > t_i)
                & (~j_had_any_event_by_ti)
            )
            n_pairs = int(permissible.sum().item())
            if n_pairs == 0:
                continue

            pred_s = cif[:, s, e_idx]  # (B,)
            diff = (pred_s.unsqueeze(1) - pred_s.unsqueeze(0)) / sigma
            pair_losses = torch.nn.functional.softplus(-diff)  # log(1 + exp(-diff))
            total_loss = total_loss + pair_losses[permissible].sum()
            total_pairs += n_pairs

    if total_pairs == 0:
        return torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)
    return total_loss / float(total_pairs)


def l2_regularization(model: nn.Module) -> torch.Tensor:
    """Compute sum of squared L2 norms of trainable parameters."""
    device = next(model.parameters()).device
    l2 = torch.tensor(0.0, device=device)
    for p in model.parameters():
        if p.requires_grad:
            l2 = l2 + torch.sum(p ** 2)
    return l2


class CompositeSurvivalLoss(nn.Module):
    """Composite survival loss from Section 2.3:

    L = alpha * L_NLL + (1 - alpha) * L_C-index + lambda * sum(||p||_2^2)
    """

    def __init__(
        self,
        alpha: float = 0.5,
        l2_lambda: float = 1.2548796315e-4,
        use_composite: bool = True,
        focal_gamma: float = 2.0,
        ranking_sigma: float = 0.1,
    ):
        super().__init__()
        self.alpha = alpha
        self.l2_lambda = l2_lambda
        self.use_composite = use_composite
        self.focal_gamma = focal_gamma
        self.ranking_sigma = ranking_sigma

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, model: nn.Module = None):
        if self.use_composite:
            nll = focal_time_weighted_nll_loss(
                y_pred, y_true, use_focal=True, use_time_weight=True, focal_gamma=self.focal_gamma
            )
            rank = pairwise_ranking_cindex_loss(y_pred, y_true, sigma=self.ranking_sigma)
            core = self.alpha * nll + (1.0 - self.alpha) * rank
        else:
            nll = focal_time_weighted_nll_loss(
                y_pred, y_true, use_focal=False, use_time_weight=False
            )
            rank = torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)
            core = nll

        l2 = torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)
        if self.l2_lambda > 0 and model is not None:
            l2 = self.l2_lambda * l2_regularization(model)

        total = core + l2
        return total, {
            'total': float(total.item()),
            'nll': float(nll.item()),
            'ranking': float(rank.item()),
            'l2': float(l2.item()),
        }
