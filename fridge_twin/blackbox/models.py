"""The two black-box families (#7) behind one step API, the rollout both training stages and the twin use, and
the loss.

A step takes the previous minute's predicted channels `z_prev` (standardised, 14) and the inputs of the minute
being produced `x` (standardised, 18: valves, separator, context, replayed channels) and returns the change of the
predicted channels and the LHe drawn in that minute (litres, >= 0, exactly 0 when the head says none).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import TwinConfig

N_Z, N_X = 14, 18


class TwinModel(nn.Module):
    def init_state(self, z0: torch.Tensor, x0: torch.Tensor):
        raise NotImplementedError

    def step(self, state, z_prev: torch.Tensor, x: torch.Tensor):
        """-> (state, dz [B, 14], lhe [B])."""
        raise NotImplementedError

    def _heads(self, width: int):
        self.dz_head = nn.Linear(width, N_Z)
        self.lhe_head = nn.Linear(width, 1)
        with torch.no_grad():                     # start near persistence: small changes
            self.dz_head.weight.mul_(0.1)
            self.dz_head.bias.zero_()

    def _out(self, h: torch.Tensor):
        return self.dz_head(h), F.relu(self.lhe_head(h)).squeeze(-1)   # a true zero on idle minutes (#7 review)


class GRUTwin(TwinModel):
    """Recurrent: the hidden state carries the whole episode."""

    def __init__(self, cfg: TwinConfig):
        super().__init__()
        self.layers, self.hidden = cfg.layers, cfg.hidden
        self.encoder = nn.Linear(N_Z + N_X, cfg.layers * cfg.hidden)
        self.gru = nn.GRU(N_Z + N_X, cfg.hidden, num_layers=cfg.layers, batch_first=True,
                          dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        self.drop = nn.Dropout(cfg.dropout)
        self._heads(cfg.hidden)

    def init_state(self, z0, x0):
        h = torch.tanh(self.encoder(torch.cat([z0, x0], -1)))
        return h.view(-1, self.layers, self.hidden).transpose(0, 1).contiguous()

    def step(self, state, z_prev, x):
        out, state = self.gru(torch.cat([z_prev, x], -1).unsqueeze(1), state)
        dz, lhe = self._out(self.drop(out[:, -1]))
        return state, dz, lhe


class TransformerTwin(TwinModel):
    """Causal attention over the last `window` minutes; the window starts as minute 0 repeated."""

    def __init__(self, cfg: TwinConfig):
        super().__init__()
        self.window = cfg.window
        self.embed = nn.Linear(N_Z + N_X, cfg.d_model)
        self.pos = nn.Parameter(torch.zeros(cfg.window, cfg.d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.heads, dim_feedforward=2 * cfg.d_model,
                                           dropout=cfg.dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(cfg.window), persistent=False)
        self._heads(cfg.d_model)

    def init_state(self, z0, x0):
        tok = torch.cat([z0, x0], -1)
        return tok.unsqueeze(1).expand(-1, self.window, -1).contiguous()

    def step(self, state, z_prev, x):
        state = torch.cat([state[:, 1:], torch.cat([z_prev, x], -1).unsqueeze(1)], 1)
        h = self.encoder(self.embed(state) + self.pos, mask=self.mask, is_causal=True)
        dz, lhe = self._out(h[:, -1])
        return state, dz, lhe


def build_model(cfg: TwinConfig) -> TwinModel:
    if cfg.family == "gru":
        return GRUTwin(cfg)
    if cfg.family == "transformer":
        return TransformerTwin(cfg)
    raise ValueError(f"unknown family {cfg.family!r}")


def rollout(model: TwinModel, z0: torch.Tensor, x0: torch.Tensor, x: torch.Tensor, z_teacher: torch.Tensor | None = None,
            lo_z: torch.Tensor | None = None, hi_z: torch.Tensor | None = None,
            bookkeep: tuple[int, float] | None = None, op_draw: torch.Tensor | None = None):
    """Produce minutes 1..H from minute 0 (`z0` [B,14], its inputs `x0` [B,18]) and the inputs `x` [B,H,18] of
    minutes 1..H. Teacher forcing (`z_teacher` [B,H,14], the recorded minutes 1..H) feeds the recorded previous
    minute (NaN → the model's own); otherwise the model's own. Returns z [B,H,14] and lhe [B,H].

    `bookkeep` = (index of the magnet-level input, its scaler std) with `op_draw` [B,H] (the operator's draw per
    minute) applies the environment's magnet bookkeeping inside the rollout: the magnet input of each minute is
    lowered by the twin's cumulative draw minus the operator's over the minutes before it (FillEnv.step)."""
    state = model.init_state(z0, x0)
    z_prev, zs, lhes = z0, [], []
    cum = torch.zeros(x.shape[0], device=x.device)
    for h in range(x.shape[1]):
        xh = x[:, h]
        if bookkeep is not None:
            idx, std = bookkeep
            xh = xh.clone()
            xh[:, idx] = xh[:, idx] - cum / std
        if z_teacher is not None and h > 0:
            t = z_teacher[:, h - 1]
            z_prev = torch.where(torch.isnan(t), z_prev, t)
        state, dz, lhe = model.step(state, z_prev, xh)
        if bookkeep is not None:
            cum = cum + lhe - op_draw[:, h]
        z = z_prev + dz
        if lo_z is not None:
            z = torch.maximum(z, lo_z)
        if hi_z is not None:
            z = torch.minimum(z, hi_z)
        zs.append(z)
        lhes.append(lhe)
        z_prev = z
    return torch.stack(zs, 1), torch.stack(lhes, 1)


def loss(z_pred, z_true, sat_low, sat_high, lhe_pred, lhe_true, lhe_mask, w_lhe: float) -> torch.Tensor:
    """MSE on standardised channels over non-NaN targets, one-sided on saturated readings (beyond the limit costs
    nothing), plus `w_lhe` x the MSE of `lhe_drawn` on minutes with an operator estimate."""
    ok = ~torch.isnan(z_true)
    t = torch.where(ok, z_true, torch.zeros_like(z_true))
    err = z_pred - t
    free = (sat_high & (err >= 0)) | (sat_low & (err <= 0))
    m = (ok & ~free).float()
    term = (err ** 2 * m).sum() / ok.float().sum().clamp_min(1.0)
    lm = lhe_mask & ~torch.isnan(lhe_true)
    lt = torch.where(lm, lhe_true, torch.zeros_like(lhe_true))
    term_lhe = ((lhe_pred - lt) ** 2 * lm.float()).sum() / lm.float().sum().clamp_min(1.0)
    return term + w_lhe * term_lhe
