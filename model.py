# -*- coding: utf-8 -*-
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import random 
import statsmodels.api as sm
import itertools
import gc
from dataclasses import dataclass
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

"""
GAN model for timeseries forcast realization for masters degree work 

Usage:
  cfg = GANConfig(lookback=200, horizon=50, use_weighted_sup=True, sup_weight_type="quadratic", ...)
  gan = TimeSeriesGAN(cfg).fit(train_series_scaled_or_raw)
  pred = gan.forecast(last_lookback_points)
"""




def cleanup_cuda(*objs, empty_cache: bool = True, ipc_collect: bool = True):
    for obj in objs:
        try:
            if isinstance(obj, torch.nn.Module):
                obj.to("cpu")
        except Exception:
            pass

    for obj in objs:
        try:
            del obj
        except Exception:
            pass

    gc.collect()

    if torch.cuda.is_available() and empty_cache:
        torch.cuda.empty_cache()
        if ipc_collect:
            torch.cuda.ipc_collect()



class WindowDataset1D(Dataset):

    def __init__(self, series: np.ndarray, lookback: int, horizon: int):
        s = np.asarray(series, dtype=np.float32).reshape(-1)
        self.s = s
        self.L = int(lookback)
        self.H = int(horizon)
        self.n = len(s) - self.L - self.H + 1
        if self.n <= 0:
            raise ValueError("Series too short for given lookback/horizon")

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        cond = self.s[idx : idx + self.L]
        targ = self.s[idx + self.L : idx + self.L + self.H]
        return torch.from_numpy(cond).unsqueeze(-1), torch.from_numpy(targ).unsqueeze(-1)


# -------------------------
# Models
# -------------------------
class DirectMultiStepGenerator(nn.Module):
    def __init__(self, horizon: int, hidden: int = 64, num_layers: int = 1,
                 dropout: float = 0.0, noise_dim: int = 0):
        super().__init__()
        self.H = int(horizon)
        self.noise_dim = int(noise_dim)

        self.enc = nn.LSTM(
            input_size=1,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden + self.noise_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.H),
        )

    def forward(self, cond: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        _, (h_n, _) = self.enc(cond)
        h = h_n[-1]                      # [B, hidden]
        if self.noise_dim > 0:
            if z is None:
                z = torch.randn(h.size(0), self.noise_dim, device=h.device, dtype=h.dtype)
            h = torch.cat([h, z], dim=-1)  # [B, hidden + noise_dim]
        y = self.head(h).view(cond.size(0), self.H, 1)
        return y


class CNNDiscriminator1D(nn.Module):
    """
    Conditional discriminator:
      D(cond, future) -> prob real in (0,1)
    Optionally returns intermediate features for feature matching
    """
    def __init__(self, lookback: int, horizon: int, n_filters: int = 64, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        self.seq_len = int(lookback + horizon)

        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(1, n_filters, kernel_size=kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size=kernel_size, padding=pad)
        self.act = nn.LeakyReLU(0.01)
        self.drop = nn.Dropout(dropout)

        self.fc1 = nn.Linear(n_filters * self.seq_len, 64)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, cond: torch.Tensor, future: torch.Tensor, return_features: bool = False):
        x = torch.cat([cond, future], dim=1)  # [B, L+H, 1]
        x = x.transpose(1, 2)                # [B, 1, L+H]

        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.drop(x)

        feat_flat = x.flatten(1)
        h = self.act(self.fc1(feat_flat))
        out = self.sigmoid(self.fc2(h))

        if return_features:
            return out, h
        return out


# -------------------------
# Config
# -------------------------
@dataclass
class GANConfig:
    lookback: int
    horizon: int
    batch_size: int = 128

    # training schedule
    warmup_epochs: int = 200
    gan_epochs: int = 800
    d_steps: int = 1

    # optim
    lr_g: float = 1e-3
    lr_d: float = 1e-3
    betas: tuple[float, float] = (0.5, 0.999)

    # architecture
    hidden_g: int = 64
    num_layers_g: int = 1
    dropout_g: float = 0.0
    # noise_dim > 0 enables stochastic generator: G(cond, z), z ~ N(0,I)
    # forecast() returns mean over n_samples; forecast_samples() returns all draws
    noise_dim: int = 0

    n_filters_d: int = 64
    kernel_size_d: int = 5
    dropout_d: float = 0.1

    # supervised loss for generator
    # supported: rmse, mse, mae, mape, smape, mspe
    gen_sup_loss: str = "rmse"
    gen_sup_eps: float = 1e-6  # for percentage losses

    # NEW: weighted supervised loss over horizon steps
    use_weighted_sup: bool = True
    sup_weight_type: str = "linear"   # "linear" | "quadratic" | "exp"
    sup_weight_alpha: float = 0.02    # only for "exp"

    # loss weights
    lambda_sup: float = 10.0
    lambda_adv: float = 1.0


    # DRAGAN gradient penalty on discriminator
    use_gradient_penalty: bool = False
    lambda_gp: float = 10.0

    # discriminator stabilisation
    # one-sided label smoothing: real labels = 1 - label_smoothing (e.g. 0.1 → labels=0.9)
    label_smoothing: float = 0.0
    # instance noise: Gaussian noise added to D inputs (real & fake) to prevent D dominance
    # std of noise at epoch 1; annealed to 0 by end of GAN phase if instance_noise_anneal=True
    instance_noise_std: float = 0.0
    instance_noise_anneal: bool = True

    # optional: variance matching loss (encourages Var(fake) ~ Var(real))
    use_variance_loss: bool = False
    variance_mode: str = "per_step"   # "per_step" | "global"
    lambda_var: float = 0.0

    # optional loss: feature matching (perceptual)
    use_feature_matching: bool = False
    lambda_feat: float = 1.0

    # optional loss: temporal consistency (match first differences inside horizon)
    use_temporal_consistency: bool = False
    lambda_temp: float = 1.0

    # jump penalty on the first predicted step
    use_jump_penalty: bool = True
    lambda_jump: float = 1.0
    jump_tol: float = 3.0
    jump_power: int = 2  # 1 => hinge L1, 2 => hinge L2

    # misc
    seed: int = 42
    device: str | None = None
    show_progress: bool = True

    # cleanup behavior
    cleanup_training: bool = True
    keep_models_on_gpu: bool = True

    # optional logs
    log_every: int = 0   # 0 disables detailed logs

    # best-epoch tracking (separately for warmup and GAN phases)
    save_best_warmup: bool = False
    save_best_gan: bool = False
    best_min_delta: float = 0.0  # minimal improvement to update best
    restore_best_warmup: bool = False
    restore_best_gan: bool = True

    # metric used to select best GAN epoch:
    #   "sup"     — supervised loss only (default, original behaviour)
    #   "sup_adv" — mean of supervised and adversarial losses
    #   "total"   — full training objective (weighted sum of all active losses)
    #   "val"     — supervised loss on validation set (requires val_series or val_split > 0)
    best_gan_metric: str = "sup"

    # if > 0, auto-split the last fraction of train series as validation
    val_split: float = 0.0

    # if > 0, save a G snapshot every N GAN epochs (stored in TimeSeriesGAN._gan_snapshots)
    snapshot_every: int = 0

    # optional: save best checkpoints to disk
    ckpt_dir: str = "checkpoints"
    ckpt_name_warmup: str = "best_warmup.pt"
    ckpt_name_gan: str = "best_gan.pt"


# -------------------------
# Main class
# -------------------------
class TimeSeriesGAN:
    def __init__(self, cfg: GANConfig):
        self.cfg = cfg
        self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.G: nn.Module | None = None
        self.D: nn.Module | None = None
        self._is_fit = False

        self._bce = nn.BCELoss(reduction="mean")

        # snapshots of G taken every cfg.snapshot_every GAN epochs
        self._gan_snapshots: list = []  # [{"epoch": int, "G": state_dict}, ...]

        # cache for weights used in weighted supervised loss
        self._sup_w: torch.Tensor | None = None

        # best-epoch snapshots (stored as CPU state_dict copies)
        self._best_warmup: dict | None = None  # {"epoch": int, "score": float, "G": state_dict}
        self._best_gan: dict | None = None     # {"epoch": int, "score": float, "G": state_dict}


    def _set_seeds(self):
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

    def _build_models(self):
        self.G = DirectMultiStepGenerator(
            horizon=self.cfg.horizon,
            hidden=self.cfg.hidden_g,
            num_layers=self.cfg.num_layers_g,
            dropout=self.cfg.dropout_g,
            noise_dim=self.cfg.noise_dim,
        ).to(self.device)

        self.D = CNNDiscriminator1D(
            lookback=self.cfg.lookback,
            horizon=self.cfg.horizon,
            n_filters=self.cfg.n_filters_d,
            kernel_size=self.cfg.kernel_size_d,
            dropout=self.cfg.dropout_d,
        ).to(self.device)

    # -------------------------
    # Weighted supervised loss helpers
    # -------------------------
    def _get_sup_weights(self, H: int, device: torch.device) -> torch.Tensor:
        """
        Returns weights of shape [1,H,1] normalized to mean 
        """
        if self._sup_w is not None and self._sup_w.shape[1] == H and self._sup_w.device == device:
            return self._sup_w

        h = torch.arange(1, H + 1, device=device, dtype=torch.float32)  # [H]
        t = self.cfg.sup_weight_type.lower().strip()

        if t == "linear":
            w = h
        elif t == "quadratic":
            w = h ** 2
        elif t == "exp":
            w = torch.exp(float(self.cfg.sup_weight_alpha) * h)
        else:
            raise ValueError("sup_weight_type must be one of: linear | quadratic | exp")

        w = w / (w.mean() + 1e-8)
        self._sup_w = w.view(1, H, 1)  # [1,H,1]
        return self._sup_w

    def _reduce_weighted(self, e: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        B = e.shape[0]
        denom = (torch.sum(w) * B) + 1e-8
        return torch.sum(w * e) / denom

    # -------------------------
    # Losses
    # -------------------------
    def _sup_loss(self, yhat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Computes supervised loss
        """
        name = self.cfg.gen_sup_loss.lower().strip()
        eps = float(self.cfg.gen_sup_eps)

        H = yhat.shape[1]
        use_w = bool(self.cfg.use_weighted_sup)
        w = self._get_sup_weights(H, yhat.device) if use_w else None

        if name == "mse":
            e = (yhat - y) ** 2
            return self._reduce_weighted(e, w) if use_w else torch.mean(e)

        if name == "rmse":
            e = (yhat - y) ** 2
            mse = self._reduce_weighted(e, w) if use_w else torch.mean(e)
            return torch.sqrt(mse + 1e-8)

        if name == "mae":
            e = torch.abs(yhat - y)
            return self._reduce_weighted(e, w) if use_w else torch.mean(e)

        if name == "mape":
            denom = torch.clamp(torch.abs(y), min=eps)
            e = torch.abs((yhat - y) / denom)
            return self._reduce_weighted(e, w) if use_w else torch.mean(e)

        if name == "smape":
            denom = torch.clamp(torch.abs(y) + torch.abs(yhat), min=eps)
            e = 2.0 * torch.abs(yhat - y) / denom
            return self._reduce_weighted(e, w) if use_w else torch.mean(e)

        if name == "mspe":
            denom = torch.clamp(torch.abs(y), min=eps)
            e = ((yhat - y) / denom) ** 2
            return self._reduce_weighted(e, w) if use_w else torch.mean(e)



    def _variance_loss(self, yhat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Match variance of predictions to variance of targets"""
        mode = self.cfg.variance_mode.lower().strip()
        eps = 1e-8
        if mode == "per_step":
            # var over batch for each step
            # [H]
            var_y = torch.var(y.squeeze(-1), dim=0, unbiased=False)
            var_yhat = torch.var(yhat.squeeze(-1), dim=0, unbiased=False)
            return torch.mean((var_y - var_yhat) ** 2)
        if mode == "global":
            var_y = torch.var(y.view(-1), unbiased=False)
            var_yhat = torch.var(yhat.view(-1), unbiased=False)
            return (var_y - var_yhat) ** 2
        raise ValueError("variance_mode must be 'per_step' or 'global'")


    def _sample_z(self, B: int) -> torch.Tensor | None:
        """Sample latent noise for stochastic generator. Returns None if noise_dim=0
        DIDNT MANAGAE TO MAKE WORK PROPERLY
        """
        if self.cfg.noise_dim <= 0:
            return None
        return torch.randn(B, self.cfg.noise_dim, device=self.device)

    @staticmethod
    def _add_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Add Gaussian instance noise to discriminator input
         DIDNT MANAGAE TO MAKE WORK PROPERLY"""
        if sigma <= 0.0:
            return x
        return x + sigma * torch.randn_like(x)

    def _gradient_penalty(self, cond: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """DRAGAN gradient penalty"""
        B = real.shape[0]
        alpha = torch.rand(B, 1, 1, device=self.device)
        std = real.detach().std(dim=[1, 2], keepdim=True).clamp(min=1e-6)
        x_perturbed = (real.detach() + alpha * std * torch.randn_like(real)).requires_grad_(True)
        p_perturbed = self.D(cond.detach(), x_perturbed)
        grads = torch.autograd.grad(
            outputs=p_perturbed.sum(),
            inputs=x_perturbed,
            create_graph=True,
            retain_graph=True,
        )[0]
        gp = ((grads.norm(2, dim=[1, 2]) - 1) ** 2).mean()
        return gp

    @staticmethod
    def _feature_matching_loss(D: nn.Module, cond: torch.Tensor, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        _, feat_real = D(cond, real, return_features=True)
        _, feat_fake = D(cond, fake, return_features=True)
        return torch.mean((feat_real - feat_fake) ** 2)

    @staticmethod
    def _temporal_consistency_loss(fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        df = fake[:, 1:, :] - fake[:, :-1, :]
        dr = real[:, 1:, :] - real[:, :-1, :]
        return torch.mean((df - dr) ** 2)

    def _jump_penalty(self, fake: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_jump_penalty:
            return fake.new_tensor(0.0)
        last_cond = cond[:, -1, 0]  # [B] — последнее известное значение
        jump = torch.abs(fake[:, 0, 0] - last_cond)
        excess = torch.relu(jump - float(self.cfg.jump_tol))
        if int(self.cfg.jump_power) == 1:
            return torch.mean(excess)
        return torch.mean(excess ** 2)

    # -------------------------
    # Progress formatting
    # -------------------------
    def _progress_line(self, start_time: float, completed: int, total: int, stage: str, stage_ep: int, stage_total: int):
        elapsed = time.time() - start_time
        pct = 100.0 * completed / max(1, total)
        eta = (elapsed / max(1, completed)) * (total - completed)
        return f"\rProgress: {pct:6.2f}% | {stage} {stage_ep}/{stage_total} | ETA: {eta/60:6.2f} min"


    @torch.no_grad()
    def _eval_sup(self, val_dl) -> float:
        """Compute average supervised loss on val_dl (eval mode, no grad)"""
        assert self.G is not None
        self.G.eval()
        total, nb = 0.0, 0
        for cond, target in val_dl:
            cond   = cond.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)
            total += float(self._sup_loss(self.G(cond, self._sample_z(cond.size(0))), target).detach().cpu())
            nb    += 1
        self.G.train()
        return total / max(1, nb)

    def fit(self, series: np.ndarray, val_series: np.ndarray | None = None):
        self._set_seeds()
        self._gan_snapshots = []  # reset on every fit()

        s = np.asarray(series, dtype=np.float32).reshape(-1)

        # auto-split validation from the end of training series
        if val_series is None and self.cfg.val_split > 0:
            split_idx    = int(len(s) * (1.0 - float(self.cfg.val_split)))
            gap          = self.cfg.lookback + self.cfg.horizon
            actual_split = max(split_idx - gap, self.cfg.lookback + self.cfg.horizon)
            val_series   = s[actual_split:]
            s            = s[:actual_split]

        if len(s) < self.cfg.lookback + self.cfg.horizon + 1:
            raise ValueError("Series too short for given lookback/horizon")

        ds = WindowDataset1D(s, lookback=self.cfg.lookback, horizon=self.cfg.horizon)
        dl = DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=True, drop_last=True)

        val_dl = None
        if val_series is not None:
            val_s = np.asarray(val_series, dtype=np.float32).reshape(-1)
            min_len = self.cfg.lookback + self.cfg.horizon + 1
            if len(val_s) >= min_len:
                val_ds = WindowDataset1D(val_s, lookback=self.cfg.lookback, horizon=self.cfg.horizon)
                val_dl = DataLoader(val_ds, batch_size=self.cfg.batch_size, shuffle=False, drop_last=False)

        self._build_models()
        assert self.G is not None and self.D is not None

        opt_g = torch.optim.Adam(self.G.parameters(), lr=self.cfg.lr_g, betas=self.cfg.betas)
        opt_d = torch.optim.Adam(self.D.parameters(), lr=self.cfg.lr_d, betas=self.cfg.betas)

        total_epochs = int(self.cfg.warmup_epochs) + int(self.cfg.gan_epochs)
        start_time = time.time()

        # -----------------
        # Warmup: supervised only
        # -----------------
        for ep in range(1, int(self.cfg.warmup_epochs) + 1):
            self.G.train()

            sum_sup = 0.0
            nb = 0

            for cond, target in dl:
                cond = cond.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)

                fake = self.G(cond, self._sample_z(cond.size(0)))
                loss = self._sup_loss(fake, target)

                if self.cfg.use_variance_loss and float(self.cfg.lambda_var) > 0:
                    loss = loss + float(self.cfg.lambda_var) * self._variance_loss(fake, target)

                if self.cfg.use_jump_penalty and self.cfg.lambda_jump > 0:
                    loss = loss + float(self.cfg.lambda_jump) * self._jump_penalty(fake, cond)

                opt_g.zero_grad(set_to_none=True)
                loss.backward()
                opt_g.step()

                sum_sup += float(loss.detach().cpu())
                nb += 1

            avg_sup     = sum_sup / max(1, nb)
            avg_val_sup = self._eval_sup(val_dl) if val_dl is not None else None

            if self.cfg.save_best_warmup:
                best   = self._best_warmup
                score  = avg_val_sup if avg_val_sup is not None else avg_sup
                if best is None or (score < best["score"] - float(self.cfg.best_min_delta)):
                    assert self.G is not None
                    self._best_warmup = {
                        "epoch": ep,
                        "score": float(score),
                        "G": {k: v.detach().cpu().clone() for k, v in self.G.state_dict().items()},
                    }

            if self.cfg.show_progress:
                print(self._progress_line(start_time, ep, total_epochs, "Warmup", ep, int(self.cfg.warmup_epochs)), end="")

            if self.cfg.log_every and (ep % self.cfg.log_every == 0 or ep == 1 or ep == int(self.cfg.warmup_epochs)):
                val_str = f" | val_sup={avg_val_sup:.4f}" if avg_val_sup is not None else ""
                print(f"\n[Warmup ep {ep:4d}] sup={avg_sup:.4f}{val_str}")

        if self.cfg.show_progress:
            print()

        # -----------------
        # GAN phase
        # -----------------
        for ep in range(1, int(self.cfg.gan_epochs) + 1):
            self.G.train()
            self.D.train()

            # annealed instance noise std for this epoch
            if float(self.cfg.instance_noise_std) > 0 and self.cfg.instance_noise_anneal:
                noise_sigma = float(self.cfg.instance_noise_std) * max(0.0, 1.0 - ep / float(self.cfg.gan_epochs))
            else:
                noise_sigma = float(self.cfg.instance_noise_std)

            # label smoothing: real = 1 - smoothing, fake = 0
            real_label_val = 1.0 - float(self.cfg.label_smoothing)

            sum_d = sum_gsup = sum_gadv = sum_gvar = sum_gtotal = 0.0
            sum_preal = sum_pfake = 0.0
            sum_jump = 0.0
            nb = 0

            for cond, target in dl:
                cond = cond.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)

                # ----- Discriminator steps -----
                for _ in range(int(self.cfg.d_steps)):
                    with torch.no_grad():
                        fake = self.G(cond, self._sample_z(cond.size(0)))

                    p_real = self.D(cond, self._add_noise(target, noise_sigma))
                    p_fake = self.D(cond, self._add_noise(fake.detach(), noise_sigma))

                    real_labels = torch.full_like(p_real, real_label_val)
                    d_loss = self._bce(p_real, real_labels) + self._bce(p_fake, torch.zeros_like(p_fake))

                    if self.cfg.use_gradient_penalty and float(self.cfg.lambda_gp) > 0:
                        gp = self._gradient_penalty(cond, target)
                        d_loss = d_loss + float(self.cfg.lambda_gp) * gp

                    opt_d.zero_grad(set_to_none=True)
                    d_loss.backward()
                    opt_d.step()

                # ----- Generator step -----
                fake = self.G(cond, self._sample_z(cond.size(0)))
                p_fake = self.D(cond, self._add_noise(fake, noise_sigma))

                g_adv = self._bce(p_fake, torch.ones_like(p_fake))
                g_sup = self._sup_loss(fake, target)

                g_loss = float(self.cfg.lambda_sup) * g_sup + float(self.cfg.lambda_adv) * g_adv

                g_var_val = 0.0
                if self.cfg.use_variance_loss and float(self.cfg.lambda_var) > 0:
                    g_var = self._variance_loss(fake, target)
                    g_loss = g_loss + float(self.cfg.lambda_var) * g_var
                    g_var_val = float(g_var.detach().cpu())

                if self.cfg.use_feature_matching:
                    g_feat = self._feature_matching_loss(self.D, cond, target, fake)
                    g_loss = g_loss + float(self.cfg.lambda_feat) * g_feat

                if self.cfg.use_temporal_consistency and self.cfg.horizon >= 2:
                    g_temp = self._temporal_consistency_loss(fake, target)
                    g_loss = g_loss + float(self.cfg.lambda_temp) * g_temp

                jump_loss_val = 0.0
                if self.cfg.use_jump_penalty and self.cfg.lambda_jump > 0:
                    g_jump = self._jump_penalty(fake, cond)
                    g_loss = g_loss + float(self.cfg.lambda_jump) * g_jump
                    jump_loss_val = float(g_jump.detach().cpu())

                opt_g.zero_grad(set_to_none=True)
                g_loss.backward()
                opt_g.step()

                # ---- stats ----
                sum_d += float(d_loss.detach().cpu())
                sum_gsup += float(g_sup.detach().cpu())
                sum_gadv += float(g_adv.detach().cpu())
                sum_gvar += float(g_var_val)
                sum_gtotal += float(g_loss.detach().cpu())
                sum_preal += float(p_real.detach().mean().cpu())
                sum_pfake += float(p_fake.detach().mean().cpu())
                sum_jump += float(jump_loss_val)
                nb += 1

            avg_d      = sum_d      / max(1, nb)
            avg_gsup   = sum_gsup   / max(1, nb)
            avg_gadv   = sum_gadv   / max(1, nb)
            avg_gvar   = sum_gvar   / max(1, nb)
            avg_gtotal = sum_gtotal / max(1, nb)
            avg_preal  = sum_preal  / max(1, nb)
            avg_pfake  = sum_pfake  / max(1, nb)
            avg_jump   = sum_jump   / max(1, nb)
            avg_val_sup = self._eval_sup(val_dl) if val_dl is not None else None

            if self.cfg.save_best_gan:
                best = self._best_gan
                m = self.cfg.best_gan_metric.lower().strip()
                if m == "sup_adv":
                    metric = (avg_gsup + avg_gadv) / 2.0
                elif m == "total":
                    metric = avg_gtotal
                elif m == "val":
                    if avg_val_sup is None:
                        raise ValueError("best_gan_metric='val' requires val_series or cfg.val_split > 0")
                    metric = avg_val_sup
                else:  # "sup" — default
                    metric = avg_gsup
                if best is None or (metric < best["score"] - float(self.cfg.best_min_delta)):
                    assert self.G is not None
                    self._best_gan = {
                        "epoch": ep,
                        "score": metric,
                        "G": {k: v.detach().cpu().clone() for k, v in self.G.state_dict().items()},
                    }

            if self.cfg.show_progress:
                completed = int(self.cfg.warmup_epochs) + ep
                print(self._progress_line(start_time, completed, total_epochs, "GAN", ep, int(self.cfg.gan_epochs)), end="")

            if self.cfg.log_every and (ep % self.cfg.log_every == 0 or ep == 1 or ep == int(self.cfg.gan_epochs)):
                val_str = f" | val_sup={avg_val_sup:.4f}" if avg_val_sup is not None else ""
                print(
                    f"\n[GAN ep {ep:4d}] "
                    f"G_total={avg_gtotal:.4f} | "
                    f"Gsup={avg_gsup:.4f} | "
                    f"Gadv={avg_gadv:.4f} | "
                    f"Gvar={avg_gvar:.4f} | "
                    f"D={avg_d:.4f} | "
                    f"D(real)={avg_preal:.3f} | "
                    f"D(fake)={avg_pfake:.3f} | "
                    f"jump={avg_jump:.4f}"
                    f"{val_str}"
                )

            # periodic G snapshot
            if self.cfg.snapshot_every > 0 and ep % self.cfg.snapshot_every == 0:
                assert self.G is not None
                self._gan_snapshots.append({
                    "epoch": ep,
                    "G": {k: v.detach().cpu().clone() for k, v in self.G.state_dict().items()},
                })

        if self.cfg.show_progress:
            print("\nTraining completed.")

        # restore best snapshots if requested
        if self.cfg.restore_best_gan and self._best_gan is not None:
            assert self.G is not None
            self.G.load_state_dict(self._best_gan["G"])
        elif self.cfg.restore_best_warmup and self._best_warmup is not None:
            assert self.G is not None
            self.G.load_state_dict(self._best_warmup["G"])

        self._is_fit = True

        # cleanup training-only objects
        if self.cfg.cleanup_training:
            cleanup_cuda(opt_g, opt_d, dl, ds)

        # optionally move models off GPU after training
        if not self.cfg.keep_models_on_gpu:
            if self.G is not None:
                self.G.to("cpu")
            if self.D is not None:
                self.D.to("cpu")
            cleanup_cuda()

        return self


    def apply_best_warmup(self) -> dict:
        """Load generator weights from the best warmup epoch (if tracked)"""
        if self._best_warmup is None:
            raise RuntimeError("No best warmup snapshot found. Set cfg.save_best_warmup=True and train first")
        assert self.G is not None
        self.G.load_state_dict(self._best_warmup["G"])
        return {"epoch": int(self._best_warmup["epoch"]), "score": float(self._best_warmup["score"])}

    def apply_best_gan(self) -> dict:
        """Load generator weights from the best GAN epoch (if tracked)"""
        if self._best_gan is None:
            raise RuntimeError("No best GAN snapshot found. Set cfg.save_best_gan=True and train first")
        assert self.G is not None
        self.G.load_state_dict(self._best_gan["G"])
        return {"epoch": int(self._best_gan["epoch"]), "score": float(self._best_gan["score"])}

    def save_best_warmup(self, path: str | None = None) -> str:
        """Save the best warmup generator checkpoint to disk"""
        if self._best_warmup is None:
            raise RuntimeError("No best warmup snapshot found.")
        os.makedirs(self.cfg.ckpt_dir, exist_ok=True)
        out = path or os.path.join(self.cfg.ckpt_dir, self.cfg.ckpt_name_warmup)
        torch.save({"phase": "warmup", **self._best_warmup}, out)
        return out

    def save_best_gan(self, path: str | None = None) -> str:
        """Save the best GAN generator checkpoint to disk"""
        if self._best_gan is None:
            raise RuntimeError("No best GAN snapshot found")
        os.makedirs(self.cfg.ckpt_dir, exist_ok=True)
        out = path or os.path.join(self.cfg.ckpt_dir, self.cfg.ckpt_name_gan)
        torch.save({"phase": "gan", **self._best_gan}, out)
        return out

    @torch.no_grad()
    def forecast(self, history: np.ndarray, n_samples: int = 1) -> np.ndarray:
        """
        history:   last lookback points, shape [lookback]
        n_samples: number of stochastic draws to average (ignored if noise_dim=0)
        returns:   horizon predictions, shape [horizon]
        """
        if not self._is_fit:
            raise RuntimeError("Call .fit(series) before forecasting.")
        assert self.G is not None

        hist = np.asarray(history, dtype=np.float32).reshape(-1)
        if hist.shape[0] != self.cfg.lookback:
            raise ValueError(f"history must have length lookback={self.cfg.lookback}")

        cond = torch.from_numpy(hist).view(1, -1, 1).to(self.device)
        self.G.eval()

        if self.cfg.noise_dim <= 0 or n_samples <= 1:
            yhat = self.G(cond, self._sample_z(1)).view(-1).cpu().numpy().astype(np.float32)
        else:
            draws = [self.G(cond, self._sample_z(1)).view(-1).cpu().numpy() for _ in range(n_samples)]
            yhat = np.stack(draws).mean(0).astype(np.float32)
        return yhat

    @torch.no_grad()
    def forecast_samples(self, history: np.ndarray, n_samples: int = 50) -> np.ndarray:
        """
        DIDNT MANAGE TO MAKE YET
        """
        if not self._is_fit:
            raise RuntimeError("Call .fit(series) before forecasting.")
        assert self.G is not None
        if self.cfg.noise_dim <= 0:
            raise RuntimeError("forecast_samples requires noise_dim > 0 (stochastic generator).")

        hist = np.asarray(history, dtype=np.float32).reshape(-1)
        if hist.shape[0] != self.cfg.lookback:
            raise ValueError(f"history must have length lookback={self.cfg.lookback}")

        cond = torch.from_numpy(hist).view(1, -1, 1).to(self.device)
        self.G.eval()

        draws = [self.G(cond, self._sample_z(1)).view(-1).cpu().numpy() for _ in range(n_samples)]
        return np.stack(draws).astype(np.float32)  # [n_samples, horizon]

    def free_gpu(self, delete_models: bool = False):
        if self.G is not None:
            self.G.to("cpu")
        if self.D is not None:
            self.D.to("cpu")

        if delete_models:
            cleanup_cuda(self.G, self.D)
            self.G = None
            self.D = None
            self._is_fit = False
        else:
            cleanup_cuda()

        return self