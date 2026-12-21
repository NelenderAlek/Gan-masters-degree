from __future__ import annotations
import math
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


def cleanup_cuda(*objs, empty_cache: bool = True, ipc_collect: bool = True):
    """Move models to the CPU and free unused GPU memory before the next run"""
    for obj in objs:
        try:
            if isinstance(obj, torch.nn.Module):
                obj.to("cpu")
        except Exception:
            pass

    gc.collect()

    if torch.cuda.is_available() and empty_cache:
        torch.cuda.empty_cache()
        if ipc_collect:
            torch.cuda.ipc_collect()


class WindowDataset1D(Dataset):
    """Make training examples from one series by moving the window one step at a time"""

    def __init__(self, series: np.ndarray, lookback: int, horizon: int):
        s = np.asarray(series, dtype=np.float32).reshape(-1)
        self.s = s
        self.L = int(lookback)
        self.H = int(horizon)
        self.n = len(s) - self.L - self.H + 1
        if self.n <= 0:
            raise ValueError("Series too short for given lookback/horizon")

    def __len__(self):
        """Count only windows that have enough data for the full forecast"""
        return self.n

    def __getitem__(self, idx: int):
        """Take L months as input and the next H months as the target"""
        # Split one window into past and future
        cond = self.s[idx : idx + self.L]
        targ = self.s[idx + self.L : idx + self.L + self.H]
        return torch.from_numpy(cond).unsqueeze(-1), torch.from_numpy(targ).unsqueeze(-1)


class DirectMultiStepGenerator(nn.Module):
    """
    This is the generator I use for the main forecasts
    One LSTM reads the history and two linear layers give the whole forecast
    """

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

    def forward(self, cond: torch.Tensor, z: torch.Tensor | None = None,
                target: torch.Tensor | None = None, tf: float = 0.0) -> torch.Tensor:
        """
        Predict all H values from the same history so an error in the first month
        does not become an input for the second month
        """
        # Use the last LSTM state to predict all months at once
        _, (h_n, _) = self.enc(cond)
        h = h_n[-1]
        if self.noise_dim > 0:
            if z is None:
                z = torch.randn(h.size(0), self.noise_dim, device=h.device, dtype=h.dtype)
            h = torch.cat([h, z], dim=-1)
        y = self.head(h).view(cond.size(0), self.H, 1)
        return y


class Seq2SeqGenerator(nn.Module):
    """
    I use this version to try predicting one month at a time
    One LSTM reads the history and another one predicts the next values
    """

    def __init__(self, horizon: int, hidden: int = 64, num_layers: int = 1,
                 dropout: float = 0.0, noise_dim: int = 0):
        super().__init__()
        self.H = int(horizon)
        self.noise_dim = int(noise_dim)
        self.enc = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dec = nn.LSTM(input_size=1 + self.noise_dim, hidden_size=hidden,
                           num_layers=num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.out = nn.Linear(hidden, 1)

    def forward(self, cond: torch.Tensor, z: torch.Tensor | None = None,
                target: torch.Tensor | None = None, tf: float = 0.0) -> torch.Tensor:
        """
        Pass each prediction to the next step
        During training tf is the chance of using the actual value instead
        """
        B = cond.size(0)
        _, (h_n, c_n) = self.enc(cond)
        dec_state = (h_n, c_n)
        # Start with the last known value
        prev = cond[:, -1, :]
        if self.noise_dim > 0 and z is None:
            z = torch.randn(B, self.noise_dim, device=cond.device, dtype=cond.dtype)

        outs = []
        for t in range(self.H):
            step_in = prev if self.noise_dim == 0 else torch.cat([prev, z], dim=-1)
            o, dec_state = self.dec(step_in.unsqueeze(1), dec_state)
            y = self.out(o.squeeze(1))
            outs.append(y)
            # Sometimes use the real value for the next step during training
            if (target is not None) and (tf > 0.0) and (random.random() < tf):
                prev = target[:, t, :]
            else:
                prev = y
        return torch.stack(outs, dim=1)


class CNNDiscriminator1D(nn.Module):
    """Learn to tell if the next months are real or predicted by the generator"""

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
        """Join the two parts so the CNN can also check how the forecast starts"""
        # The discriminator sees the past and future together
        x = torch.cat([cond, future], dim=1)
        return self.forward_seq(x, return_features)

    def forward_seq(self, x: torch.Tensor, return_features: bool = False):
        """
        Score the whole series after joining the history and future
        I also need the hidden layer values when I compare real and predicted patterns
        """
        x = x.transpose(1, 2)

        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.drop(x)

        feat_flat = x.flatten(1)
        h = self.act(self.fc1(feat_flat))
        out = self.sigmoid(self.fc2(h))

        if return_features:
            return out, h
        return out


class MultiViewDiscriminator(nn.Module):
    """
    A small error each month can become a big error after a year
    Here I can use a separate CNN for monthly changes, yearly sums and the full path
    """

    VIEWS = ("dlog", "yoy", "level")

    def __init__(self, lookback: int, horizon: int, views: tuple[str, ...], n_filters: int = 64,
                 kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        bad = [v for v in views if v not in self.VIEWS]
        if bad or not views or len(set(views)) != len(views):
            raise ValueError(f"d_views must be distinct names from {self.VIEWS}, got {views}")
        self.views = tuple(views)
        self.L = int(lookback)
        lengths = {"dlog": lookback + horizon, "yoy": lookback + horizon - 11, "level": lookback + horizon}
        self.subs = nn.ModuleList([CNNDiscriminator1D(lookback=lengths[v], horizon=0, n_filters=n_filters,
                                                      kernel_size=kernel_size, dropout=dropout) for v in self.views])

    def _view(self, x: torch.Tensor, v: str) -> torch.Tensor:
        """Prepare the same series in the form needed by each CNN"""
        if v == "dlog":
            return x
        c = torch.cumsum(x, dim=1)
        if v == "yoy":
            # Sum the last 12 monthly changes for each month
            c0 = torch.cat([torch.zeros_like(c[:, :1]), c], dim=1)
            return (c0[:, 12:] - c0[:, :-12]) / math.sqrt(12.0)
        # Set the last known month to zero
        return (c - c[:, self.L - 1:self.L]) / math.sqrt(12.0)

    def forward(self, cond: torch.Tensor, future: torch.Tensor, return_features: bool = False):
        """Collect the scores from all the CNNs so each one counts in the loss"""
        x = torch.cat([cond, future], dim=1)
        outs, feats = [], []
        for v, d in zip(self.views, self.subs):
            r = d.forward_seq(self._view(x, v), return_features)
            if return_features:
                outs.append(r[0]); feats.append(r[1])
            else:
                outs.append(r)
        out = torch.cat(outs, dim=1)
        if return_features:
            return out, torch.cat(feats, dim=1)
        return out


@dataclass
class GANConfig:
    """Keep the model and training settings together so I can repeat a run"""

    lookback: int
    horizon: int
    batch_size: int = 128

    warmup_epochs: int = 200
    gan_epochs: int = 800
    d_steps: int = 1

    lr_g: float = 1e-3
    lr_d: float = 1e-3
    betas: tuple[float, float] = (0.5, 0.999)

    generator: str = "direct"
    teacher_forcing: float = 0.5
    hidden_g: int = 64
    num_layers_g: int = 1
    dropout_g: float = 0.0
    noise_dim: int = 0

    n_filters_d: int = 64
    kernel_size_d: int = 5
    dropout_d: float = 0.1
    d_views: tuple[str, ...] = ("dlog",)

    gen_sup_loss: str = "rmse"
    gen_sup_eps: float = 1e-6

    use_weighted_sup: bool = True
    sup_weight_type: str = "linear"
    sup_weight_alpha: float = 0.02

    lambda_sup: float = 10.0
    lambda_adv: float = 1.0

    lambda_ms: float = 0.0


    use_gradient_penalty: bool = False
    lambda_gp: float = 10.0

    label_smoothing: float = 0.0
    instance_noise_std: float = 0.0
    instance_noise_anneal: bool = True

    use_variance_loss: bool = False
    variance_mode: str = "per_step"
    lambda_var: float = 1.0

    use_feature_matching: bool = False
    lambda_feat: float = 1.0

    use_temporal_consistency: bool = False
    lambda_temp: float = 1.0

    use_jump_penalty: bool = True
    lambda_jump: float = 1.0
    jump_tol: float = 3.0
    jump_tol_relative: bool = True
    jump_power: int = 2

    use_cumulative_loss: bool = False
    lambda_cum: float = 1.0

    ema_epochs: float = 0.0

    seed: int = 42
    device: str | None = None
    show_progress: bool = True

    cleanup_training: bool = True
    keep_models_on_gpu: bool = True

    log_every: int = 0

    save_best_warmup: bool = False
    save_best_gan: bool = False
    best_min_delta: float = 0.0
    restore_best_warmup: bool = False
    restore_best_gan: bool = True

    best_gan_metric: str = "sup"

    val_split: float = 0.0

    snapshot_every: int = 0

    ckpt_dir: str = "checkpoints"
    ckpt_name_warmup: str = "best_warmup.pt"
    ckpt_name_gan: str = "best_gan.pt"


class TimeSeriesGAN:
    """Train the two networks together and use the generator for forecasts"""

    def __init__(self, cfg: GANConfig):
        self.cfg = cfg
        self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.G: nn.Module | None = None
        self.D: nn.Module | None = None
        self._is_fit = False

        self._bce = nn.BCELoss(reduction="mean")

        self._gan_snapshots: list = []

        self._sup_w: torch.Tensor | None = None

        self._best_warmup: dict | None = None
        self._best_gan: dict | None = None


    def _set_seeds(self):
        """Start from the same random seed when I repeat an experiment"""
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        random.seed(self.cfg.seed)

    def _build_models(self):
        """Create a new generator and discriminator for each run so old weights are gone"""
        gen = self.cfg.generator.lower().strip()
        if gen == "seq2seq":
            self.G = Seq2SeqGenerator(
                horizon=self.cfg.horizon,
                hidden=self.cfg.hidden_g,
                num_layers=self.cfg.num_layers_g,
                dropout=self.cfg.dropout_g,
                noise_dim=self.cfg.noise_dim,
            ).to(self.device)
        elif gen == "direct":
            self.G = DirectMultiStepGenerator(
                horizon=self.cfg.horizon,
                hidden=self.cfg.hidden_g,
                num_layers=self.cfg.num_layers_g,
                dropout=self.cfg.dropout_g,
                noise_dim=self.cfg.noise_dim,
            ).to(self.device)
        else:
            raise ValueError("cfg.generator must be 'direct' or 'seq2seq'")

        views = tuple(self.cfg.d_views)
        if views == ("dlog",):
            self.D = CNNDiscriminator1D(
                lookback=self.cfg.lookback,
                horizon=self.cfg.horizon,
                n_filters=self.cfg.n_filters_d,
                kernel_size=self.cfg.kernel_size_d,
                dropout=self.cfg.dropout_d,
            ).to(self.device)
        else:
            self.D = MultiViewDiscriminator(
                lookback=self.cfg.lookback,
                horizon=self.cfg.horizon,
                views=views,
                n_filters=self.cfg.n_filters_d,
                kernel_size=self.cfg.kernel_size_d,
                dropout=self.cfg.dropout_d,
            ).to(self.device)

    def _get_sup_weights(self, H: int, device: torch.device) -> torch.Tensor:
        """Give more weight to errors in later months and reuse the weights for each batch"""
        if self._sup_w is not None and self._sup_w.shape[1] == H and self._sup_w.device == device:
            return self._sup_w

        h = torch.arange(1, H + 1, device=device, dtype=torch.float32)
        t = self.cfg.sup_weight_type.lower().strip()

        if t == "linear":
            w = h
        elif t == "quadratic":
            w = h ** 2
        elif t == "exp":
            w = torch.exp(float(self.cfg.sup_weight_alpha) * h)
        else:
            raise ValueError("sup_weight_type must be one of: linear | quadratic | exp")

        # Keep the average weight equal to one
        w = w / (w.mean() + 1e-8)
        self._sup_w = w.view(1, H, 1)
        return self._sup_w

    def _reduce_weighted(self, e: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Average the errors over all examples and months using the weight of each month"""
        B = e.shape[0]
        denom = (torch.sum(w) * B) + 1e-8
        return torch.sum(w * e) / denom

    def _sup_loss(self, yhat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Measure how far the forecast is from the actual values
        I use this part of the loss even when the discriminator is off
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

        raise ValueError("gen_sup_loss must be one of: rmse | mse | mae | mape | smape | mspe")

    @staticmethod
    def _cumulative_loss(yhat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Add up the errors up to each month to catch a forecast that keeps drifting away
        Divide the squared error by the number of months so far
        """
        # Small errors in the same direction add up over time
        c = torch.cumsum((yhat - y).squeeze(-1), dim=1)
        h = torch.arange(1, c.shape[1] + 1, device=c.device, dtype=c.dtype)
        return torch.sqrt(torch.mean(c ** 2 / h) + 1e-8)

    def _variance_loss(self, yhat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Check if the forecasts vary as much as the real data
        I can compare each month separately or use all values together
        """
        mode = self.cfg.variance_mode.lower().strip()
        eps = 1e-8
        if mode == "per_step":
            # Compare the spread across examples for each month separately
            var_y = torch.var(y.squeeze(-1), dim=0, unbiased=False)
            var_yhat = torch.var(yhat.squeeze(-1), dim=0, unbiased=False)
            return torch.mean((var_y - var_yhat) ** 2)
        if mode == "global":
            var_y = torch.var(y.view(-1), unbiased=False)
            var_yhat = torch.var(yhat.view(-1), unbiased=False)
            return (var_y - var_yhat) ** 2
        raise ValueError("variance_mode must be 'per_step' or 'global'")


    def _paired_generator_outputs(self, cond, z1, z2):
        """Run the generator twice on the same history to see what changes when I change z"""
        # Use the same dropout mask both times so only the noise changes
        cpu_state = torch.get_rng_state()
        devices = [cond.device.index] if cond.is_cuda else []
        cuda_state = torch.cuda.get_rng_state(cond.device) if cond.is_cuda else None
        first = self.G(cond, z1)
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, cond.device)
            second = self.G(cond, z2)
        return first, second

    def _sample_z(self, B: int, generator: torch.Generator | None = None) -> torch.Tensor | None:
        """
        Make one random vector per example for the generator
        For the main forecast noise_dim is zero, so I skip this step
        """
        if self.cfg.noise_dim <= 0:
            return None
        return torch.randn(B, self.cfg.noise_dim, device=self.device, generator=generator)

    @staticmethod
    def _add_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Add a little noise to real and predicted values to make them harder to tell apart"""
        if sigma <= 0.0:
            return x
        return x + sigma * torch.randn_like(x)

    def _gradient_penalty(self, cond: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """Keep the gradient norm close to 1 near real examples"""
        # Check how much the discriminator reacts to small changes in real data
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
        """Compare the hidden layer values for real data and forecasts"""
        _, feat_real = D(cond, real, return_features=True)
        _, feat_fake = D(cond, fake, return_features=True)
        return torch.mean((feat_real - feat_fake) ** 2)

    @staticmethod
    def _temporal_consistency_loss(fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """Check if the forecast goes up and down by the right amount at each step"""
        # Compare changes from one month to the next
        df = fake[:, 1:, :] - fake[:, :-1, :]
        dr = real[:, 1:, :] - real[:, :-1, :]
        return torch.mean((df - dr) ** 2)

    def _jump_penalty(self, fake: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Compare the first prediction with the last known value
        Only the part of the jump above the limit adds to the loss
        """
        if not self.cfg.use_jump_penalty:
            return fake.new_tensor(0.0)
        last_cond = cond[:, -1, 0]
        jump = torch.abs(fake[:, 0, 0] - last_cond)
        tol = float(self.cfg.jump_tol)
        if self.cfg.jump_tol_relative:
            # Allow a bigger jump if the past values change a lot
            tol = tol * cond[:, :, 0].std(dim=1).clamp(min=1e-6)
        excess = torch.relu(jump - tol)
        if int(self.cfg.jump_power) == 1:
            return torch.mean(excess)
        return torch.mean(excess ** 2)

    def _progress_line(self, start_time: float, completed: int, total: int, stage: str, stage_ep: int, stage_total: int):
        """Show the current epoch and estimate how much training time is left"""
        elapsed = time.time() - start_time
        pct = 100.0 * completed / max(1, total)
        eta = (elapsed / max(1, completed)) * (total - completed)
        return f"\rProgress: {pct:6.2f}% | {stage} {stage_ep}/{stage_total} | ETA: {eta/60:6.2f} min"


    @torch.no_grad()
    def _eval_sup(self, val_dl) -> float:
        """Check the forecast error on validation data without updating the weights"""
        assert self.G is not None
        self.G.eval()
        # Use the same noise each time to compare epochs
        gen = None
        if self.cfg.noise_dim > 0:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(self.cfg.seed))
        total, nb = 0.0, 0
        for cond, target in val_dl:
            cond   = cond.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)
            total += float(self._sup_loss(self.G(cond, self._sample_z(cond.size(0), gen)), target).detach().cpu())
            nb    += 1
        self.G.train()
        return total / max(1, nb)

    def fit(self, series: np.ndarray | None = None, val_series: np.ndarray | None = None,
            dataset: Dataset | None = None, val_dataset: Dataset | None = None):
        """
        Train the generator on known values first, then take turns training both networks
        For one series I make the windows here. For regional data I pass the windows as a dataset
        """
        self._set_seeds()
        self._gan_snapshots = []

        if self.cfg.restore_best_gan and not self.cfg.save_best_gan:
            self.cfg.save_best_gan = True
            print("[GANConfig] restore_best_gan=True -> enabling save_best_gan automatically")
        if self.cfg.restore_best_warmup and not self.cfg.save_best_warmup:
            self.cfg.save_best_warmup = True
            print("[GANConfig] restore_best_warmup=True -> enabling save_best_warmup automatically")
        if float(self.cfg.ema_epochs) > 0 and (self.cfg.restore_best_gan or self.cfg.restore_best_warmup):
            raise ValueError("ema_epochs>0 is incompatible with restore_best_*: choose one final generator")
        if float(self.cfg.ema_epochs) < 0:
            raise ValueError("ema_epochs must be >= 0")

        if dataset is not None:
            dl = DataLoader(dataset, batch_size=self.cfg.batch_size, shuffle=True, drop_last=True)
            val_dl = None
            if val_dataset is not None:
                val_dl = DataLoader(val_dataset, batch_size=self.cfg.batch_size, shuffle=False, drop_last=False)
        else:
            s = np.asarray(series, dtype=np.float32).reshape(-1)

            if val_series is None and self.cfg.val_split > 0:
                # Leave a gap so training and validation windows do not overlap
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

        if len(dl) == 0:
            raise ValueError(
                f"No training batches: the dataset yields fewer windows than "
                f"batch_size={self.cfg.batch_size} and drop_last=True. "
                f"Reduce batch_size or provide a longer series."
            )

        self._build_models()
        assert self.G is not None and self.D is not None

        opt_g = torch.optim.Adam(self.G.parameters(), lr=self.cfg.lr_g, betas=self.cfg.betas)
        opt_d = torch.optim.Adam(self.D.parameters(), lr=self.cfg.lr_d, betas=self.cfg.betas)

        total_epochs = int(self.cfg.warmup_epochs) + int(self.cfg.gan_epochs)
        start_time = time.time()

        # First train the generator alone
        for ep in range(1, int(self.cfg.warmup_epochs) + 1):
            self.G.train()

            sum_sup = 0.0
            nb = 0

            for cond, target in dl:
                cond = cond.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)

                fake = self.G(cond, self._sample_z(cond.size(0)),
                              target=target, tf=self.cfg.teacher_forcing)
                sup = self._sup_loss(fake, target)
                loss = sup

                if self.cfg.use_variance_loss and float(self.cfg.lambda_var) > 0:
                    loss = loss + float(self.cfg.lambda_var) * self._variance_loss(fake, target)

                if self.cfg.use_jump_penalty and self.cfg.lambda_jump > 0:
                    loss = loss + float(self.cfg.lambda_jump) * self._jump_penalty(fake, cond)

                if self.cfg.use_cumulative_loss and float(self.cfg.lambda_cum) > 0:
                    loss = loss + float(self.cfg.lambda_cum) * self._cumulative_loss(fake, target)

                opt_g.zero_grad(set_to_none=True)
                loss.backward()
                opt_g.step()

                # Use only the forecast error to choose the best epoch
                sum_sup += float(sup.detach().cpu())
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

        ema = None
        if float(self.cfg.ema_epochs) > 0 and int(self.cfg.gan_epochs) > 0:
            ema_decay = 1.0 - 1.0 / (float(self.cfg.ema_epochs) * len(dl))
            ema = {k: v.detach().clone() for k, v in self.G.state_dict().items()}
        for ep in range(1, int(self.cfg.gan_epochs) + 1):
            self.G.train()
            self.D.train()

            if float(self.cfg.instance_noise_std) > 0 and self.cfg.instance_noise_anneal:
                noise_sigma = float(self.cfg.instance_noise_std) * max(0.0, 1.0 - ep / float(self.cfg.gan_epochs))
            else:
                noise_sigma = float(self.cfg.instance_noise_std)

            real_label_val = 1.0 - float(self.cfg.label_smoothing)

            sum_d = sum_gsup = sum_gadv = sum_gvar = sum_gtotal = 0.0
            sum_preal = sum_pfake = 0.0
            sum_jump = 0.0
            nb = 0

            for cond, target in dl:
                cond = cond.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)

                # Train the discriminator to tell real data from forecasts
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

                # Now train the generator without giving it future values
                z1 = self._sample_z(cond.size(0))
                paired_noise = self.cfg.noise_dim > 0 and float(self.cfg.lambda_ms) > 0 and z1 is not None
                if paired_noise:
                    z2 = self._sample_z(cond.size(0))
                    fake, fake2 = self._paired_generator_outputs(cond, z1, z2)
                else:
                    fake = self.G(cond, z1)
                p_fake = self.D(cond, self._add_noise(fake, noise_sigma))

                # For the generator, the target is 1 because 1 means real
                g_adv = self._bce(p_fake, torch.ones_like(p_fake))
                g_sup = self._sup_loss(fake, target)

                g_loss = float(self.cfg.lambda_sup) * g_sup + float(self.cfg.lambda_adv) * g_adv

                # Different noise should give different forecasts for the same history
                if paired_noise:
                    out_div = torch.mean(torch.abs(fake - fake2), dim=[1, 2])
                    z_div = torch.mean(torch.abs(z1 - z2), dim=1)
                    ms = torch.mean(out_div / (z_div + 1e-6))
                    g_loss = g_loss - float(self.cfg.lambda_ms) * ms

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

                if self.cfg.use_cumulative_loss and float(self.cfg.lambda_cum) > 0:
                    g_loss = g_loss + float(self.cfg.lambda_cum) * self._cumulative_loss(fake, target)

                opt_g.zero_grad(set_to_none=True)
                g_loss.backward()
                opt_g.step()

                if ema is not None:
                    with torch.no_grad():
                        for k, v in self.G.state_dict().items():
                            if v.dtype.is_floating_point:
                                ema[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                            else:
                                ema[k].copy_(v)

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
                else:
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

            if self.cfg.snapshot_every > 0 and ep % self.cfg.snapshot_every == 0:
                assert self.G is not None
                self._gan_snapshots.append({
                    "epoch": ep,
                    "G": {k: v.detach().cpu().clone() for k, v in self.G.state_dict().items()},
                })

        if self.cfg.show_progress:
            print("\nTraining completed.")

        if ema is not None:
            self.G.load_state_dict(ema)

        if self.cfg.restore_best_gan and self._best_gan is not None:
            assert self.G is not None
            self.G.load_state_dict(self._best_gan["G"])
        elif self.cfg.restore_best_warmup and self._best_warmup is not None:
            assert self.G is not None
            self.G.load_state_dict(self._best_warmup["G"])

        self._is_fit = True

        if self.cfg.cleanup_training:
            cleanup_cuda(opt_g, opt_d, dl)

        if not self.cfg.keep_models_on_gpu:
            if self.G is not None:
                self.G.to("cpu")
            if self.D is not None:
                self.D.to("cpu")
            cleanup_cuda()

        return self


    def apply_best_warmup(self) -> dict:
        """Load the best generator from before GAN training so I can compare the forecasts"""
        if self._best_warmup is None:
            raise RuntimeError("No best warmup snapshot found. Set cfg.save_best_warmup=True and train first")
        assert self.G is not None
        self.G.load_state_dict(self._best_warmup["G"])
        return {"epoch": int(self._best_warmup["epoch"]), "score": float(self._best_warmup["score"])}

    def apply_best_gan(self) -> dict:
        """Use the generator from the GAN epoch with the best score"""
        if self._best_gan is None:
            raise RuntimeError("No best GAN snapshot found. Set cfg.save_best_gan=True and train first")
        assert self.G is not None
        self.G.load_state_dict(self._best_gan["G"])
        return {"epoch": int(self._best_gan["epoch"]), "score": float(self._best_gan["score"])}

    def save_best_warmup(self, path: str | None = None) -> str:
        """Save the best weights from the first stage with the epoch and score for later comparison"""
        if self._best_warmup is None:
            raise RuntimeError("No best warmup snapshot found.")
        os.makedirs(self.cfg.ckpt_dir, exist_ok=True)
        out = path or os.path.join(self.cfg.ckpt_dir, self.cfg.ckpt_name_warmup)
        torch.save({"phase": "warmup", **self._best_warmup}, out)
        return out

    def save_best_gan(self, path: str | None = None) -> str:
        """Save the best generator, epoch and score from the second stage for later use"""
        if self._best_gan is None:
            raise RuntimeError("No best GAN snapshot found")
        os.makedirs(self.cfg.ckpt_dir, exist_ok=True)
        out = path or os.path.join(self.cfg.ckpt_dir, self.cfg.ckpt_name_gan)
        torch.save({"phase": "gan", **self._best_gan}, out)
        return out

    @torch.no_grad()
    def forecast(self, history: np.ndarray, n_samples: int = 1) -> np.ndarray:
        """
        Use the latest history to predict all the next months in one forecast
        The result is on the same scale as the input. I convert it back to levels outside the model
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
            # Average forecasts made with different noise
            draws = [self.G(cond, self._sample_z(1)).view(-1).cpu().numpy() for _ in range(n_samples)]
            yhat = np.stack(draws).mean(0).astype(np.float32)
        return yhat

    @torch.no_grad()
    def forecast_samples(self, history: np.ndarray, n_samples: int = 50) -> np.ndarray:
        """
        Try different noise vectors with the same history and keep all the forecasts
        I use them to see how wide the range is for each month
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
        return np.stack(draws).astype(np.float32)

    def free_gpu(self, delete_models: bool = False):
        """
        Move both networks to the CPU to make room for the next run
        Use delete_models only when I am done with this model
        """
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
