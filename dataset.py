"""Подготовка месячных рядов РФ и случайных окон для обучения GAN."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DATA = Path(__file__).resolve().parent / "data"
L, H, TEST = 60, 36, 60
EXCLUDED = ["Республика Ингушетия", "Чеченская Республика", "Республика Адыгея"]


def read_table(name):
    df = pd.read_csv(DATA / f"{name}.csv", index_col="date", parse_dates=True,
                     float_precision="round_trip")
    if not df.index.equals(pd.date_range(df.index.min(), df.index.max(), freq="MS")):
        raise ValueError(f"{name}: нарушена месячная сетка")
    return df


@dataclass
class Sample:
    levels: pd.Series
    changes: pd.Series
    pool: dict[str, np.ndarray]
    cutoff: pd.Timestamp
    origins: pd.DatetimeIndex
    actual: np.ndarray
    scale: float

    def mase(self, predictions):
        # На проверке у поздних дат известна лишь часть горизонта
        errors = np.abs(predictions[:, :self.actual.shape[1]] - self.actual)
        return float(np.nanmean(errors, axis=0).mean() / self.scale)


def prepare(series, fold=0, corpus="panel", validation=False):
    df = read_table(series)
    end = df.iloc[:, 0].last_valid_index() - pd.DateOffset(months=24 * fold)
    df = df.loc[:end].where(df > 0)
    target = df.iloc[:, 0].dropna()
    if not target.index.equals(pd.date_range(target.index[0], end, freq="MS")):
        raise ValueError("В целевом ряду есть пропуски")
    val_end = target.index[-TEST - 1]
    val_size = 24 if series == "unemp" else 36
    cutoff = val_end - pd.DateOffset(months=val_size) if validation else val_end
    if validation:
        target = target.loc[:val_end]
    changes = np.log(target).diff().dropna()

    # Отбор рядов и нормировка ограничены одной датой для всей панели
    train = df.loc[:cutoff]
    if corpus != "panel":
        train = train.iloc[:, :1]
    elif series == "retail":
        train = train.drop(columns=EXCLUDED)
    transformed = np.log(train).diff()
    if corpus == "macro":
        # Для вспомогательных макрорядов преобразования уже выполнены
        transformed = transformed.join(read_table("retail_macro_train").loc[:cutoff])

    min_len = 120 if series in ("wage", "cpi", "rail") and not validation else L + H
    pool = {}
    for name, values in transformed.items():
        first, last = values.first_valid_index(), values.last_valid_index()
        if first is None:
            continue
        a = values.loc[first:last].to_numpy(dtype=np.float32)
        if len(a) >= min_len and np.isfinite(a).all():
            pool[name] = a
    if target.name not in pool or (not validation and corpus != "local" and len(pool) < 2):
        raise ValueError(f"{series}: недостаточно рядов до {cutoff:%Y-%m}")

    tail = target.loc[cutoff:].index
    origins = tail[:-1] if validation else tail[:-H]
    width = min(H, val_size) if validation else H
    actual = np.stack([target.reindex(pd.date_range(o, periods=width + 1, freq="MS")[1:])
                       .to_numpy(dtype=np.float64) for o in origins])
    ins = target.loc[:cutoff].to_numpy(dtype=np.float64)
    scale = float(np.mean(np.abs(ins[12:] - ins[:-12])))
    if scale <= 0:
        raise ValueError("Нулевой знаменатель MASE")
    return Sample(target, changes, pool, cutoff, origins, actual, scale)


class Windows(Dataset):
    """Каждое допустимое окно из 96 месяцев имеет одинаковую вероятность."""
    def __init__(self, pool, n_windows, seed):
        self.arrays = list(pool.values())
        self.n_windows = n_windows
        self.rng = np.random.default_rng(seed)
        self.counts = np.array([len(a) - L - H + 1 for a in self.arrays])
        self.pick_p = self.counts / self.counts.sum()
        self.stats = [(float(a.mean()), float(a.std()) + 1e-6) for a in self.arrays]

    def __len__(self):
        return self.n_windows

    def __getitem__(self, _):
        k = self.rng.choice(len(self.arrays), p=self.pick_p)
        start = int(self.rng.integers(0, self.counts[k]))
        arr = self.arrays[k][start:start + L + H]
        center, scale = self.stats[k]
        scaled = torch.from_numpy((arr - center) / scale).float().unsqueeze(-1)
        return scaled[:L], scaled[L:]
