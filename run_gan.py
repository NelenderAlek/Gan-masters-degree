"""Расчёт GAN для месячных показателей РФ."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import H, L, Sample, Windows, prepare
from model import GANConfig, TimeSeriesGAN

# Порядок в кортеже соответствует сдвигам конца теста на 0, 24, 48, ... месяцев
SELECTED = {
    "retail": ("combo_none",),
    "wage": ("lr1e3", "cap_l3"),
    "cpi": ("lr1e3", "combo_none", "combo_none", "cap128", "combo_exp05"),
    "rail": ("lr1e3",),
    "unemp": ("combo_exp02",),
    "elec": ("cap128",),
    "ipp": ("lr1e3",),
    "manuf": ("combo_none",),
    "constr": ("combo_exp05",),
    "mining": ("combo_exp05",),
}
GRID = {
    "combo_quad": {},
    "combo_linear": dict(sup_weight_type="linear"),
    "combo_none": dict(use_weighted_sup=False),
    "combo_exp02": dict(sup_weight_type="exp", sup_weight_alpha=0.02),
    "combo_exp05": dict(sup_weight_type="exp", sup_weight_alpha=0.05),
    "adv005": dict(lambda_adv=0.05),
    "adv02": dict(lambda_adv=0.2),
    "adv00_sup": dict(lambda_adv=0.0),
    "lin_novar": dict(sup_weight_type="linear", use_variance_loss=False),
    "lin_notemp": dict(sup_weight_type="linear", use_temporal_consistency=False),
    "lin_nojump": dict(sup_weight_type="linear", use_jump_penalty=False),
    "cap128": dict(hidden_g=128),
    "cap_l3": dict(num_layers_g=3, dropout_g=0.2),
    "lr1e3": dict(lr_g=1e-3, lr_d=1e-3),
}
FULL = (100, 150, 20000)
SEARCH = (40, 50, 8000)
SMOKE = (1, 1, 128)
OUT = Path(__file__).resolve().parent / "results"


def config(name, seed, budget=FULL, control=False):
    warmup, gan, _ = budget
    base = GANConfig(
        lookback=L, horizon=H, batch_size=128,
        warmup_epochs=warmup, gan_epochs=gan,
        generator="direct", lr_g=5e-4, lr_d=5e-4,
        hidden_g=64, num_layers_g=2, dropout_g=0.1,
        gen_sup_loss="rmse", use_weighted_sup=True, sup_weight_type="quadratic",
        lambda_sup=10.0, lambda_adv=0.1, noise_dim=0,
        use_temporal_consistency=True, lambda_temp=1.0,
        use_variance_loss=True, lambda_var=0.5, variance_mode="per_step",
        use_jump_penalty=True, lambda_jump=1.0, jump_tol=3.0, jump_tol_relative=True,
        restore_best_gan=False, save_best_gan=False,
        show_progress=False, seed=seed,
    )
    cfg = replace(base, **GRID[name])
    return replace(cfg, lambda_adv=0.0) if control else cfg


def forecast(model, sample: Sample):
    history = sample.changes.loc[:sample.cutoff].to_numpy(dtype=np.float64)
    mean, std = float(history.mean()), float(history.std()) + 1e-6
    forecasts = []
    for origin in sample.origins:
        ctx = sample.changes.loc[:origin].iloc[-L:].to_numpy(dtype=np.float64)
        scaled = ((ctx - mean) / std).astype(np.float32)
        dlog = model.forecast(scaled) * std + mean
        anchor = float(sample.levels.loc[origin])
        # Исходный расчёт возвращает уровни в float32 до усреднения запусков
        levels = anchor * np.exp(np.cumsum(np.asarray(dlog, dtype=np.float64)))
        forecasts.append(levels.astype(np.float32))
    result = np.asarray(forecasts, dtype=np.float64)
    if result.shape != (len(sample.origins), H) or not np.isfinite(result).all():
        raise ValueError("Неполный или нечисловой прогноз")
    return result


def fit_predict(sample, name, seed, budget, control=False):
    ds = Windows(sample.pool, budget[2], seed)
    model = TimeSeriesGAN(config(name, seed, budget, control))
    try:
        model.fit(dataset=ds)
        return forecast(model, sample)
    finally:
        model.free_gpu(delete_models=True)


def tune(sample):
    scores = {}
    for name in GRID:
        values = [sample.mase(fit_predict(sample, name, seed, SEARCH)) for seed in range(3)]
        scores[name] = np.mean(values)
        print(f"{name:15} MASE = {scores[name]:.5f}", flush=True)
    return min(scores, key=lambda name: (scores[name], name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=SELECTED)
    parser.add_argument("--fold", type=int, default=0, help="Сдвиг на 24 месяца за период")
    parser.add_argument("--corpus", choices=["panel", "local", "macro"], default="panel")
    parser.add_argument("--linear", action="store_true", help="Исходная GAN с линейными весами")
    parser.add_argument("--control", action="store_true", help="Контроль с нулевым весом состязательной потери")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tune", action="store_true", help="Только подбор по проверочной выборке")
    modes.add_argument("--smoke", action="store_true", help="Проверка кода на одном пакете за эпоху")
    args = parser.parse_args()
    if args.fold not in range(len(SELECTED[args.series])):
        parser.error("Для этого показателя в работе нет такого периода")
    if args.corpus != "panel" and args.series != "retail":
        parser.error("Варианты local и macro относятся к розничной торговле")
    if args.control and (args.series not in {"retail", "wage", "cpi", "rail", "unemp", "elec", "ipp"}
                         or args.fold or args.corpus != "panel" or args.linear):
        parser.error("Для контроля укажите только показатель из таблицы о состязательной потере")
    if args.tune and (args.linear or args.control or args.corpus == "macro"):
        parser.error("Подбор доступен для основной панели и локальной GAN")
    torch.set_num_threads(2)
    sample = prepare(args.series, args.fold, args.corpus, args.tune)
    print(f"{args.series} | обучение по {sample.cutoff:%Y-%m} | рядов {len(sample.pool)} | "
          f"дат прогноза {len(sample.origins)}", flush=True)
    if args.tune:
        print("Минимум на проверочной выборке —", tune(sample))
        return

    name = SELECTED[args.series][args.fold]
    if args.corpus == "local":
        name = "lin_novar"
    # Четыре контрольные пары рассчитаны при исходных линейных весах
    linear_control = args.control and args.series in {"wage", "cpi", "rail", "unemp"}
    if args.linear or args.corpus == "macro" or linear_control:
        name = "combo_linear"
    if args.smoke:
        fit_predict(sample, name, 0, SMOKE, args.control)
        print("Обе фазы обучения и прогноз проверены. Результаты не сохранялись.")
        return

    tag = f"{args.series}_k{args.fold}_{args.corpus}_{name}"
    if args.control:
        tag += "_control"
    OUT.mkdir(exist_ok=True)
    predictions = []
    for seed in range(5):
        print(f"{tag} | запуск {seed + 1} из 5", flush=True)
        predictions.append(fit_predict(sample, name, seed, FULL, args.control))
    ensemble = np.mean(predictions, axis=0)
    table = pd.DataFrame({
        "origin": sample.origins.repeat(H),
        "step": np.tile(np.arange(1, H + 1), len(sample.origins)),
        "actual": sample.actual.ravel(),
        "forecast": ensemble.ravel(),
        **{f"seed_{i}": p.ravel() for i, p in enumerate(predictions)},
    })
    path = OUT / f"{tag}.csv"
    table.to_csv(path, index=False)
    print(f"MASE за 36 месяцев = {sample.mase(ensemble):.4f}")
    print(path)


if __name__ == "__main__":
    main()
