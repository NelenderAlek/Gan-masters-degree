# TimeSeriesGAN

Реализация условной GAN-модели для многошагового прогнозирования временных рядов.
Разработана в рамках магистерской диссертации.

## Описание

Модель обучается в два этапа: сначала только на надзорной потере (warmup), затем подключается дискриминатор (GAN-фаза). Генератор — LSTM, дискриминатор — 1D CNN. Поддерживаются опциональные компоненты функции потерь: feature matching, gradient penalty, variance loss, temporal consistency, jump penalty.

## Структура репозитория

```
├── model.py                  — вся реализация: GANConfig, TimeSeriesGAN, архитектуры G и D
├── loss_com2.ipynb           — сравнение штрафов: 16 комбинаций потерь × 9 типов рядов
├── loss_comparison.ipynb     — сравнение штрафов: 16 комбинаций потерь × 1 ряд
├── o2.ipynb                  — эксперимент на данных CO2, сравнение с SARIMA
├── showable.ipynb            — тестовый файл
├── images_2/                 — графики для презентации
├── my2/                      — графики для презентации
├── charts_h720/              — графики для презентации
├── charts_loss/              — графики для презентации
└── charts_new/               — графики для презентации
```

## Быстрый старт

```python
from model import TimeSeriesGAN, GANConfig
import numpy as np

cfg = GANConfig(lookback=60, horizon=12)
gan = TimeSeriesGAN(cfg)
gan.fit(train_series)
forecast = gan.forecast(history)  # → np.ndarray [horizon]
```

