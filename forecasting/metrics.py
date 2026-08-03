"""Метрики точности прогноза.

MAPE сознательно не используется как основная метрика: месячный прирост ИПЦ
регулярно проходит вблизи нуля, и деление на фактическое значение разносит
ошибку в бесконечность. MASE лишён этой проблемы -- он нормирует ошибку на
ошибку сезонно-наивного прогноза на обучающей выборке, поэтому сравним между
рядами и интерпретируется однозначно: MASE < 1 означает, что модель лучше
сезонно-наивного бенчмарка.
"""

from __future__ import annotations

import numpy as np

__all__ = ["mae", "rmse", "smape", "mase", "coverage"]


def _check(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("empty input")
    return y_true, y_pred


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true, y_pred) -> float:
    """Симметричный MAPE в процентах.

    Устойчивее обычного MAPE, но всё ещё нестабилен около нуля, поэтому
    приводится только справочно.
    """
    y_true, y_pred = _check(y_true, y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom > 0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs(y_true - y_pred)[mask] / denom[mask]) * 100)


def mase(y_true, y_pred, y_train, season_length: int = 12) -> float:
    """Mean Absolute Scaled Error (Hyndman & Koehler, 2006).

    Знаменатель -- средняя абсолютная ошибка сезонно-наивного прогноза
    ``y[t] = y[t - season_length]`` на обучающей выборке. Если ряд короче
    периода сезонности, откатываемся на обычный наивный прогноз (лаг 1).
    """
    y_true, y_pred = _check(y_true, y_pred)
    y_train = np.asarray(y_train, dtype=float)

    lag = season_length if len(y_train) > season_length else 1
    if len(y_train) <= lag:
        raise ValueError(f"обучающая выборка ({len(y_train)}) слишком короткая для лага {lag}")

    scale = float(np.mean(np.abs(y_train[lag:] - y_train[:-lag])))
    if scale == 0:
        raise ValueError("масштаб MASE равен нулю: ряд постоянен")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def coverage(y_true, lower, upper) -> float:
    """Доля фактов, накрытых предиктивным интервалом.

    Для номинального интервала 95% ожидаем значение около 0.95. Систематически
    меньшее покрытие означает, что модель недооценивает неопределённость --
    для прогноза инфляции это важнее точечной ошибки.
    """
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if not (y_true.shape == lower.shape == upper.shape):
        raise ValueError("shape mismatch")
    if y_true.size == 0:
        raise ValueError("empty input")
    return float(np.mean((y_true >= lower) & (y_true <= upper)))
