"""Rolling-origin валидация.

Единственный корректный способ оценить прогнозную модель на временном ряде.
Обычный train_test_split перемешивает наблюдения и допускает утечку будущего
в обучение -- на временных рядах это даёт завышенную и бессмысленную оценку.

Схема: фиксируем минимальное окно обучения, обучаем модель, прогнозируем на
horizon шагов вперёд, сдвигаем начало координат на step и повторяем. Модель
никогда не видит данных позже момента, из которого прогнозирует.

Окно расширяющееся (expanding) по умолчанию: для макрорядов это разумнее
скользящего, так как каждое дополнительное наблюдение ценно, а структурные
сдвиги мы обсуждаем отдельно, а не лечим забыванием истории.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .metrics import coverage, mae, mase, rmse, smape

__all__ = ["BacktestResult", "FoldResult", "rolling_origin_backtest"]


@dataclass
class FoldResult:
    origin: int
    y_true: list[float]
    y_pred: list[float]
    lower: list[float] | None = None
    upper: list[float] | None = None


@dataclass
class BacktestResult:
    model_name: str
    horizon: int
    n_folds: int
    metrics: dict[str, float]
    folds: list[FoldResult] = field(default_factory=list)
    n_failed: int = 0
    """Фолды, на которых обучение или прогноз бросили исключение."""
    n_nonfinite: int = 0
    """Фолды, где прогноз получился нечисловым (NaN/inf) -- расходимость."""

    @property
    def n_attempted(self) -> int:
        return self.n_folds + self.n_failed + self.n_nonfinite

    @property
    def reliability(self) -> float:
        """Доля фолдов, давших пригодный прогноз.

        Значение меньше единицы -- сигнал, что метрика посчитана по подвыборке
        и модель нестабильна. Метрику в этом случае нельзя сравнивать с
        моделями, отработавшими на всех фолдах, не оговорив разницу.
        """
        total = self.n_attempted
        return self.n_folds / total if total else 0.0


def rolling_origin_backtest(
    model_factory,
    y,
    *,
    horizon: int = 3,
    min_train_size: int = 60,
    step: int = 1,
    season_length: int = 12,
    alpha: float = 0.05,
    model_name: str = "model",
    keep_folds: bool = True,
) -> BacktestResult:
    """Прогоняет модель по расширяющемуся окну.

    ``model_factory`` -- функция без аргументов, возвращающая **новый**
    необученный экземпляр. Именно функция, а не объект: переиспользовать
    обученную модель между фолдами значило бы протащить будущее в прошлое.
    """
    y = np.asarray(y, dtype=float)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if step < 1:
        raise ValueError("step must be >= 1")
    if min_train_size < 2:
        raise ValueError("min_train_size must be >= 2")
    if len(y) < min_train_size + horizon:
        raise ValueError(
            f"ряд слишком короткий: нужно минимум {min_train_size + horizon} "
            f"наблюдений, получено {len(y)}"
        )

    folds: list[FoldResult] = []
    all_true: list[float] = []
    all_pred: list[float] = []
    all_lower: list[float] = []
    all_upper: list[float] = []
    has_intervals = True
    n_failed = 0
    n_nonfinite = 0

    for origin in range(min_train_size, len(y) - horizon + 1, step):
        y_train = y[:origin]
        y_test = y[origin : origin + horizon]

        model = model_factory()
        try:
            model.fit(y_train)
            out = model.predict(horizon)
        except Exception:
            # фолд, на котором обучение упало, исключается из оценки;
            # счётчик не даёт этому пройти незамеченным
            n_failed += 1
            continue

        lower = upper = None
        if hasattr(out, "point"):
            pred = np.asarray(out.point, dtype=float)
            lower = np.asarray(out.lower, dtype=float)
            upper = np.asarray(out.upper, dtype=float)
        else:
            pred = np.asarray(out, dtype=float)
            has_intervals = False

        # Расходящийся оптимизатор не бросает исключение -- он молча возвращает
        # NaN или inf. Без этой проверки одно такое значение превращает итоговую
        # метрику в NaN, и модель выглядит просто "неизмеренной" вместо
        # "нестабильной". Фолд отбрасываем, но считаем отдельно.
        if not np.isfinite(pred).all():
            n_nonfinite += 1
            continue

        all_true.extend(y_test.tolist())
        all_pred.extend(pred.tolist())
        if lower is not None:
            all_lower.extend(lower.tolist())
            all_upper.extend(upper.tolist())

        if keep_folds:
            folds.append(
                FoldResult(
                    origin=int(origin),
                    y_true=y_test.tolist(),
                    y_pred=pred.tolist(),
                    lower=None if lower is None else lower.tolist(),
                    upper=None if upper is None else upper.tolist(),
                )
            )

    if not all_true:
        raise RuntimeError(
            f"ни один фолд не удалось посчитать: {n_failed} упали с ошибкой, "
            f"{n_nonfinite} дали нечисловой прогноз"
        )

    y_true = np.asarray(all_true)
    y_pred = np.asarray(all_pred)

    metrics = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "mase": mase(y_true, y_pred, y[:min_train_size], season_length=season_length),
    }
    if has_intervals and all_lower:
        metrics["coverage"] = coverage(y_true, np.asarray(all_lower), np.asarray(all_upper))
        metrics["nominal_coverage"] = 1 - alpha

    return BacktestResult(
        model_name=model_name,
        horizon=horizon,
        n_folds=len(folds) if keep_folds else len(y_true) // horizon,
        metrics=metrics,
        folds=folds,
        n_failed=n_failed,
        n_nonfinite=n_nonfinite,
    )
