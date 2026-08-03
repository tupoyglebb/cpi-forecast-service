"""Загрузка демо-данных.

Обработанные CSV лежат в репозитории: воспроизводимость проекта не должна
зависеть от доступности чужого сайта. Скрипты выгрузки приложены, чтобы данные
можно было обновить, но CI и тесты их не используют.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent

__all__ = ["load_cpi_mom", "load_key_rate", "CPI_PATH", "KEY_RATE_PATH"]

CPI_PATH = DATA_DIR / "cpi_mom.csv"
KEY_RATE_PATH = DATA_DIR / "cbr_key_rate_inflation.csv"


def load_cpi_mom(path: Path | str = CPI_PATH) -> pd.Series:
    """Месячный прирост ИПЦ, % к предыдущему месяцу.

    Ожидаемый формат: столбцы ``date`` (ISO, первое число месяца) и ``cpi_mom``.
    Ряд НЕ сезонно сглажен -- сезонность моделируется явно.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"нет файла {path}. Выгрузите месячный ИПЦ с сайта Росстата "
            "и приведите к столбцам date,cpi_mom (см. data/README.md)"
        )
    df = pd.read_csv(path, parse_dates=["date"])
    s = df.set_index("date")["cpi_mom"].astype(float)
    s.index.freq = "MS"
    return s.sort_index()


def load_key_rate(path: Path | str = KEY_RATE_PATH) -> pd.DataFrame:
    """Ключевая ставка ЦБ и инфляция г/г, помесячно.

    Потенциальный экзогенный регрессор. В демо-конфигурации не используется:
    см. раздел "Ограничения" в README.
    """
    df = pd.read_csv(Path(path), parse_dates=["date"])
    return df.set_index("date").sort_index()
