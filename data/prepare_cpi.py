"""Выгрузка Росстата (XLSX) -> data/cpi_mom.csv.

Росстат публикует ИПЦ широкой таблицей: строки -- месяцы, столбцы -- годы,
несколько блоков на листе. Нужен блок "к концу предыдущего месяца" листа 01
(индекс по всем товарам и услугам).

Значения в файле -- индексы вида 100.84, то есть рост на 0.84%. Мы храним
именно прирост в процентных пунктах: 100.84 -> 0.84. Так ряд центрирован
около нуля и напрямую сопоставим с целью ЦБ.

Запуск:
    python data/prepare_cpi.py data/raw/ipc_mes_06-2026.xlsx
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SHEET_TOTAL = "01"  # все товары и услуги
BLOCK_LABEL = "к концу предыдущего месяца"

MONTHS = [
    "январь",
    "февраль",
    "март",
    "апрель",
    "май",
    "июнь",
    "июль",
    "август",
    "сентябрь",
    "октябрь",
    "ноябрь",
    "декабрь",
]


def parse_rosstat_cpi(path: Path, sheet: str = SHEET_TOTAL) -> pd.DataFrame:
    """Разбирает лист Росстата в длинный формат ``date, cpi_mom``."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)

    labels = raw[0].astype(str).str.strip().str.lower()

    block_start = labels[labels == BLOCK_LABEL].index
    if len(block_start) == 0:
        raise ValueError(f"на листе {sheet} не найден блок {BLOCK_LABEL!r}")
    start = int(block_start[0])

    # Строка с годами -- ближайшая над блоком, где все числа похожи на годы.
    # Порог в два значения, а не в десяток: парсер не должен зависеть от того,
    # сколько лет попало в конкретную выгрузку. Значения самих индексов (около
    # 100) в диапазон годов не попадают, поэтому спутать строки нельзя.
    year_row = None
    for i in range(start - 1, -1, -1):
        vals = pd.to_numeric(raw.iloc[i, 1:], errors="coerce").dropna()
        if len(vals) >= 2 and vals.between(1980, 2100).all():
            year_row = i
            break
    if year_row is None:
        raise ValueError("не найдена строка с годами")

    years = pd.to_numeric(raw.iloc[year_row, 1:], errors="coerce")

    records: list[tuple[pd.Timestamp, float]] = []
    for offset, month_name in enumerate(MONTHS, start=1):
        row_idx = start + offset
        label = str(raw.iat[row_idx, 0]).strip().lower()
        if label != month_name:
            raise ValueError(
                f"ожидался месяц {month_name!r} в строке {row_idx}, найдено {label!r}"
            )
        for col, year in years.items():
            if pd.isna(year):
                continue
            value = pd.to_numeric(raw.iat[row_idx, col], errors="coerce")
            if pd.isna(value):
                continue
            records.append(
                (pd.Timestamp(int(year), offset, 1), round(float(value) - 100.0, 4))
            )

    df = pd.DataFrame(records, columns=["date", "cpi_mom"]).sort_values("date")
    return df.reset_index(drop=True)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)

    src = Path(sys.argv[1])
    out = Path(__file__).parent / "cpi_mom.csv"

    df = parse_rosstat_cpi(src)
    df.to_csv(out, index=False, date_format="%Y-%m-%d")

    print(f"{len(df)} наблюдений: {df.date.min():%Y-%m} .. {df.date.max():%Y-%m}")
    print(f"записано в {out}")


if __name__ == "__main__":
    main()
