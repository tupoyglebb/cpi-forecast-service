"""Тесты парсера выгрузки Росстата.

Выгрузка -- широкая таблица, которую ведомство периодически переверстывает.
Молча съехавший на месяц ряд -- худший из возможных исходов: он не падает, не
выглядит подозрительно и портит все выводы. Поэтому парсер проверяет подписи
месяцев, а тесты проверяют, что проверка работает.

Фикстура строит синтетический XLSX той же формы, что и настоящий файл, так что
тесты не требуют наличия выгрузки и проходят в CI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from prepare_cpi import MONTHS, parse_rosstat_cpi  # noqa: E402

YEARS = [2020, 2021, 2022]


def _build_workbook(path: Path, *, month_labels: list[str] | None = None) -> None:
    """Синтетическая выгрузка: та же форма, что у Росстата."""
    labels = month_labels or MONTHS

    wb = Workbook()
    ws = wb.active
    ws.title = "01"

    ws.cell(row=1, column=1, value="Индексы потребительских цен на товары и услуги")
    ws.cell(row=2, column=1, value="К содержанию")

    # строка с годами
    for j, year in enumerate(YEARS, start=2):
        ws.cell(row=4, column=j, value=year)

    ws.cell(row=5, column=1, value="к концу предыдущего месяца")

    for i, label in enumerate(labels):
        ws.cell(row=6 + i, column=1, value=label)
        for j, _year in enumerate(YEARS, start=2):
            # значение вида 100.xx: индекс, а не прирост
            ws.cell(row=6 + i, column=j, value=100.0 + (i + 1) / 100 + (j - 2) / 10)

    # второй блок ниже -- он не должен попасть в результат
    ws.cell(row=6 + len(labels), column=1, value="к декабрю предыдущего года")
    ws.cell(row=7 + len(labels), column=1, value="декабрь")
    for j in range(2, 2 + len(YEARS)):
        ws.cell(row=7 + len(labels), column=j, value=999.0)

    wb.save(path)


@pytest.fixture
def workbook(tmp_path: Path) -> Path:
    path = tmp_path / "ipc.xlsx"
    _build_workbook(path)
    return path


def test_returns_expected_shape(workbook: Path):
    df = parse_rosstat_cpi(workbook)
    assert list(df.columns) == ["date", "cpi_mom"]
    assert len(df) == 12 * len(YEARS)


def test_index_converted_to_increment(workbook: Path):
    """100.84 в файле должно стать 0.84 в результате."""
    df = parse_rosstat_cpi(workbook)
    january_2020 = df[df.date == pd.Timestamp("2020-01-01")].cpi_mom.iloc[0]
    assert january_2020 == pytest.approx(0.01)
    assert df.cpi_mom.abs().max() < 5, "значения должны быть приростами, а не индексами"


def test_sorted_by_date_and_monthly(workbook: Path):
    df = parse_rosstat_cpi(workbook)
    assert df.date.is_monotonic_increasing
    assert df.date.diff().dropna().dt.days.between(28, 31).all()


def test_second_block_not_picked_up(workbook: Path):
    """Блок «к декабрю предыдущего года» лежит ниже и не должен попасть в ряд."""
    df = parse_rosstat_cpi(workbook)
    assert (df.cpi_mom < 100).all()


def test_covers_full_year_range(workbook: Path):
    df = parse_rosstat_cpi(workbook)
    assert df.date.min() == pd.Timestamp("2020-01-01")
    assert df.date.max() == pd.Timestamp("2022-12-01")


def test_reordered_months_are_rejected(tmp_path: Path):
    """Если Росстат переставит месяцы, парсер обязан упасть, а не сдвинуть ряд."""
    shuffled = MONTHS[1:] + MONTHS[:1]
    path = tmp_path / "broken.xlsx"
    _build_workbook(path, month_labels=shuffled)

    with pytest.raises(ValueError, match="ожидался месяц"):
        parse_rosstat_cpi(path)


def test_missing_block_raises(tmp_path: Path):
    wb = Workbook()
    ws = wb.active
    ws.title = "01"
    ws.cell(row=1, column=1, value="что-то другое")
    path = tmp_path / "empty.xlsx"
    wb.save(path)

    with pytest.raises(ValueError, match="не найден блок"):
        parse_rosstat_cpi(path)
