"""Input validation and reversible row / column selection."""

import csv
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "machining.csv"
TARGETS = {"Classification": "inspection", "Regression": "roughness_um", "Clustering": None}
MAX_ROWS, MAX_COLUMNS = 50_000, 150


def read_csv(raw: bytes) -> pd.DataFrame:
    """Reject ambiguous headers and malformed rows before pandas can rename or shift them."""
    if len(raw) > 10 * 1024**2:
        raise ValueError("Use a CSV file up to 10 MiB.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save your CSV as UTF-8 and upload it again.") from exc
    if not text.strip() or "\x00" in text:
        raise ValueError("Choose a nonempty UTF-8 CSV file.")
    try:
        rows = csv.reader(StringIO(text, newline=""), strict=True)
        header = next(rows)
        if not header or any(not s.strip() for s in header):
            raise ValueError("Give every column a name.")
        if len(set(header)) != len(header):
            raise ValueError("Column names must be unique.")
        if len(header) > MAX_COLUMNS:
            raise ValueError(f"Choose no more than {MAX_COLUMNS} columns.")
        count = 0
        for row in rows:
            if not row:
                continue
            count += 1
            if len(row) != len(header):
                raise ValueError(f"CSV line {rows.line_num} has an unexpected number of fields.")
            if count > MAX_ROWS:
                raise ValueError(f"Use at most {MAX_ROWS:,} rows.")
    except csv.Error as exc:
        raise ValueError("Check the CSV delimiters and quotes.") from exc
    frame = pd.read_csv(StringIO(text), low_memory=False, keep_default_na=False, na_values=[""])
    if frame.empty:
        raise ValueError("Include data rows below the header.")
    numbers = frame.select_dtypes(include="number")
    if np.isinf(numbers.to_numpy(dtype=float)).any():
        raise ValueError("Replace infinite numbers with blank cells or finite values.")
    return frame


def example(task: str) -> pd.DataFrame:
    """Never expose the other output as an input, even during exploration."""
    frame = read_csv(EXAMPLE.read_bytes())
    return frame.drop(columns=[v for v in TARGETS.values() if v and v != TARGETS[task]])


def clean(frame, *, drop=(), missing="Impute", deduplicate=False):
    frame = frame.drop(columns=list(drop))
    if missing == "Drop rows":
        frame = frame.dropna(axis=0)
    elif missing == "Drop columns":
        frame = frame.dropna(axis=1)
    elif missing != "Impute":
        raise ValueError("Unknown missing-value policy.")
    if deduplicate:
        frame = frame.drop_duplicates()
    if frame.empty:
        raise ValueError("The cleaning options removed all rows or columns.")
    return frame.reset_index(drop=True)


def describe(frame):
    return pd.DataFrame(
        {
            "Column": frame.columns,
            "Type": frame.dtypes.astype(str).values,
            "Distinct": frame.nunique().values,
            "Missing": frame.isna().sum().values,
            "Missing (%)": (100 * frame.isna().mean()).round(2).values,
        }
    )
