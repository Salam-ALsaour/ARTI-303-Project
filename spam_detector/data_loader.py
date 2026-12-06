"""Step 1 of the workflow: Load.

Reads a file of text messages into a pandas DataFrame with the standard
column names ``label`` and ``message``. Three layouts are understood:

* ``.csv`` with a header row, for example ``label,message`` or the Kaggle
  layout ``v1,v2``;
* ``.tsv`` / ``.txt`` with tab-separated columns, with or without a header.
  The original dataset file is this kind: ``label<TAB>message``, no header;
* ``.txt`` with no tabs at all: one message per line (no labels).

Loading only reads the file. Deciding whether the content is usable is the
job of the Validate step.
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path

import pandas as pd

from spam_detector.exceptions import DataLoadError
from spam_detector.schema import LABEL, LABEL_ALIASES, MESSAGE, MESSAGE_ALIASES

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".csv", ".tsv", ".txt")


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a messages file from disk.

    Args:
        path: Location of a ``.csv``, ``.tsv`` or ``.txt`` file.

    Returns:
        A DataFrame of text. Columns that could be recognised are renamed to
        ``label`` and ``message``; an empty cell becomes a missing value.

    Raises:
        DataLoadError: The file is missing, unreadable, empty or not text.
    """
    path = Path(path)
    if not path.is_file():
        raise DataLoadError(
            f"Data file not found: {path}. Check 'data.raw_path' in the configuration file."
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DataLoadError(f"Could not read '{path.name}': {exc}") from exc
    return parse_messages(data, path.name)


def load_uploaded_file(data: bytes, filename: str, max_mb: float = 5.0) -> pd.DataFrame:
    """Load a file that a user uploaded through the app.

    Args:
        data: The raw bytes of the upload.
        filename: Its name; the extension decides how it is read.
        max_mb: Largest accepted size in megabytes.

    Raises:
        DataLoadError: The file is too large, empty, not text, or not a table.
    """
    size_mb = len(data) / (1024 * 1024)
    if size_mb > max_mb:
        raise DataLoadError(
            f"'{filename}' is {size_mb:.1f} MB. The largest file this app accepts is {max_mb:g} MB."
        )
    return parse_messages(data, filename)


def parse_messages(data: bytes, filename: str) -> pd.DataFrame:
    """Turn the bytes of a messages file into a DataFrame.

    Raises:
        DataLoadError: With a message that says what is wrong with the file.
    """
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(
            f"'{filename}' is not a supported file type. "
            f"Please use one of: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    if not data or not data.strip():
        raise DataLoadError(f"'{filename}' is empty.")

    text = _decode(data, filename)
    if not text.strip():
        raise DataLoadError(f"'{filename}' is empty.")
    try:
        frame = _read_csv(text) if extension == ".csv" else _read_tabs_or_lines(text)
    except (csv.Error, ValueError) as exc:
        raise DataLoadError(f"Could not read '{filename}' as a table. {exc}") from exc

    frame = _standardise_columns(frame)
    logger.info("Loaded %d rows and %d column(s) from %s", len(frame), frame.shape[1], filename)
    return frame


def _decode(data: bytes, filename: str) -> str:
    """Convert bytes to text: UTF-8 first, then the encodings Excel produces."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):  # UTF-16 marker (Excel "Unicode Text")
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise DataLoadError(f"'{filename}' could not be decoded as text.") from exc
    if b"\x00" in data[:8192]:
        raise DataLoadError(
            f"'{filename}' does not look like a text file. "
            "Save your data as CSV (comma-separated) or plain text and try again."
        )
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        logger.warning("%s is not UTF-8; reading it as Latin-1 instead.", filename)
        return data.decode("latin-1")


def _read_csv(text: str) -> pd.DataFrame:
    """Read comma-separated text whose first row is the header."""
    rows = [row for row in csv.reader(io.StringIO(text, newline="")) if row]
    return _rows_to_frame(rows[1:], header=rows[0])


def _read_tabs_or_lines(text: str) -> pd.DataFrame:
    """Read tab-separated text, or plain text with one message per line."""
    lines = [line for line in _split_lines(text) if line.strip()]
    first_line = lines[0]

    if "\t" not in first_line:
        # No columns at all: every line is one message.
        if first_line.strip().lower() in MESSAGE_ALIASES:
            lines = lines[1:]  # the first line was a header such as "message"
        return _rows_to_frame([[line.strip()] for line in lines], header=[MESSAGE])

    # Messages contain quote marks, so quotes are treated as normal characters.
    rows = [row for row in csv.reader(lines, delimiter="\t", quoting=csv.QUOTE_NONE) if row]
    first_cells = [cell.strip().lower() for cell in rows[0]]
    if any(cell in LABEL_ALIASES + MESSAGE_ALIASES for cell in first_cells):
        return _rows_to_frame(rows[1:], header=rows[0])
    if len(rows[0]) == 2:
        # Two columns and no header: the layout of the original dataset file.
        return _rows_to_frame(rows, header=[LABEL, MESSAGE], first_row_number=1)
    return _rows_to_frame(rows, header=[""] * len(rows[0]), first_row_number=1)


def _rows_to_frame(
    rows: list[list[str]], header: list[str], first_row_number: int = 2
) -> pd.DataFrame:
    """Build a DataFrame, checking that every row fits the header.

    * An empty cell becomes a missing value. Text such as "NA" or "null" is
      kept, because it can be a real message.
    * A row that is too short is padded with missing values.
    * A row that is too long is an error, except in a one-column file, where
      the whole line is taken as the message (commas included).

    Raises:
        ValueError: A row has more values than there are columns.
    """
    names = [name.strip() or f"column_{position}" for position, name in enumerate(header, start=1)]
    width = len(names)
    table = []
    for number, row in enumerate(rows, start=first_row_number):
        if len(row) > width:
            if width != 1:
                raise ValueError(
                    f"Row {number} has {len(row)} values but there are only {width} columns. "
                    "If a message contains commas, wrap it in double quotes."
                )
            row = [",".join(row)]
        row = row + [""] * (width - len(row))
        table.append([cell if cell != "" else None for cell in row])
    return pd.DataFrame(table, columns=names, dtype=object)


def _split_lines(text: str) -> list[str]:
    """Split on real line breaks only (str.splitlines also splits on rare characters)."""
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _standardise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename the recognised label and message columns to the standard names."""
    lowered = {column: str(column).strip().lower() for column in frame.columns}
    renames: dict[object, str] = {}
    for standard_name, aliases in ((MESSAGE, MESSAGE_ALIASES), (LABEL, LABEL_ALIASES)):
        for alias in aliases:
            match = next((column for column, low in lowered.items() if low == alias), None)
            if match is not None:
                renames[match] = standard_name
                break
    frame = frame.rename(columns=renames)
    # If two columns ended up with the same name, keep the first one.
    return frame.loc[:, ~frame.columns.duplicated()]
