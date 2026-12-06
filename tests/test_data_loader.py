"""Tests for step 1, Load."""

from __future__ import annotations

import pytest

from spam_detector.data_loader import load_dataset, load_uploaded_file, parse_messages
from spam_detector.exceptions import DataLoadError


def test_bundled_dataset_matches_the_published_figures(raw_dataset):
    # The UCI page lists 5,574 messages: 4,827 ham and 747 spam.
    assert list(raw_dataset.columns) == ["label", "message"]
    assert len(raw_dataset) == 5574
    assert raw_dataset["label"].value_counts().to_dict() == {"ham": 4827, "spam": 747}
    assert raw_dataset.isna().sum().sum() == 0


def test_missing_file_gives_a_clear_error(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        load_dataset(tmp_path / "nothing_here.csv")


def test_kaggle_column_names_are_recognised():
    frame = parse_messages(b"v1,v2,,,\nham,Hello there,,,\nspam,Win a prize,,,\n", "spam.csv")
    assert list(frame.columns[:2]) == ["label", "message"]
    assert frame["message"].tolist() == ["Hello there", "Win a prize"]


def test_quoted_commas_and_quotes_survive():
    frame = parse_messages(b'label,message\nham,"Hello, how are ""you""?"\n', "data.csv")
    assert frame.loc[0, "message"] == 'Hello, how are "you"?'


def test_one_column_csv_keeps_commas_without_quotes():
    frame = parse_messages(b"message\nHello, how are you\nWin a prize, call now\n", "data.csv")
    assert frame["message"].tolist() == ["Hello, how are you", "Win a prize, call now"]


def test_extra_values_in_a_row_are_an_error_not_silent_data_loss():
    with pytest.raises(DataLoadError, match="Row 2 has 3 values"):
        parse_messages(b"label,message\nham,Hello, how are you\n", "data.csv")


def test_words_that_look_like_missing_values_are_kept():
    frame = parse_messages(b"message\nNA\nnull\nNone\n", "data.csv")
    assert frame["message"].tolist() == ["NA", "null", "None"]


def test_empty_cell_becomes_missing_and_short_row_is_padded():
    frame = parse_messages(b"label,message\nham,\nspam\nham,ok\n", "data.csv")
    assert frame["message"].isna().tolist() == [True, True, False]


def test_plain_text_file_is_one_message_per_line():
    frame = parse_messages(b"message\nfirst one\n\nsecond, with a comma\n", "notes.txt")
    assert frame["message"].tolist() == ["first one", "second, with a comma"]


def test_tab_file_without_header_uses_the_dataset_layout():
    frame = parse_messages(b'ham\tHe said "hi"\nspam\tWin now\n', "data.tsv")
    assert frame.values.tolist() == [["ham", 'He said "hi"'], ["spam", "Win now"]]


def test_tab_file_with_header_is_recognised():
    frame = parse_messages(b"Label\tText\nham\thi\n", "data.tsv")
    assert frame.values.tolist() == [["ham", "hi"]]
    assert list(frame.columns) == ["label", "message"]


@pytest.mark.parametrize(
    "data",
    [
        "﻿message\ncafé £5\n".encode(),  # UTF-8 with a byte-order mark
        "message\ncafé £5\n".encode("latin-1"),  # Latin-1, as old Excel exports
        "message\ncafé £5\n".encode("utf-16"),  # Excel "Unicode Text"
    ],
)
def test_common_encodings_are_decoded(data):
    extension = ".txt" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ".csv"
    frame = parse_messages(data, "data" + extension)
    assert frame["message"].tolist() == ["café £5"]


@pytest.mark.parametrize(
    ("data", "filename", "expected"),
    [
        (b"", "empty.csv", "is empty"),
        (b"  \n \n", "blank.csv", "is empty"),
        (b"\xef\xbb\xbf", "only_bom.csv", "is empty"),
        (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "image.csv", "does not look like a text file"),
        (b"message\nhello\n", "sheet.xlsx", "not a supported file type"),
        (b"message\nhello\n", "no_extension", "not a supported file type"),
    ],
)
def test_unusable_files_raise_a_readable_error(data, filename, expected):
    with pytest.raises(DataLoadError, match=expected):
        parse_messages(data, filename)


def test_upload_size_limit_is_enforced():
    two_megabytes = b"message\n" + b"hello world\n" * 180_000
    with pytest.raises(DataLoadError, match="largest file"):
        load_uploaded_file(two_megabytes, "big.csv", max_mb=1)
    assert len(load_uploaded_file(two_megabytes, "big.csv", max_mb=5)) == 180_000
