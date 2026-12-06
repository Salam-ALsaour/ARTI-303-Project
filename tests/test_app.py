"""Tests for the Streamlit app, using Streamlit's own headless test runner.

They start the real app (which runs the real workflow), interact with it the
way a user would, and check what appears on the page.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from spam_detector.config import PROJECT_ROOT

APP_FILE = str(PROJECT_ROOT / "app.py")


@pytest.fixture
def app() -> AppTest:
    """The app after its first load."""
    return AppTest.from_file(APP_FILE, default_timeout=120).run()


def check(app: AppTest, message: str) -> AppTest:
    """Type a message into the box and press "Check message"."""
    app.text_area(key="message_input").set_value(message)
    button = next(button for button in app.button if button.label == "Check message")
    return button.click().run()


def test_app_starts_without_errors_and_shows_three_tabs(app):
    assert not app.exception
    assert not app.error
    assert [title.value for title in app.title] == ["SMS Spam Detector"]
    assert [tab.label for tab in app.tabs] == [
        "Check messages",
        "Data workflow",
        "Model performance",
    ]


def test_workflow_and_model_tabs_show_real_numbers(app):
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Rows before"] == "5,574"
    assert metrics["Rows after"] == "5,160"
    assert metrics["Test messages"] == "1,032"
    assert float(metrics["Accuracy"].rstrip("%")) > 97
    assert float(metrics["Recall"].rstrip("%")) > 85
    if hasattr(
        app, "expander"
    ):  # the test runner of older Streamlit versions cannot list expanders
        step_titles = [box.label for box in app.expander if box.label.startswith("Step")]
        assert [title.split(": ")[1] for title in step_titles] == [
            "Load",
            "Validate",
            "Clean",
            "Explore",
            "Visualize",
            "Transform",
            "Export",
            "Summary",
        ]


def test_spam_message_is_flagged(app):
    app = check(app, "URGENT! You have won a free prize. Call 09061701461 to claim now")
    assert not app.exception
    assert any(box.value.startswith("**Spam.**") for box in app.error)


def test_normal_message_is_not_flagged(app):
    app = check(app, "Can you pick up some milk on your way home?")
    assert any(box.value.startswith("**Not spam.**") for box in app.success)
    assert not any(box.value.startswith("**Spam.**") for box in app.error)


def click(app: AppTest, label: str) -> AppTest:
    """Press the button with this label."""
    return next(button for button in app.button if button.label == label).click().run()


def dataset_messages(label: str) -> set[str]:
    """The cleaned messages of one kind in the bundled dataset."""
    from spam_detector.cleaning import clean_messages
    from spam_detector.config import load_config
    from spam_detector.data_loader import load_dataset

    clean, _ = clean_messages(load_dataset(load_config().raw_data_path))
    return set(clean.loc[clean["label"] == label, "message"])


@pytest.mark.parametrize(
    ("label", "kind"), [("Try a spam example", "spam"), ("Try a normal example", "ham")]
)
def test_example_buttons_show_a_different_real_message_on_every_click(app, label, kind):
    pool = dataset_messages(kind)
    seen = []
    for _ in range(3):
        app = click(app, label)
        assert not app.exception
        seen.append(app.text_area(key="message_input").value)
    assert all(text in pool for text in seen)
    assert seen[0] != seen[1] and seen[1] != seen[2]
    verdicts = [box.value for box in [*app.error, *app.success]]
    assert any(text.startswith(("**Spam.**", "**Not spam.**")) for text in verdicts)


def test_example_messages_are_suitable_and_of_readable_length():
    from app import EXAMPLE_CHARS, example_messages
    from spam_detector.config import load_config
    from spam_detector.content_filter import is_suitable_example
    from spam_detector.pipeline import run_pipeline

    result = run_pipeline(load_config(), save=False)
    shortest, longest = EXAMPLE_CHARS
    for label in ("spam", "ham"):
        examples = example_messages(result, label)
        assert len(examples) > 100
        assert all(is_suitable_example(text) for text in examples)
        assert all(shortest <= len(text) <= longest for text in examples)
        assert set(examples) <= dataset_messages(label)


@pytest.mark.parametrize(
    ("message", "expected_warning"),
    [
        ("", "Please type a message first."),
        ("     ", "Please type a message first."),
        ("?!?!", "no letters or numbers"),
        ("word " * 400, "longest message accepted"),
    ],
)
def test_invalid_input_gets_a_friendly_warning(app, message, expected_warning):
    app = check(app, message)
    assert not app.exception
    assert any(expected_warning in box.value for box in app.warning)


def test_message_with_no_known_words_is_flagged_as_uncertain(app):
    app = check(app, "مبروك لقد ربحت جائزة")
    assert not app.exception
    assert any("does not know any word" in box.value for box in app.info)


def test_threshold_slider_changes_the_verdict(app):
    borderline = "Your parcel is waiting. Confirm delivery here: http://bit.ly/x1"
    app = check(app, borderline)
    assert any(box.value.startswith("**Not spam.**") for box in app.success)
    app.slider[0].set_value(0.2)
    app = app.run()
    assert any(box.value.startswith("**Spam.**") for box in app.error)


def test_error_examples_hide_adult_language_until_asked(app):
    from spam_detector.content_filter import HIDDEN_TEXT, is_sensitive

    def listed_messages(page: AppTest) -> list[str]:
        tables = [
            table.value for table in page.dataframe if "Spam probability" in table.value.columns
        ]
        return [text for table in tables for text in table["Message"]]

    hidden_by_default = listed_messages(app)
    assert HIDDEN_TEXT in hidden_by_default
    assert not any(is_sensitive(text) for text in hidden_by_default if text != HIDDEN_TEXT)

    app.checkbox[0].check()
    revealed = listed_messages(app.run())
    assert HIDDEN_TEXT not in revealed
    assert len(revealed) == len(hidden_by_default)
