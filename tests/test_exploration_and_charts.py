"""Tests for steps 4 and 5, Explore and Visualize."""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure

from spam_detector import visualization
from spam_detector.exploration import add_text_measures, explore, most_common_words


def small_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "label": ["ham", "ham", "ham", "spam"],
            "message": [
                "see you at lunch",
                "lunch was great thanks",
                "ok",
                "WIN a FREE prize now call 0800123456 www.prize.com",
            ],
        },
        dtype=object,
    )


def test_text_measures_are_added_without_touching_the_input():
    frame = small_frame()
    measured = add_text_measures(frame)
    assert measured["char_count"].tolist() == [16, 22, 2, 50]
    assert measured["word_count"].tolist() == [4, 4, 1, 8]
    assert "char_count" not in frame.columns


def test_class_counts_and_percentages():
    result = explore(small_frame())
    assert result.n_messages == 4
    assert result.class_counts["messages"].to_dict() == {"ham": 3, "spam": 1}
    assert result.class_counts["percent"].to_dict() == {"ham": 75.0, "spam": 25.0}


def test_signals_are_percentages_per_class():
    signals = explore(small_frame()).signals
    assert signals.loc["A number with 5 or more digits"].to_dict() == {"ham": 0.0, "spam": 100.0}
    assert signals.loc["A web link", "spam"] == 100.0
    assert signals.loc["A word in CAPITALS (3+ letters)", "ham"] == 0.0


def test_most_common_words_skip_everyday_words_and_are_ranked():
    words = most_common_words(
        pd.Series(["the lunch was great", "lunch at noon", "you and the lunch"])
    )
    assert words.iloc[0].to_dict() == {"word": "lunch", "messages": 3, "percent": 100.0}
    assert not {"the", "you", "and", "was", "at"} & set(words["word"])


def test_most_common_words_handles_nothing_to_count():
    assert most_common_words(pd.Series([], dtype=object)).empty
    assert most_common_words(pd.Series(["the and you", "it is"])).empty


def test_exploration_of_the_real_data(pipeline_result):
    exploration = pipeline_result.exploration
    assert exploration.class_counts["messages"].to_dict() == {"ham": 4518, "spam": 642}
    lengths = exploration.length_stats
    assert lengths.loc["spam", "median_characters"] > 2 * lengths.loc["ham", "median_characters"]
    assert exploration.top_words["spam"]["word"].iloc[0] == "free"
    assert exploration.signals.loc["A number with 5 or more digits", "spam"] > 70


def test_every_chart_is_built_from_real_results(pipeline_result):
    figures = pipeline_result.figures
    assert set(figures) == {
        "class_balance",
        "message_lengths",
        "top_words",
        "confusion_matrix",
        "spam_words",
    }
    assert all(isinstance(figure, Figure) for figure in figures.values())
    title = figures["class_balance"].axes[0].get_title(loc="left")
    assert title == "Spam is 12.4% of the 5,160 messages"


def test_word_contribution_chart_draws_one_bar_per_word(pipeline_result):
    explanation = pipeline_result.classifier.explain("You have won a free prize, call now")
    figure = visualization.plot_word_contributions(explanation)
    assert len(figure.axes[0].patches) == len(explanation)


def test_charts_cope_with_a_single_class():
    one_class = small_frame().iloc[:3]
    exploration = explore(one_class)
    figures = visualization.make_exploration_figures(one_class, exploration)
    assert len(figures) == 3
