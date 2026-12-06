"""Step 5 of the workflow: Visualize.

Every function takes results from an earlier step and returns a matplotlib
``Figure``. The Streamlit app shows the figures on screen and the Export step
saves the same figures as PNG files.

Chart conventions used throughout:

* normal messages (ham) are always blue and spam is always orange, a pair
  that stays distinguishable for colour-blind readers;
* each title states what the chart shows, with the key number;
* values are printed next to the bars, so nothing depends on colour alone.

Figures are created with ``Figure()`` instead of ``pyplot`` so that no hidden
global state builds up while the web app is running.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from spam_detector.exploration import ExplorationResult, add_text_measures
from spam_detector.schema import HAM, LABEL, SPAM

HAM_COLOR = "#257de0"
SPAM_COLOR = "#f47230"
CLASS_COLORS = {HAM: HAM_COLOR, SPAM: SPAM_COLOR}
CLASS_NAMES = {HAM: "Normal (ham)", SPAM: "Spam"}

INK = "#191919"  # titles and values
SOFT_INK = "#666666"  # axis labels and notes
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#8c8c8c"
_BLUES = LinearSegmentedColormap.from_list("blues", ["#eaf3fe", "#84b9f3", "#1b64be"])

LENGTH_LIMIT = 300  # messages longer than this share the last bar of the length chart


def _new_figure(width: float, height: float, **subplot_options) -> tuple[Figure, object]:
    """Create a white figure and its axes."""
    figure = Figure(figsize=(width, height), dpi=110, layout="constrained", facecolor="white")
    return figure, figure.subplots(**subplot_options)


def _style(axes: Axes, grid: str | None = None) -> None:
    """Apply the shared quiet look: no box, light grid, soft tick labels."""
    axes.set_facecolor("white")
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=SOFT_INK, labelsize=9, length=0)
    if grid:
        axes.grid(axis=grid, color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)


def _title(target: Figure | Axes, text: str) -> None:
    """Left-aligned title on a figure or on one panel."""
    if isinstance(target, Figure):
        target.suptitle(text, x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    else:
        target.set_title(text, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)


def plot_class_balance(class_counts: pd.DataFrame, title: str | None = None) -> Figure:
    """Horizontal bars: how many messages each class has.

    Args:
        class_counts: Table indexed by class with ``messages`` and ``percent``.
        title: Replaces the automatic title when given.
    """
    figure, axes = _new_figure(7.0, 2.3)
    labels = list(class_counts.index)
    values = class_counts["messages"].to_numpy()
    bars = axes.barh(
        [CLASS_NAMES.get(label, str(label)) for label in labels],
        values,
        color=[CLASS_COLORS.get(label, NEUTRAL) for label in labels],
        height=0.42,
    )
    axes.bar_label(
        bars,
        labels=[
            f"{count:,}  ({percent:.1f}%)"
            for count, percent in zip(values, class_counts["percent"])
        ],
        padding=6,
        color=INK,
        fontsize=9.5,
    )
    axes.invert_yaxis()
    axes.set_xlim(0, max(values.max(), 1) * 1.28)
    axes.set_xlabel("Number of messages", color=SOFT_INK, fontsize=9)
    _style(axes, grid="x")
    if title is None:
        spam_percent = float(class_counts["percent"].get(SPAM, 0.0))
        title = f"Spam is {spam_percent:.1f}% of the {int(values.sum()):,} messages"
    _title(axes, title)
    return figure


def plot_message_lengths(frame: pd.DataFrame) -> Figure:
    """Two histograms on one scale: message length for each class.

    Each panel shows the percentage of that class's messages, so the shapes
    can be compared even though there are far fewer spam messages.
    """
    measured = add_text_measures(frame)
    labels = [label for label in (HAM, SPAM) if (measured[LABEL] == label).any()]
    figure, panels = _new_figure(
        7.0, 1.9 * len(labels) + 0.6, nrows=len(labels), sharex=True, squeeze=False
    )
    bins = np.arange(0, LENGTH_LIMIT + 10, 10)
    medians = {}

    for panel, label in zip(panels[:, 0], labels):
        lengths = measured.loc[measured[LABEL] == label, "char_count"].to_numpy()
        medians[label] = float(np.median(lengths))
        weights = np.full(len(lengths), 100 / len(lengths))
        panel.hist(
            np.clip(lengths, 0, LENGTH_LIMIT - 1),
            bins=bins,
            weights=weights,
            color=CLASS_COLORS[label],
            edgecolor="white",
            linewidth=0.8,
        )
        panel.axvline(medians[label], color=INK, linewidth=1)
        # Write the label on the emptier side of the line so it does not cover the bars.
        on_left = medians[label] > LENGTH_LIMIT / 3
        panel.annotate(
            f"median {medians[label]:.0f}",
            xy=(medians[label], 1),
            xycoords=("data", "axes fraction"),
            xytext=(-5 if on_left else 5, -2),
            textcoords="offset points",
            ha="right" if on_left else "left",
            va="top",
            fontsize=9,
            color=INK,
        )
        panel.set_ylabel(f"% of {CLASS_NAMES[label].lower()}", color=SOFT_INK, fontsize=9)
        _style(panel, grid="y")

    last = panels[-1, 0]
    last.set_xlim(0, LENGTH_LIMIT)
    ticks = np.arange(0, LENGTH_LIMIT + 1, 50)
    last.set_xticks(ticks)
    last.set_xticklabels([f"{tick}+" if tick == LENGTH_LIMIT else str(tick) for tick in ticks])
    last.set_xlabel("Message length in characters", color=SOFT_INK, fontsize=9)

    if len(labels) == 2:
        title = (
            f"Spam messages are longer: median {medians[SPAM]:.0f} characters "
            f"against {medians[HAM]:.0f}"
        )
    else:
        title = "Message length in characters"
    _title(figure, title)
    return figure


def plot_top_words(top_words: dict[str, pd.DataFrame]) -> Figure:
    """Side-by-side ranked bars: the most common words in each class.

    Both panels share one scale, the percentage of that class's messages
    that contain the word.
    """
    labels = [label for label in (HAM, SPAM) if label in top_words and len(top_words[label])]
    figure, panels = _new_figure(7.4, 3.9, ncols=max(len(labels), 1), sharex=True, squeeze=False)
    longest = max((top_words[label]["percent"].max() for label in labels), default=1.0)

    for panel, label in zip(panels[0], labels):
        table = top_words[label]
        bars = panel.barh(table["word"], table["percent"], color=CLASS_COLORS[label], height=0.62)
        panel.bar_label(
            bars,
            labels=[f"{value:.0f}%" for value in table["percent"]],
            padding=4,
            color=SOFT_INK,
            fontsize=8.5,
        )
        panel.invert_yaxis()
        panel.set_xlim(0, longest * 1.2)
        panel.set_xticks([])
        panel.tick_params(axis="y", labelsize=9.5, colors=INK)
        _style(panel)
        panel.spines["bottom"].set_visible(False)
        panel.set_title(
            f"{CLASS_NAMES[label]}: % of messages with the word",
            loc="left",
            fontsize=9.5,
            color=SOFT_INK,
            pad=6,
        )
    _title(figure, "Spam repeats a small set of words; normal messages are more varied")
    return figure


def plot_confusion_matrix(confusion: dict[str, int]) -> Figure:
    """A 2 x 2 grid comparing what the messages really were with what the model said.

    Args:
        confusion: Counts under the keys ``true_ham``, ``false_spam``,
            ``missed_spam`` and ``true_spam``.
    """
    grid = np.array(
        [
            [confusion["true_ham"], confusion["false_spam"]],
            [confusion["missed_spam"], confusion["true_spam"]],
        ]
    )
    row_totals = grid.sum(axis=1, keepdims=True)
    shares = np.divide(grid, row_totals, out=np.zeros(grid.shape), where=row_totals > 0)

    figure, axes = _new_figure(5.2, 3.3)
    axes.imshow(shares, cmap=_BLUES, vmin=0, vmax=1, aspect="auto")
    names = ["Normal", "Spam"]
    axes.set_xticks([0, 1])
    axes.set_xticklabels([f"Model said {name.lower()}" for name in names])
    axes.set_yticks([0, 1])
    axes.set_yticklabels([f"Really {name.lower()}" for name in names])
    notes = [["correct", "wrongly flagged"], ["missed", "caught"]]
    for row in range(2):
        for column in range(2):
            text_color = "white" if shares[row, column] > 0.6 else INK
            axes.text(
                column,
                row - 0.08,
                f"{grid[row, column]:,}",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
                color=text_color,
            )
            axes.text(
                column,
                row + 0.24,
                f"{notes[row][column]} ({shares[row, column]:.1%})",
                ha="center",
                va="center",
                fontsize=8.5,
                color=text_color,
            )
    axes.tick_params(colors=INK, labelsize=9.5, length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    # White lines between the four cells.
    axes.set_xticks([0.5], minor=True)
    axes.set_yticks([0.5], minor=True)
    axes.grid(which="minor", color="white", linewidth=3)
    axes.tick_params(which="minor", length=0)

    n_spam = confusion["missed_spam"] + confusion["true_spam"]
    _title(
        axes,
        f"Caught {confusion['true_spam']:,} of {n_spam:,} spam messages; "
        f"{confusion['false_spam']:,} false alarms",
    )
    return figure


def plot_spam_words(words: pd.DataFrame) -> Figure:
    """Ranked bars: the words that point most strongly to spam.

    Args:
        words: Table with ``word`` and ``spam_ratio``.
    """
    figure, axes = _new_figure(6.4, 0.27 * max(len(words), 1) + 1.1)
    bars = axes.barh(words["word"], words["spam_ratio"], color=SPAM_COLOR, height=0.62)
    axes.bar_label(
        bars,
        labels=[f"{value:,.0f}x" for value in words["spam_ratio"]],
        padding=4,
        color=SOFT_INK,
        fontsize=8.5,
    )
    axes.invert_yaxis()
    axes.set_xlim(0, float(words["spam_ratio"].max()) * 1.15 if len(words) else 1)
    axes.set_xticks([])
    axes.tick_params(axis="y", labelsize=9.5, colors=INK)
    _style(axes)
    axes.spines["bottom"].set_visible(False)
    axes.set_xlabel("Times more common in spam than in normal messages", color=SOFT_INK, fontsize=9)
    _title(axes, "Words the model treats as the strongest signs of spam")
    return figure


def plot_word_contributions(contributions: pd.DataFrame) -> Figure:
    """Bars to the right push one message toward spam, bars to the left toward normal.

    Args:
        contributions: Table with ``word`` and ``weight`` for the known words
            of a single message (positive weight = points to spam).
    """
    table = contributions.sort_values("weight", ascending=False)
    figure, axes = _new_figure(6.4, 0.3 * max(len(table), 1) + 1.3)
    colors = [SPAM_COLOR if weight > 0 else HAM_COLOR for weight in table["weight"]]
    axes.barh(table["word"], table["weight"], color=colors, height=0.62)
    axes.axvline(0, color=AXIS, linewidth=1)
    axes.invert_yaxis()
    reach = float(table["weight"].abs().max()) * 1.15 if len(table) else 1.0
    axes.set_xlim(-reach, reach)
    axes.set_xticks([-reach * 0.6, reach * 0.6])
    axes.set_xticklabels(["<  points to normal", "points to spam  >"])
    axes.tick_params(axis="y", labelsize=9.5, colors=INK)
    _style(axes)
    axes.spines["left"].set_visible(False)
    axes.spines["bottom"].set_visible(False)
    _title(axes, "How each word moved the result")
    return figure


def plot_alpha_comparison(table: pd.DataFrame, chosen_alpha: float | None = None) -> Figure:
    """Line chart: precision and recall for each smoothing value that was tried.

    Args:
        table: One row per alpha with ``alpha``, ``precision`` and ``recall``
            (cross-validation averages), in the order they should be drawn.
        chosen_alpha: The value used by the project, marked on the chart.
    """
    figure, axes = _new_figure(6.6, 3.2)
    positions = np.arange(len(table))
    axes.plot(positions, table["precision"], color=NEUTRAL, linewidth=2, marker="o", markersize=6)
    axes.plot(positions, table["recall"], color=HAM_COLOR, linewidth=2, marker="o", markersize=6)
    axes.annotate(
        "Precision",
        xy=(positions[-1], table["precision"].iloc[-1]),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=INK,
    )
    axes.annotate(
        "Recall",
        xy=(positions[-1], table["recall"].iloc[-1]),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=INK,
    )
    if chosen_alpha is not None and chosen_alpha in set(table["alpha"]):
        chosen = int(np.flatnonzero(table["alpha"].to_numpy() == chosen_alpha)[0])
        axes.axvline(chosen, color=AXIS, linewidth=1)
        axes.annotate(
            "chosen",
            xy=(chosen, 0),
            xycoords=("data", "axes fraction"),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=9,
            color=SOFT_INK,
        )
    axes.set_xticks(positions)
    axes.set_xticklabels([f"{alpha:g}" for alpha in table["alpha"]])
    axes.set_xlim(-0.3, len(table) - 1 + 0.9)
    axes.set_ylim(min(0.5, float(table[["precision", "recall"]].min().min()) - 0.05), 1.02)
    axes.set_xlabel("Smoothing value (alpha)", color=SOFT_INK, fontsize=9)
    axes.set_ylabel("Cross-validation score", color=SOFT_INK, fontsize=9)
    _style(axes, grid="y")
    first, last = table["recall"].iloc[0], table["recall"].iloc[-1]
    _title(axes, f"Less smoothing finds more spam: recall {first:.2f} to {last:.2f}")
    return figure


def make_exploration_figures(
    frame: pd.DataFrame, exploration: ExplorationResult
) -> dict[str, Figure]:
    """Build the three charts that describe the cleaned data."""
    return {
        "class_balance": plot_class_balance(exploration.class_counts),
        "message_lengths": plot_message_lengths(frame),
        "top_words": plot_top_words(exploration.top_words),
    }
