"""Streamlit interface for the SMS Spam Detector.

Run from the project folder with:

    streamlit run app.py

The app has three tabs:

1. Check messages     type one message or upload a file and see which are spam
2. Data workflow      the eight processing steps, shown one by one
3. Model performance  how the model does on messages it has never seen

All the real work is done by the ``spam_detector`` package. This file only
arranges the results on the page and turns errors into readable messages.
"""

from __future__ import annotations

import logging
import random
import re

import pandas as pd
import streamlit as st

from spam_detector import visualization
from spam_detector.cleaning import clean_text
from spam_detector.config import PROJECT_ROOT, Config, load_config
from spam_detector.content_filter import hide_sensitive, is_suitable_example
from spam_detector.exceptions import DataValidationError, SpamDetectorError
from spam_detector.exploration import add_text_measures
from spam_detector.export import table_to_csv_bytes
from spam_detector.logging_setup import setup_logging
from spam_detector.model import evaluate, find_misclassified, labels_from_probability
from spam_detector.pipeline import BatchResult, PipelineResult, classify_file, run_pipeline
from spam_detector.schema import HAM, LABEL, MESSAGE, SPAM
from spam_detector.transform import message_weights
from spam_detector.validation import validate_single_message

logger = logging.getLogger("spam_detector.app")

BUILT_IN = "The built-in dataset"
OWN_FILE = "My own labelled file"
UPLOAD_TYPES = ["csv", "tsv", "txt"]
SAMPLE_FILE = PROJECT_ROOT / "data" / "samples" / "sample_messages.csv"
MAX_WORDS_IN_CHART = 12
EXAMPLE_CHARS = (25, 200)  # length range of the messages used by the example buttons

SPAM_EXAMPLE = (
    "Congratulations! You have won a £1000 cash prize. Call 09061701461 now to claim. T&Cs apply"
)
NORMAL_EXAMPLE = "Hey, are we still meeting for lunch tomorrow at 1?"

CLASS_NAMES = {HAM: "Normal (ham)", SPAM: "Spam"}
RESULT_NAMES = {HAM: "Not spam", SPAM: "Spam"}

DATA_CREDIT = (
    "Built-in data: SMS Spam Collection by T. A. Almeida and J. M. G. Hidalgo, "
    "UCI Machine Learning Repository, licence CC BY 4.0."
)
LIMITATIONS = """
- **Old, English-only data.** The model learned from English SMS messages published in 2011.
  It does not understand other languages, and newer tricks such as fake parcel-delivery
  links were not in its training data.
- **Single words only.** It counts words and ignores their order, the sender, and where a
  link leads. Unknown words have no influence at all.
- **Few spam examples.** Only about one message in eight is spam, so some kinds of spam
  were seen just a handful of times.
- **It makes mistakes in both directions.** Some spam is missed and a few normal messages
  are flagged. Moving the threshold trades one kind of mistake for the other.
- **The probability is a rough score.** Naive Bayes tends to push its answers toward 0% or
  100%, so read the number as "how spam-like", not as an exact chance.
- **A course project, not a security product.** Do not rely on it to protect a real inbox.
"""


# --------------------------------------------------------------------------
# Cached work: runs once, then every rerun of the page reuses the result
# --------------------------------------------------------------------------


@st.cache_resource
def get_config() -> Config:
    """Load the configuration and switch on logging (once per app start)."""
    config = load_config()
    setup_logging(config.logging.level, config.log_file)
    return config


@st.cache_resource(show_spinner="Running the data workflow and training the model...")
def train_on_builtin_data() -> PipelineResult:
    """Run the whole workflow on the bundled dataset."""
    return run_pipeline(get_config())


@st.cache_resource(show_spinner="Running the data workflow on your file...")
def train_on_upload(data: bytes, filename: str) -> PipelineResult:
    """Run the whole workflow on a labelled file uploaded by the user."""
    return run_pipeline(get_config(), upload=(data, filename))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------


def choose_model(config: Config) -> tuple[PipelineResult, float]:
    """Let the user pick the training data and the spam threshold."""
    with st.sidebar:
        st.header("Settings")
        source = st.radio("Train the model on", [BUILT_IN, OWN_FILE])
        upload = None
        if source == OWN_FILE:
            upload = st.file_uploader(
                "Labelled file (.csv, .tsv or .txt)",
                type=UPLOAD_TYPES,
                key="training_file",
                help="Needs a 'label' column with the values ham or spam, and a 'message' column.",
            )
        threshold = st.slider(
            "Spam threshold",
            min_value=0.01,
            max_value=0.99,
            value=float(config.model.threshold),
            step=0.01,
            help=(
                "A message is flagged when its spam probability reaches this value. "
                "Lower it to catch more spam; raise it to avoid false alarms."
            ),
        )
        st.caption(DATA_CREDIT)

    result = None
    if upload is not None:
        try:
            result = train_on_upload(upload.getvalue(), upload.name)
        except SpamDetectorError as error:
            st.sidebar.error(f"This file cannot be used for training. {error}")
            st.sidebar.info("The built-in dataset is used instead.")
    if result is None:
        try:
            result = train_on_builtin_data()
        except SpamDetectorError as error:
            st.error(f"The built-in dataset could not be processed. {error}")
            st.stop()
    return result, threshold


# --------------------------------------------------------------------------
# Tab 1: Check messages
# --------------------------------------------------------------------------


def example_messages(result: PipelineResult, label: str) -> list[str]:
    """Real messages of one kind ("spam" or "ham") from the current training data.

    Only messages of a readable length (EXAMPLE_CHARS) that are fit for any
    audience are used, so any of them can be shown on screen.
    """
    shortest, longest = EXAMPLE_CHARS
    messages = result.clean.loc[result.clean[LABEL] == label, MESSAGE]
    return [
        text for text in messages if shortest <= len(text) <= longest and is_suitable_example(text)
    ]


def use_example(examples: list[str], fallback: str) -> None:
    """Button callback: put a random example in the text box and check it.

    A different message is picked on every click whenever there is more than one.
    """
    current = st.session_state.get("message_input")
    choices = [text for text in examples if text != current] or [fallback]
    text = random.choice(choices)
    st.session_state["message_input"] = text
    st.session_state["checked_message"] = text


def render_check_tab(result: PipelineResult, threshold: float, config: Config) -> None:
    """One typed message, or a whole file of messages."""
    st.subheader("Check one message")
    first, second = st.columns(2)
    first.button(
        "Try a spam example",
        on_click=use_example,
        args=(example_messages(result, SPAM), SPAM_EXAMPLE),
        help="Shows a random spam message from the dataset. Click again for another one.",
    )
    second.button(
        "Try a normal example",
        on_click=use_example,
        args=(example_messages(result, HAM), NORMAL_EXAMPLE),
        help="Shows a random normal message from the dataset. Click again for another one.",
    )

    with st.form("single_message"):
        st.text_area(
            "Message",
            key="message_input",
            height=110,
            placeholder="Type or paste a text message here",
        )
        submitted = st.form_submit_button("Check message", type="primary")
    if submitted:
        st.session_state["checked_message"] = st.session_state.get("message_input", "")
    if "checked_message" in st.session_state:
        show_message_result(result, st.session_state["checked_message"], threshold, config)

    st.divider()
    st.subheader("Check a file of messages")
    st.write(
        "Upload a .csv file with a column named `message`, or a .txt file with one message "
        "per line. Labels are not needed."
    )
    if SAMPLE_FILE.is_file():
        st.download_button(
            "Download a sample file to try",
            data=SAMPLE_FILE.read_bytes(),
            file_name=SAMPLE_FILE.name,
            mime="text/csv",
        )
    upload = st.file_uploader("File of messages", type=UPLOAD_TYPES, key="batch_file")
    if upload is None:
        return
    try:
        batch = classify_file(result.classifier, upload.getvalue(), upload.name, config)
    except SpamDetectorError as error:
        st.error(f"This file could not be checked. {error}")
        return
    show_batch_result(result, batch, threshold)


def show_message_result(
    result: PipelineResult, text: str, threshold: float, config: Config
) -> None:
    """Show the verdict for one message and the words behind it."""
    try:
        message = validate_single_message(text, config.data.max_message_chars)
    except DataValidationError as error:
        st.warning(str(error))
        return

    show_verdict(result, message, threshold)


def show_verdict(result: PipelineResult, message: str, threshold: float) -> None:
    """Show the spam probability of one message and a chart of the words behind it."""
    probability = float(result.classifier.spam_probability([message])[0])
    sentence = f"The model gives this message a spam probability of {probability:.1%}."
    if probability >= threshold:
        st.error(f"**Spam.** {sentence}")
    else:
        st.success(f"**Not spam.** {sentence}")
    st.progress(min(max(probability, 0.0), 1.0), text=f"Flagged as spam at {threshold:.0%} or more")

    explanation = result.classifier.explain(message)
    if explanation.empty:
        st.info(
            "The model does not know any word in this message. It was trained on English "
            "SMS messages, so here it can only answer with the overall share of spam in "
            "its training data. Treat this result with caution."
        )
        return
    by_strength = explanation["weight"].abs().sort_values(ascending=False).index
    strongest = explanation.loc[by_strength].head(MAX_WORDS_IN_CHART)
    st.pyplot(visualization.plot_word_contributions(strongest))
    st.caption(
        "Each bar is a word the model recognised in the message. "
        "Words it never saw during training are ignored."
    )


def show_batch_result(result: PipelineResult, batch: BatchResult, threshold: float) -> None:
    """Show the predictions for an uploaded file; a click on a row explains that message."""
    predictions = batch.predictions.copy()
    predictions["prediction"] = labels_from_probability(predictions["spam_probability"], threshold)
    total = len(predictions)
    n_spam = int((predictions["prediction"] == SPAM).sum())

    checked, flagged, share = st.columns(3)
    checked.metric("Messages checked", f"{total:,}")
    flagged.metric("Flagged as spam", f"{n_spam:,}")
    share.metric("Share flagged", f"{n_spam / total:.0%}")

    if batch.cleaning.rows_removed:
        st.info(f"{batch.cleaning.rows_removed:,} row(s) had no message and were skipped.")
    if batch.validation.warnings:
        with st.expander("What was found and tidied in this file"):
            st.dataframe(batch.validation.to_frame(), hide_index=True)

    counts = pd.DataFrame(
        {
            "messages": [total - n_spam, n_spam],
            "percent": [(total - n_spam) / total * 100, n_spam / total * 100],
        },
        index=[HAM, SPAM],
    )
    st.pyplot(
        visualization.plot_class_balance(
            counts, title=f"{n_spam:,} of {total:,} messages flagged as spam"
        )
    )

    table = pd.DataFrame(
        {
            "Result": predictions["prediction"].map(RESULT_NAMES),
            "Spam probability": predictions["spam_probability"],
            "Message": predictions[MESSAGE],
        }
    )
    column_config = {
        "Spam probability": st.column_config.ProgressColumn(
            "Spam probability", min_value=0.0, max_value=1.0, format="%.2f"
        )
    }
    row = select_table_row(table, column_config)
    if row is not None:
        message = str(table["Message"].iloc[row])
        st.markdown(f"**Message {row + 1}:** {escape_markdown(message)}")
        show_verdict(result, message, threshold)
    st.download_button(
        "Download the results (CSV)",
        data=table_to_csv_bytes(predictions),
        file_name="spam_check_results.csv",
        mime="text/csv",
    )


def select_table_row(table: pd.DataFrame, column_config: dict) -> int | None:
    """Show the results table and return the position of the row the user picked.

    Streamlit 1.35 and newer let the user click a row of the table. Older
    versions cannot, so they get a drop-down list under the table instead.
    """
    try:
        event = st.dataframe(
            table,
            hide_index=True,
            column_config=column_config,
            key="batch_table",
            on_select="rerun",
            selection_mode="single-row",
        )
    except TypeError:  # Streamlit before 1.35 has no row selection
        st.dataframe(table, hide_index=True, column_config=column_config)
        labels = [f"{number}. {text[:80]}" for number, text in enumerate(table["Message"], 1)]
        picked = st.selectbox(
            "Pick a message to see the words behind its score",
            range(len(table)),
            index=None,
            format_func=lambda position: labels[position],
            key="batch_pick",
        )
        return picked
    st.caption("Click a row to see the words behind its score.")
    rows = [row for row in event.selection.rows if row < len(table)]
    return int(rows[0]) if rows else None


def escape_markdown(text: str) -> str:
    """Make a message display as plain text, even when it contains *, _, $ or similar."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~$<])", r"\\\1", text)


# --------------------------------------------------------------------------
# Tab 2: Data workflow
# --------------------------------------------------------------------------


def render_workflow_tab(result: PipelineResult) -> None:
    """Show what each of the eight steps did."""
    st.write(
        "Whenever a model is trained, the data goes through these eight steps in order. "
        "Open a step to see what it did."
    )
    with st.expander("Step 1: Load", expanded=True):
        show_load_step(result)
    with st.expander("Step 2: Validate"):
        show_validate_step(result)
    with st.expander("Step 3: Clean"):
        show_clean_step(result)
    with st.expander("Step 4: Explore"):
        show_explore_step(result)
    with st.expander("Step 5: Visualize"):
        show_visualize_step(result)
    with st.expander("Step 6: Transform"):
        show_transform_step(result)
    with st.expander("Step 7: Export"):
        show_export_step(result)
    with st.expander("Step 8: Summary"):
        st.markdown(result.summary_text)


def show_load_step(result: PipelineResult) -> None:
    """Step 1: what was read from the file."""
    st.write(
        f"Read **{len(result.raw):,} rows** and {result.raw.shape[1]} column(s) from "
        f"`{result.source_name}`. These are the first five rows, exactly as they are in the file."
    )
    preview = result.raw.head(5).copy()
    if MESSAGE in preview.columns:
        preview[MESSAGE], _ = hide_sensitive(preview[MESSAGE].fillna(""))
    st.dataframe(preview, hide_index=True)


def show_validate_step(result: PipelineResult) -> None:
    """Step 2: the checks and what they found."""
    st.success("Passed: the file has the columns it needs and enough messages of both kinds.")
    st.write(
        "Validation only looks; it changes nothing. The counts tell the Clean step what to repair."
    )
    st.dataframe(result.validation.to_frame(), hide_index=True)


def show_clean_step(result: PipelineResult) -> None:
    """Step 3: rows removed and text tidied."""
    cleaning = result.cleaning
    before, removed, after = st.columns(3)
    before.metric("Rows before", f"{cleaning.rows_in:,}")
    removed.metric("Rows removed", f"{cleaning.rows_removed:,}")
    after.metric("Rows after", f"{cleaning.rows_out:,}")
    st.dataframe(cleaning.to_frame(), hide_index=True)

    exact_duplicates = result.validation.issue_counts.get("duplicate_rows", 0)
    if cleaning.dropped_duplicates > exact_duplicates:
        st.write(
            f"Validation counted {exact_duplicates:,} exact duplicates. Once the text was tidied, "
            f"{cleaning.dropped_duplicates - exact_duplicates:,} more rows turned out to be the same "
            f"message, so {cleaning.dropped_duplicates:,} were removed in total."
        )
    if cleaning.examples:
        st.write("Examples of tidied text:")
        examples = pd.DataFrame(
            [
                (show_hidden_characters(before_text), after_text)
                for before_text, after_text in cleaning.examples
            ],
            columns=["Before", "After"],
        )
        st.dataframe(examples, hide_index=True)


def show_hidden_characters(text: str) -> str:
    """Make invisible control characters visible, for the before/after table."""
    return re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", lambda match: f"\\x{ord(match.group()):02x}", text
    )


def show_explore_step(result: PipelineResult) -> None:
    """Step 4: the numbers that describe the cleaned data."""
    exploration = result.exploration

    st.write("**How many messages of each kind?**")
    counts = exploration.class_counts.rename(index=CLASS_NAMES)
    counts = counts.rename(columns={"messages": "Messages", "percent": "Percent"})
    st.dataframe(counts.rename_axis("Kind").reset_index(), hide_index=True)

    st.write("**How long are they?**")
    lengths = exploration.length_stats.rename(index=CLASS_NAMES).rename(
        columns={
            "mean_characters": "Mean characters",
            "median_characters": "Median characters",
            "longest_characters": "Longest (characters)",
            "mean_words": "Mean words",
            "median_words": "Median words",
        }
    )
    st.dataframe(lengths.rename_axis("Kind").reset_index(), hide_index=True)

    st.write("**Which tell-tale signs do they contain?** (percent of messages of each kind)")
    signals = exploration.signals.rename(columns=CLASS_NAMES)
    st.dataframe(signals.rename_axis("The message contains").reset_index(), hide_index=True)

    st.write("**Most common words** (and the percent of messages that contain them)")
    columns = st.columns(len(exploration.top_words) or 1)
    for column, (label, words) in zip(columns, exploration.top_words.items()):
        column.caption(CLASS_NAMES[label])
        column.dataframe(
            words.rename(columns={"word": "Word", "messages": "Messages", "percent": "Percent"}),
            hide_index=True,
        )


def show_visualize_step(result: PipelineResult) -> None:
    """Step 5: the charts drawn from the exploration results."""
    st.pyplot(result.figures["class_balance"])
    st.caption(
        "The two kinds are unbalanced. That is why accuracy alone is not enough to judge the model."
    )
    st.pyplot(result.figures["message_lengths"])
    st.caption(
        "Each panel adds up to 100% of its own kind, so the shapes can be compared directly."
    )
    st.pyplot(result.figures["top_words"])
    st.caption("Very common English words such as 'the' and 'you' are left out of this chart.")


def show_transform_step(result: PipelineResult) -> None:
    """Step 6: labels to numbers, the split, and TF-IDF."""
    transformed = result.transformed
    training, test, vocabulary = st.columns(3)
    training.metric("Training messages", f"{len(transformed.train):,}")
    test.metric("Test messages", f"{len(transformed.test):,}")
    vocabulary.metric("Words in the vocabulary", f"{transformed.n_words:,}")
    st.write(
        "The labels become numbers (spam = 1, ham = 0). The messages are split so the model "
        "can be tested on messages it has never seen, with the same share of spam in both "
        "parts. Then TF-IDF turns every message into a row of numbers, one per vocabulary "
        "word. A word gets a high number when it appears in the message but is rare overall."
    )
    st.write("For example, this message:")
    st.info(SPAM_EXAMPLE)
    st.write("becomes these numbers (every other vocabulary word is 0):")
    weights = message_weights(transformed.vectorizer, clean_text(SPAM_EXAMPLE))
    st.dataframe(
        weights.rename(columns={"word": "Word", "tfidf_weight": "TF-IDF weight"}), hide_index=True
    )


def show_export_step(result: PipelineResult) -> None:
    """Step 7: the files that were written, with download buttons."""
    if not result.exported:
        st.info("Nothing was saved to disk in this run.")
    else:
        rows = []
        for path in result.exported.values():
            size_kb = path.stat().st_size / 1024 if path.is_file() else 0.0
            try:
                shown = path.resolve().relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                shown = str(path)
            rows.append({"File": shown, "Size (KB)": round(size_kb, 1)})
        st.write(f"{len(rows)} files were written:")
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    cleaned, summary = st.columns(2)
    cleaned.download_button(
        "Download the cleaned data (CSV)",
        data=table_to_csv_bytes(add_text_measures(result.clean)),
        file_name="cleaned_messages.csv",
        mime="text/csv",
    )
    summary.download_button(
        "Download the run summary",
        data=result.summary_text.encode("utf-8"),
        file_name="summary.md",
        mime="text/markdown",
    )


# --------------------------------------------------------------------------
# Tab 3: Model performance
# --------------------------------------------------------------------------


def render_model_tab(result: PipelineResult, threshold: float) -> None:
    """Evaluation on the held-out test set, at the threshold from the sidebar."""
    metrics = evaluate(result.transformed.y_test, result.test_probability, threshold)
    confusion = metrics["confusion"]

    st.write(
        "The model is **Multinomial Naive Bayes**. During training it counts how much each "
        "word is used in spam and in normal messages. For a new message it combines the "
        "evidence of all its words into one spam probability."
    )
    st.write(
        f"The scores below come from **{metrics['n_test']:,} test messages** the model never "
        f"saw during training, using the threshold set in the sidebar ({threshold:.0%})."
    )

    accuracy, precision, recall, f1 = st.columns(4)
    accuracy.metric(
        "Accuracy",
        f"{metrics['accuracy']:.1%}",
        help="Share of all test messages classified correctly.",
    )
    precision.metric(
        "Precision",
        f"{metrics['precision']:.1%}",
        help="Of the messages flagged as spam, the share that really were spam.",
    )
    recall.metric(
        "Recall",
        f"{metrics['recall']:.1%}",
        help="Of the real spam messages, the share that was caught.",
    )
    f1.metric(
        "F1 score", f"{metrics['f1']:.1%}", help="One number that balances precision and recall."
    )
    st.caption(
        f'For comparison: always answering "not spam" would reach {metrics["baseline_accuracy"]:.1%} '
        "accuracy while catching no spam at all."
    )

    with st.expander("How the scores are calculated"):
        show_formulas(confusion)

    st.pyplot(visualization.plot_confusion_matrix(confusion))

    if result.cross_validation:
        scores = result.cross_validation
        st.write(
            f"**Is the result stable?** Yes. Training and testing {scores['folds']} times on "
            f"different parts of the training set gave an F1 score of "
            f"{scores['f1']['mean']:.3f} on average, with a spread of only {scores['f1']['std']:.3f}."
        )

    st.pyplot(result.figures["spam_words"])
    st.caption(
        "Short pieces such as 'co', 'cs', '18' and '000' come from web addresses (.co.uk), "
        "'T&Cs', age notices (18+) and prize amounts (£1,000)."
    )

    errors = find_misclassified(result.transformed.test, result.test_probability, threshold)
    with st.expander(f"Messages the model got wrong ({len(errors):,})"):
        show_errors(errors)
    with st.expander("Limitations"):
        st.markdown(LIMITATIONS)


def show_formulas(confusion: dict[str, int]) -> None:
    """Write out each score as a fraction with the real counts filled in."""
    caught, false_alarms = confusion["true_spam"], confusion["false_spam"]
    missed, correct_normal = confusion["missed_spam"], confusion["true_ham"]
    total = caught + false_alarms + missed + correct_normal

    def percent(part: int, whole: int) -> str:
        """Format part out of whole as a percentage for LaTeX, such as 98.1\\%."""
        return rf"{part / whole * 100:.1f}\%" if whole else r"0\%"

    st.latex(
        r"\text{Accuracy} = \frac{\text{messages classified correctly}}{\text{all messages}}"
        rf" = \frac{{{caught} + {correct_normal}}}{{{total}}} = {percent(caught + correct_normal, total)}"
    )
    st.latex(
        r"\text{Precision} = \frac{\text{spam caught}}{\text{all messages flagged as spam}}"
        rf" = \frac{{{caught}}}{{{caught} + {false_alarms}}} = {percent(caught, caught + false_alarms)}"
    )
    st.latex(
        r"\text{Recall} = \frac{\text{spam caught}}{\text{all real spam}}"
        rf" = \frac{{{caught}}}{{{caught} + {missed}}} = {percent(caught, caught + missed)}"
    )
    st.latex(
        r"F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}"
    )


def show_errors(errors: pd.DataFrame) -> None:
    """List the test messages that were classified wrongly."""
    if errors.empty:
        st.write("None at this threshold.")
        return
    st.caption(
        "These are real messages from the test set. The dataset includes adult-content "
        "spam and some swearing, so those messages are hidden unless you tick the box."
    )
    show_all = st.checkbox("Also show messages that contain adult language", value=False)
    groups = (
        ("Normal messages wrongly flagged as spam", HAM),
        ("Spam messages that were missed", SPAM),
    )
    for title, true_label in groups:
        group = errors[errors[LABEL] == true_label]
        st.write(f"**{title} ({len(group):,})**")
        if len(group):
            messages = group[MESSAGE] if show_all else hide_sensitive(group[MESSAGE])[0]
            st.dataframe(
                pd.DataFrame({"Spam probability": group["spam_probability"], "Message": messages}),
                hide_index=True,
            )


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------


def main() -> None:
    """Build the page."""
    st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")
    try:
        config = get_config()
    except SpamDetectorError as error:
        st.error(f"Configuration problem. {error}")
        st.stop()

    result, threshold = choose_model(config)

    st.title("SMS Spam Detector")
    st.write(
        f"Type a text message or upload a file of messages. A Naive Bayes model trained on "
        f"{len(result.transformed.train):,} labelled SMS messages tells you which ones are spam "
        "and which words gave them away."
    )

    check_tab, workflow_tab, model_tab = st.tabs(
        ["Check messages", "Data workflow", "Model performance"]
    )
    with check_tab:
        render_check_tab(result, threshold, config)
    with workflow_tab:
        render_workflow_tab(result)
    with model_tab:
        render_model_tab(result, threshold)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # last line of defence: log the details, show a calm message
        logger.exception("Unexpected error in the app")
        st.error("Something unexpected went wrong. The details were written to the log.")
