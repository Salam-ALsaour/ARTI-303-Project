"""Tests for step 6, Transform, and for the AI model."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from spam_detector.exceptions import DataValidationError, ModelError
from spam_detector.model import (
    SpamClassifier,
    cross_validate_model,
    evaluate,
    find_misclassified,
    labels_from_probability,
    train_classifier,
)
from spam_detector.transform import encode_labels, message_weights, split_train_test, transform

OBVIOUS_SPAM = "Congratulations! You have won a £1000 cash prize. Call 09061701461 now to claim"
OBVIOUS_HAM = "Hey, are we still meeting for lunch tomorrow at 1?"


# ----------------------------------------------------------------- Transform


def test_labels_become_numbers():
    assert encode_labels(pd.Series(["ham", "spam", "ham"])).tolist() == [0, 1, 0]


def test_split_is_stratified_repeatable_and_has_no_overlap(pipeline_result, config):
    clean = pipeline_result.clean
    train, test = split_train_test(clean, config.model.test_size, config.model.random_state)
    again_train, again_test = split_train_test(
        clean, config.model.test_size, config.model.random_state
    )

    assert len(train) + len(test) == len(clean)
    assert len(test) == round(len(clean) * config.model.test_size)
    assert train.equals(again_train) and test.equals(again_test)
    # Same share of spam in both parts (to within half a percentage point).
    spam_share = lambda frame: (frame["label"] == "spam").mean()  # noqa: E731
    assert abs(spam_share(train) - spam_share(test)) < 0.005
    # Duplicates were removed, so no message can be in both parts.
    assert not set(train["message"]) & set(test["message"])


def test_vocabulary_is_learned_from_the_training_messages_only(config):
    frame = pd.DataFrame(
        {
            "label": ["ham"] * 20 + ["spam"] * 20,
            "message": [f"hello friend number{i}" for i in range(20)]
            + [f"win prize number{i}" for i in range(20, 40)],
        },
        dtype=object,
    )
    result = transform(frame, config)
    vocabulary = set(result.vectorizer.get_feature_names_out())
    words_only_in_test = {
        word for message in result.test["message"] for word in message.split()
    } - {word for message in result.train["message"] for word in message.split()}
    assert words_only_in_test  # each message has its own "numberN" word
    assert not words_only_in_test & vocabulary
    assert result.X_train.shape == (len(result.train), result.n_words)
    assert result.X_test.shape == (len(result.test), result.n_words)


def test_transform_refuses_data_that_cannot_be_split(config):
    frame = pd.DataFrame({"label": ["ham", "spam"], "message": ["hello", "win"]}, dtype=object)
    with pytest.raises(DataValidationError, match="too few messages"):
        transform(frame, config)


def test_message_weights_lists_the_known_words_of_a_message(pipeline_result):
    weights = message_weights(pipeline_result.transformed.vectorizer, "free prize zzzunknownzzz")
    assert set(weights["word"]) == {"free", "prize"}
    assert (weights["tfidf_weight"] > 0).all()


# ----------------------------------------------------------------- Evaluation


def test_evaluate_on_a_hand_checked_example():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    probability = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1])
    metrics = evaluate(y_true, probability, threshold=0.5)
    assert metrics["confusion"] == {
        "true_ham": 4,
        "false_spam": 1,
        "missed_spam": 1,
        "true_spam": 2,
    }
    assert metrics["accuracy"] == pytest.approx(6 / 8)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["baseline_accuracy"] == pytest.approx(5 / 8)


def test_evaluate_when_nothing_is_flagged():
    metrics = evaluate(np.array([1, 0, 0]), np.array([0.1, 0.1, 0.1]), threshold=0.5)
    assert metrics["precision"] == 0.0 and metrics["recall"] == 0.0


def test_threshold_is_inclusive():
    assert labels_from_probability([0.49, 0.5, 0.51], 0.5).tolist() == ["ham", "spam", "spam"]


def test_model_beats_the_baseline_on_unseen_messages(pipeline_result):
    metrics = pipeline_result.metrics
    assert metrics["n_test"] == 1032
    assert metrics["accuracy"] > 0.97
    assert metrics["precision"] > 0.93
    assert metrics["recall"] > 0.85
    assert metrics["accuracy"] > metrics["baseline_accuracy"] + 0.08
    confusion = metrics["confusion"]
    assert sum(confusion.values()) == metrics["n_test"]


def test_cross_validation_agrees_with_the_test_set(pipeline_result):
    scores = pipeline_result.cross_validation
    assert scores["folds"] == 5
    assert abs(scores["f1"]["mean"] - pipeline_result.metrics["f1"]) < 0.05
    assert scores["f1"]["std"] < 0.05


def test_cross_validation_is_skipped_when_a_class_is_too_small(config):
    messages = pd.Series(["hello"] * 10 + ["win"] * 2)
    labels = np.array([0] * 10 + [1] * 2)
    assert cross_validate_model(messages, labels, config) is None


def test_misclassified_table_matches_the_confusion_counts(pipeline_result):
    confusion = pipeline_result.metrics["confusion"]
    errors = pipeline_result.misclassified
    assert len(errors) == confusion["false_spam"] + confusion["missed_spam"]
    assert (errors["label"] != errors["predicted"]).all()
    assert (errors["label"] == "ham").sum() == confusion["false_spam"]


def test_fewer_messages_are_flagged_at_a_higher_threshold(pipeline_result):
    test, probability = pipeline_result.transformed.test, pipeline_result.test_probability
    strict = find_misclassified(test, probability, threshold=0.9)
    loose = find_misclassified(test, probability, threshold=0.1)
    assert (strict["label"] == "ham").sum() <= (loose["label"] == "ham").sum()
    assert (strict["label"] == "spam").sum() >= (loose["label"] == "spam").sum()


def test_training_needs_both_classes(pipeline_result):
    transformed = pipeline_result.transformed
    only_ham = np.zeros(transformed.X_train.shape[0], dtype=int)
    with pytest.raises(ModelError, match="both spam and normal"):
        train_classifier(transformed.X_train, only_ham, alpha=0.1)


# ----------------------------------------------------------------- Predictions


def test_obvious_messages_are_classified_correctly(pipeline_result):
    predictions = pipeline_result.classifier.predict([OBVIOUS_SPAM, OBVIOUS_HAM])
    assert predictions["prediction"].tolist() == ["spam", "ham"]
    assert predictions.loc[0, "spam_probability"] > 0.95
    assert predictions.loc[1, "spam_probability"] < 0.05


def test_prediction_threshold_can_be_overridden(pipeline_result):
    classifier = pipeline_result.classifier
    assert classifier.predict([OBVIOUS_HAM], threshold=0.0001)["prediction"].tolist() == ["spam"]
    assert classifier.predict([OBVIOUS_SPAM], threshold=1.0)["prediction"].tolist() == ["ham"]


def test_new_messages_are_cleaned_like_the_training_data(pipeline_result):
    classifier = pipeline_result.classifier
    tidy = classifier.spam_probability(["Win a free prize & claim now"])
    untidy = classifier.spam_probability(["  Win a   free prize &amp; claim now  "])
    assert tidy == pytest.approx(untidy)


def test_unknown_words_fall_back_to_the_share_of_spam_in_training(pipeline_result):
    classifier = pipeline_result.classifier
    probability = classifier.spam_probability(["zzzqqq xxxyyy"])[0]
    assert probability == pytest.approx(pipeline_result.transformed.y_train.mean(), abs=1e-6)
    assert classifier.explain("zzzqqq xxxyyy").empty


def test_predicting_nothing_returns_an_empty_table(pipeline_result):
    assert pipeline_result.classifier.predict([]).empty


def test_explanation_names_the_spam_words(pipeline_result):
    explanation = pipeline_result.classifier.explain(OBVIOUS_SPAM)
    weights = dict(zip(explanation["word"], explanation["weight"]))
    assert weights["prize"] > 0 and weights["claim"] > 0
    assert set(weights) <= {
        "congratulations",
        "you",
        "have",
        "won",
        "1000",
        "cash",
        "prize",
        "call",
        "09061701461",
        "now",
        "to",
        "claim",
    }
    assert explanation["weight"].is_monotonic_decreasing


def test_strongest_spam_words_are_ranked(pipeline_result):
    words = pipeline_result.classifier.strongest_spam_words(10)
    assert len(words) == 10
    assert words["spam_ratio"].is_monotonic_decreasing
    assert {"claim", "prize"} <= set(words["word"])


def test_saved_model_gives_identical_predictions(pipeline_result, tmp_path):
    path = pipeline_result.classifier.save(tmp_path / "models" / "model.joblib")
    restored = SpamClassifier.load(path)
    messages = [OBVIOUS_SPAM, OBVIOUS_HAM, "call me later"]
    assert restored.spam_probability(messages) == pytest.approx(
        pipeline_result.classifier.spam_probability(messages)
    )
    assert restored.threshold == pipeline_result.classifier.threshold


def test_loading_a_missing_or_broken_model_is_explained(tmp_path):
    with pytest.raises(ModelError, match="No saved model"):
        SpamClassifier.load(tmp_path / "missing.joblib")
    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"this is not a model")
    with pytest.raises(ModelError, match="Could not load"):
        SpamClassifier.load(broken)


def test_smaller_alpha_catches_more_spam(pipeline_result, config):
    """The reason alpha was lowered from scikit-learn's default of 1.0 to 0.1."""
    transformed = pipeline_result.transformed
    recalls = {}
    for alpha in (1.0, 0.1):
        settings = dataclasses.replace(config, model=dataclasses.replace(config.model, alpha=alpha))
        scores = cross_validate_model(transformed.train["message"], transformed.y_train, settings)
        recalls[alpha] = scores["recall"]["mean"]
    assert recalls[0.1] > recalls[1.0] + 0.2
