"""Show how the smoothing value (alpha) was chosen.

Run from the project folder:
    python scripts/compare_alphas.py

For each candidate alpha the script runs 5-fold cross-validation on the
training set only (the test set is never used for this choice) and prints
the average scores. It also saves the table and a chart to the output folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow "python scripts/compare_alphas.py" from the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spam_detector.cleaning import clean_messages  # noqa: E402
from spam_detector.config import load_config  # noqa: E402
from spam_detector.data_loader import load_dataset  # noqa: E402
from spam_detector.exceptions import SpamDetectorError  # noqa: E402
from spam_detector.export import save_table  # noqa: E402
from spam_detector.model import cross_validate_model  # noqa: E402
from spam_detector.schema import LABEL, MESSAGE  # noqa: E402
from spam_detector.transform import encode_labels, split_train_test  # noqa: E402
from spam_detector.validation import validate_messages  # noqa: E402
from spam_detector.visualization import plot_alpha_comparison  # noqa: E402

CANDIDATE_ALPHAS = (1.0, 0.5, 0.2, 0.1, 0.05, 0.01)


def compare_alphas(alphas: tuple[float, ...] = CANDIDATE_ALPHAS) -> pd.DataFrame:
    """Cross-validate every alpha on the training set and return one row per value."""
    config = load_config()
    raw = load_dataset(config.raw_data_path)
    validate_messages(raw).raise_if_invalid()
    clean, _ = clean_messages(raw, config.cleaning.remove_duplicates)
    train, _ = split_train_test(clean, config.model.test_size, config.model.random_state)
    labels = encode_labels(train[LABEL])

    rows = []
    for alpha in alphas:
        scores = cross_validate_model(train[MESSAGE], labels, config, alpha=alpha)
        if scores is None:
            raise SpamDetectorError("Not enough training messages for cross-validation.")
        rows.append(
            {
                "alpha": alpha,
                "accuracy": round(scores["accuracy"]["mean"], 4),
                "precision": round(scores["precision"]["mean"], 4),
                "recall": round(scores["recall"]["mean"], 4),
                "f1": round(scores["f1"]["mean"], 4),
                "f1_std": round(scores["f1"]["std"], 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    """Print the comparison and save it next to the other outputs."""
    try:
        config = load_config()
        table = compare_alphas()
        config.output_dir.mkdir(parents=True, exist_ok=True)
        save_table(table, config.output_dir / "alpha_comparison.csv")
        figure = plot_alpha_comparison(table, chosen_alpha=config.model.alpha)
        figure.savefig(config.output_dir / "alpha_comparison.png", dpi=160, facecolor="white")
    except (SpamDetectorError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(table.to_string(index=False))
    print(f"\nSaved alpha_comparison.csv and alpha_comparison.png to {config.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
