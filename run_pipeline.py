"""Run the whole workflow from the command line.

Examples:
    python run_pipeline.py
    python run_pipeline.py --message "You have won a free prize, call now"
    python run_pipeline.py --data data/samples/sample_labeled.csv --no-save

The script loads the data, validates and cleans it, explores it, draws the
charts, trains and evaluates the model, saves everything to the output folder
and prints a summary. It exits with code 1 and a readable message when
something is wrong with the data or the configuration.
"""

from __future__ import annotations

import argparse
import sys

from spam_detector.config import load_config
from spam_detector.exceptions import SpamDetectorError
from spam_detector.logging_setup import setup_logging
from spam_detector.pipeline import run_pipeline


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """Describe and read the command-line options."""
    parser = argparse.ArgumentParser(description="Train and evaluate the SMS spam detector.")
    parser.add_argument(
        "--config",
        help="path of a YAML configuration file (default: config.yaml, then config.example.yaml)",
    )
    parser.add_argument("--data", help="labelled data file to use instead of the bundled dataset")
    parser.add_argument(
        "--message", help="after training, classify this one message and print the result"
    )
    parser.add_argument(
        "--no-save", action="store_true", help="do not write any files to the output folder"
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    """Run the workflow and return the process exit code (0 = success)."""
    options = parse_arguments(arguments)
    try:
        config = load_config(options.config)
    except SpamDetectorError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    logger = setup_logging(config.logging.level, config.log_file)
    try:
        result = run_pipeline(config, data_path=options.data, save=not options.no_save)
    except SpamDetectorError as error:
        logger.error("Stopped: %s", error)
        return 1

    print()
    print(result.summary_text)
    if options.message is not None:
        prediction = result.classifier.predict([options.message]).iloc[0]
        verdict = "SPAM" if prediction["prediction"] == "spam" else "not spam"
        print(f"Message: {options.message!r}")
        print(f"Result:  {verdict} (spam probability {prediction['spam_probability']:.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
