# SMS Spam Detector

**ARTI303 Programming for Artificial Intelligence, Final Project**
Use case: Personal Productivity (filtering unwanted messages)

Type a text message, or upload a file of messages, and the app tells you which
ones are spam and which words gave them away. Behind the app is a complete,
reproducible data workflow and a Naive Bayes model built from 5,160 real SMS
messages: 4,128 to learn from and 1,032 kept aside for testing. On those
unseen test messages the model is right 98.1% of the time and catches 88.3%
of the spam.

![The app checking one message](docs/images/app_check_message.png)

## Contents

- [Quick start](#quick-start)
- [What the app does](#what-the-app-does)
- [Project structure](#project-structure)
- [The data workflow](#the-data-workflow)
- [The AI model and its evaluation](#the-ai-model-and-its-evaluation)
- [Configuration](#configuration)
- [Example inputs and expected behaviour](#example-inputs-and-expected-behaviour)
- [Tests](#tests)
- [Dataset and licence](#dataset-and-licence)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [Team](#team)

## Quick start

You need Python 3.9 or newer.

```bash
git clone https://github.com/Salam-ALsaour/ARTI-303-Project.git
cd ARTI-303-Project

python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at http://localhost:8501. The first start takes
a second or two while the workflow runs and the model trains. Nothing has to
be downloaded: the dataset is in the repository.

Other things you can run from the project folder:

| Command | What it does |
| --- | --- |
| `python run_pipeline.py` | Runs the whole workflow, prints a summary and writes the results to `outputs/` |
| `python run_pipeline.py --message "Win a free prize, call now"` | Same, then classifies one message in the terminal |
| `python scripts/compare_alphas.py` | Reproduces the comparison that was used to choose the model setting |
| `python -m pytest` | Runs the 145 tests |

## What the app does

The app has three tabs.

**1. Check messages.** Type or paste one message and see the verdict, the spam
probability and a chart of the words that moved the result. The two example
buttons put a random real spam or normal message from the dataset in the box,
a different one on every click. Or upload a file of messages (`.csv`, `.tsv`
or `.txt`) to check them all at once, see a chart of the results and download
them as CSV. Click a row of the results table to see the words behind that
message's score.

**2. Data workflow.** Shows the eight processing steps one by one, with the
real numbers from the current run: what was loaded, what validation found,
what cleaning removed, the statistics and charts, how text becomes numbers,
and which files were exported.

**3. Model performance.** Accuracy, precision, recall and F1 on the test set,
the confusion matrix, the words the model relies on, the messages it got
wrong and its limitations.

In the sidebar you can move the **spam threshold** and watch the verdicts and
scores change, or train the model on **your own labelled file** instead of
the built-in dataset.

| Checking a file | The workflow, step by step | Model performance |
| --- | --- | --- |
| ![Checking a file](docs/images/app_check_file.png) | ![Workflow tab](docs/images/app_workflow.png) | ![Model tab](docs/images/app_model.png) |

## Project structure

```
.
├── app.py                     Streamlit interface (entry point)
├── run_pipeline.py            Command-line entry point
├── config.example.yaml        All settings, with comments
├── requirements.txt
├── spam_detector/             The reusable package
│   ├── config.py              Reads and checks the configuration
│   ├── logging_setup.py       Console and file logging
│   ├── exceptions.py          Error types with readable messages
│   ├── schema.py              Column names, labels, accepted spellings
│   ├── data_loader.py         Step 1  Load
│   ├── validation.py          Step 2  Validate
│   ├── cleaning.py            Step 3  Clean
│   ├── exploration.py         Step 4  Explore
│   ├── visualization.py       Step 5  Visualize
│   ├── transform.py           Step 6  Transform
│   ├── model.py               The AI part: train, evaluate, predict, explain
│   ├── export.py              Step 7  Export
│   ├── summary.py             Step 8  Summary
│   ├── pipeline.py            Runs the steps in order
│   └── content_filter.py      Hides adult-language examples on screen
├── scripts/
│   └── compare_alphas.py      How the smoothing value was chosen
├── data/
│   ├── raw/SMSSpamCollection.tsv   The dataset (see data/README.md)
│   └── samples/               Example inputs, valid and invalid
├── tests/                     145 tests (pytest)
└── docs/
    ├── AI_USAGE_REPORT.md     Required record of AI assistance
    ├── SMS_Spam_Detector_Report.pdf / .docx   The project report
    ├── SMS_Spam_Detector_Presentation.pptx / .pdf   The slides
    └── images/                Screenshots and charts used in this README
```

Each workflow step is one module with the same name, so the file list reads
like the workflow. `pipeline.py` calls them in order, and both `app.py` and
`run_pipeline.py` call `pipeline.py`, so the app and the command line always
do exactly the same thing.

## The data workflow

The numbers in the last column are from the bundled dataset.

| Step | Module | What happens | On the bundled data |
| --- | --- | --- | --- |
| 1. Load | `data_loader.py` | Reads the file into a table with the columns `label` and `message`. Handles CSV, tab-separated and plain-text files and several encodings. | 5,574 rows read |
| 2. Validate | `validation.py` | Checks that the needed columns exist and that there is enough data. Counts every problem, changes nothing. Stops with a clear message if the data is unusable. | Passed. Found 403 exact duplicates, 424 messages with extra spaces, 309 with HTML codes such as `&lt;`, 35 with invisible control characters |
| 3. Clean | `cleaning.py` | Removes rows with missing values, unknown labels or blank messages; turns HTML codes back into characters; repairs mis-encoded punctuation; collapses spaces; removes duplicates. | 5,160 rows kept, 414 duplicates removed, 553 messages tidied |
| 4. Explore | `exploration.py` | Class counts, message lengths, tell-tale signs and the most common words for each class. | 4,518 normal (87.6%), 642 spam (12.4%). Median length 52 characters for normal messages, 148 for spam |
| 5. Visualize | `visualization.py` | Draws the charts: class balance, message lengths, top words, confusion matrix, strongest spam words. | 5 charts |
| 6. Transform | `transform.py` | Turns labels into numbers, splits the data 80/20 (stratified) and turns text into TF-IDF numbers. The vocabulary is learned from the training part only. | 4,128 training and 1,032 test messages, 7,671 vocabulary words |
| AI model | `model.py` | Trains Multinomial Naive Bayes, cross-validates on the training part and evaluates on the test part. | See the next section |
| 7. Export | `export.py` | Writes the cleaned data (CSV), the charts (PNG), the model and the metrics (JSON). | 8 files in `outputs/` |
| 8. Summary | `summary.py` | Collects the key numbers of every step into `summary.json` and `summary.md`. | 2 files in `outputs/` |

**How the steps were adapted to text data.** The dataset has only two
columns, so validation and cleaning focus on the text itself (encoding
damage, HTML codes, spacing, duplicates) instead of numeric ranges or
outliers. "Transform" means turning words into numbers with TF-IDF, where a
tabular project would scale or encode columns.

Validation counted 403 exact duplicates but cleaning removed 414. The 11
extra rows only became identical after their spacing and HTML codes were
tidied. Removing duplicates matters: without it the same message could sit in
both the training set and the test set and make the scores look better than
they are.

A few findings from the Explore step that explain why a simple model works:

| The message contains | Normal messages | Spam messages |
| --- | --- | --- |
| A number with 5 or more digits | 0.1% | 76.5% |
| A word in CAPITALS (3+ letters) | 6.4% | 69.2% |
| A currency sign (£ $ €) | 0.4% | 33.3% |
| A web link | 0.0% | 13.7% |

![Message lengths](docs/images/chart_message_lengths.png)

Spam piles up just under 160 characters, the size of a single SMS: more than
a third of the spam messages are 150 to 160 characters long.

## The AI model and its evaluation

**The task** is classification: decide whether a message is spam or not.

**The method** is Multinomial Naive Bayes on TF-IDF word weights, from
scikit-learn. During training the model counts how much each word is used in
spam and in normal messages. For a new message it combines the evidence of
all its words into one spam probability, and the message is flagged when that
probability reaches the threshold (0.5 by default).

**Why this method.** It is a classic for text, trains in milliseconds on a
laptop, needs no GPU or internet, and every decision can be explained by
listing the words behind it. The app does exactly that for every message.

### Results on the test set

The test set is 1,032 messages (128 spam) that were set aside before training.

| Score | Model | Always answering "not spam" |
| --- | --- | --- |
| Accuracy | 98.1% | 87.6% |
| Precision | 95.8% | (flags nothing) |
| Recall | 88.3% | 0% |
| F1 | 91.9% | 0% |

Because only one message in eight is spam, a "model" that never flags
anything already reaches 87.6% accuracy. That is why precision and recall are
reported as well:

$$\text{Precision} = \frac{\text{spam caught}}{\text{all messages flagged as spam}} = \frac{113}{113 + 5} = 95.8\%$$

$$\text{Recall} = \frac{\text{spam caught}}{\text{all real spam}} = \frac{113}{113 + 15} = 88.3\%$$

![Confusion matrix](docs/images/chart_confusion_matrix.png)

**Is it stable?** Five-fold cross-validation on the training set gives
F1 = 0.933 with a standard deviation of 0.015, close to the test result
(0.919). Results are the same on every run because the split uses a fixed
random seed.

### How the smoothing value was chosen

Naive Bayes has one main setting, the smoothing value alpha. With
scikit-learn's default (1.0) the model was too cautious: it never raised a
false alarm but caught only 59% of the spam. `scripts/compare_alphas.py`
compares six values using cross-validation on the training set only, so the
test set plays no part in the choice:

| alpha | Precision | Recall | F1 |
| --- | --- | --- | --- |
| 1.0 (default) | 1.000 | 0.588 | 0.739 |
| 0.5 | 1.000 | 0.737 | 0.849 |
| 0.2 | 0.993 | 0.846 | 0.914 |
| **0.1 (chosen)** | **0.991** | **0.881** | **0.933** |
| 0.05 | 0.989 | 0.887 | 0.935 |
| 0.01 | 0.981 | 0.899 | 0.938 |

Recall climbs steeply down to 0.1 and then flattens, while precision starts
to slip. Below 0.1 the gain in F1 is smaller than its spread across folds
(about 0.015), so 0.1 was kept.

![Alpha comparison](docs/images/chart_alpha_comparison.png)

### What the model looks at

![Strongest spam words](docs/images/chart_spam_words.png)

The short pieces come from typical spam content: `co` from web addresses
ending in .co.uk, `cs` from "T&Cs", `18` from age notices, `150p` from
premium-rate prices, and `1000`, `500`, `000` from prize amounts.

### Error analysis

At the default threshold the model makes 20 mistakes on the test set.

- **5 normal messages were flagged.** Most are short, and each contains words
  that are more common in spam than in normal messages. The clearest case is
  "Nokia phone is lovly..", which scores 90%: in the cleaned data "nokia"
  appears in 41 spam messages, mostly offers of free or new phones, and in
  only 2 normal ones.
- **15 spam messages were missed.** Five are adult chat-line adverts written
  like a personal message, with almost none of the usual spam vocabulary.
  Others are also conversational, for example "You have 1 new message. Please
  call 08718738034." The phone number is the give-away, but every number is a
  different "word", so the model cannot learn from it.

The app lists all of these messages in the Model performance tab. Messages
with adult language are hidden there unless you tick a box.

## Configuration

All settings are in [`config.example.yaml`](config.example.yaml), with a
comment on each. The project runs with that file as it is. To change
something, copy it to `config.yaml` and edit the copy; `config.yaml` is picked
up automatically.

| Setting | Default | Meaning |
| --- | --- | --- |
| `data.raw_path` | `data/raw/SMSSpamCollection.tsv` | The training data |
| `data.max_upload_mb` | 5 | Largest upload the app accepts |
| `data.max_message_chars` | 1000 | Longest single message the app accepts |
| `cleaning.remove_duplicates` | true | Remove repeated messages before training |
| `features.ngram_max` | 1 | 1 = single words, 2 = also word pairs |
| `features.min_df` | 1 | Ignore words seen in fewer training messages than this |
| `features.max_features` | null | Keep only the N most frequent words |
| `model.alpha` | 0.1 | Naive Bayes smoothing |
| `model.threshold` | 0.5 | Spam probability at which a message is flagged |
| `model.test_size` | 0.2 | Share of the data kept for testing |
| `model.random_state` | 42 | Seed that makes every run identical |
| `model.cv_folds` | 5 | Folds for cross-validation |
| `outputs.directory` | `outputs` | Where the Export step writes |
| `logging.level` / `logging.file` | INFO / `logs/app.log` | How much to log, and where |

A misspelled setting or a value out of range stops the program with a message
that names the setting, for example
`Setting 'model.threshold' must be less than 1, but it is 7.`

**Logging.** Every step writes a line to the console and to `logs/app.log`.
Message texts are never logged, only counts and file names.

**Error handling.** Problems the project expects (missing file, wrong file
type, no message column, too little data, bad configuration) raise one of
the error types in `exceptions.py`. The app and the command line catch them
and show the message, so a user never sees a Python traceback.

## Example inputs and expected behaviour

The files are in [`data/samples/`](data/samples). In the app, messages are
checked in the **Check messages** tab and training files are uploaded in the
**sidebar**.

| Input | Expected behaviour |
| --- | --- |
| Button "Try a spam example" | A random real spam message from the dataset is put in the box and checked: almost always verdict **Spam**, with a chart of the words that point to spam. Every click shows a different message |
| Button "Try a normal example" | The same with a random real normal message: almost always verdict **Not spam** |
| Clicking a row of the file results | The message, its verdict and the chart of its words appear under the table |
| `sample_messages.csv` | 14 messages checked, 6 flagged. The first twelve alternate spam and normal and are all classified correctly. The last two are modern scams (a parcel link and a "new number" message) that the model misses; see [Limitations](#limitations) |
| `sample_messages.txt` (one message per line) | 5 messages checked, 2 flagged |
| `messy_messages.csv` | 2 rows without a message are skipped, the issues found are listed, 5 messages checked, 2 flagged |
| `sample_labeled.csv` as training file | The whole workflow runs again on these 30 messages and all three tabs update |
| Empty text box, then "Check message" | Warning: "Please type a message first." |
| `?!?!` | Warning: "This message has no letters or numbers, so there is nothing to check." |
| A message longer than 1,000 characters | Warning that states the length and the limit |
| A message in Arabic | A verdict plus a note that the model does not know any word in it |
| `invalid_empty.csv` | Error: "'invalid_empty.csv' is empty." |
| `invalid_missing_column.csv` | Error: "No message column found ... Columns found: id, comment." |
| `invalid_too_few_labeled.csv` as training file | Error: "Training needs at least 10 usable messages of each kind, but the file has 2 normal (ham) and 1 spam." The built-in dataset stays in use |
| A CSV row with more values than columns | Error that names the row and suggests quoting messages that contain commas |

The upload boxes only accept `.csv`, `.tsv` and `.txt` files of up to 5 MB.

![Invalid input handled](docs/images/app_invalid_input.png)

## Tests

```bash
python -m pytest
```

145 tests run in about 30 seconds. They use the real dataset, not mocks.

| File | What it checks |
| --- | --- |
| `test_config.py` | Defaults, overrides, and that wrong settings are rejected by name |
| `test_data_loader.py` | The dataset matches its published figures; file layouts, encodings and broken files |
| `test_validation.py` | Every kind of issue is counted; unusable data is reported with a reason |
| `test_cleaning.py` | Text tidying, duplicate removal, and that every removed row is counted once |
| `test_exploration_and_charts.py` | Statistics and charts |
| `test_transform_and_model.py` | The split is stratified and leak-free; metrics against a hand-checked example; predictions, explanations, saving and loading |
| `test_pipeline.py` | The full run writes every output; every file in `data/samples/` behaves as documented above; the command line |
| `test_app.py` | The Streamlit app itself: valid input, invalid input, the threshold slider, the random examples |
| `test_content_filter.py` | Adult-language examples stay hidden by default |

The suite passed on Python 3.9, 3.10 and 3.11 with the oldest supported
libraries (Streamlit 1.30, pandas 2.0, scikit-learn 1.3) and on Python 3.12
and 3.13 with the newest ones (Streamlit 1.67, pandas 3, scikit-learn 1.9),
with identical results in every one of these environments. After the random
examples and the clickable results table were added, it was run again on
Python 3.11 with the oldest libraries and on Python 3.13 with Streamlit 1.68:
145 passed in both.

Clicking a row of the results table needs Streamlit 1.35 or newer. With an
older version the app shows a drop-down list under the table instead.

## Dataset and licence

**SMS Spam Collection** by Tiago A. Almeida and José María Gómez Hidalgo:
5,574 English SMS messages labelled ham (4,827) or spam (747).

- Source: UCI Machine Learning Repository,
  https://archive.ics.uci.edu/dataset/228/sms+spam+collection
  (DOI [10.24432/C5CC84](https://doi.org/10.24432/C5CC84))
- Also on Kaggle: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), as
  stated on the UCI page. It allows sharing and adapting with credit, which
  is why the file can be included in this repository.

[`data/README.md`](data/README.md) has the full citation, how the file was
obtained and checked, and the data's known quirks.

## Limitations

- **Old, English-only data.** The collection was published in 2011 and its
  messages come mostly from the UK and Singapore. The model does not
  understand other languages: an Arabic message gets the base rate of 12.5%
  because none of its words are in the vocabulary.
- **Newer scams are missed.** "Your parcel is waiting. Confirm delivery here:
  http://bit.ly/x1" scores 43% and is not flagged. "Hi mum, I lost my phone,
  this is my new number. Can you send me money today?" scores under 1%.
  Messages like these were not in the training data.
- **Single words only.** Word order, the sender and where a link leads are
  ignored. Words the model never saw have no influence.
- **Few spam examples.** 642 spam messages after cleaning, so rarer kinds of
  spam were seen only a handful of times.
- **Mistakes in both directions.** On the test set 15 of 128 spam messages
  (12%) get through and 5 of 904 normal messages (0.6%) are flagged. Lowering
  the threshold catches more spam at the cost of more false alarms.
- **The probability is a rough score.** Naive Bayes tends to push its answers
  toward 0% or 100%. Read the number as "how spam-like", not as an exact
  chance.
- **Marketing is a grey area.** "50% off all pizzas this weekend only! Order
  now at www.pizzaplace.com" scores 75%. Whether that is spam depends on
  whether you asked for it, which the model cannot know.
- **A course project, not a security product.** Do not rely on it to protect
  a real inbox.

## Acknowledgements

- Dataset: Almeida, T. A. and Gómez Hidalgo, J. M. (2011), SMS Spam Collection,
  UCI Machine Learning Repository, CC BY 4.0.
- Libraries: Streamlit, pandas, NumPy, scikit-learn, matplotlib, PyYAML,
  joblib, pytest.
- **AI assistance:** this project was developed with the help of Claude
  (Anthropic). What the AI produced, how it was checked and what the team did
  themselves is recorded in [`docs/AI_USAGE_REPORT.md`](docs/AI_USAGE_REPORT.md).

## Team

| Name | Student ID | Contribution |
| --- | --- | --- |
| Rakan Alzahrani | 2250000631 | Problem definition and existing solutions (presents slides 2 to 4) |
| Abdullah Abalhareth | 2250005266 | Dataset, validation and cleaning: `data_loader.py`, `validation.py`, `cleaning.py` (slides 5 to 7) |
| Salam Alsaour | 2250009168 | AI method, results and error analysis: `transform.py`, `model.py`, `scripts/compare_alphas.py` (slides 8 to 11) |
| Ali alghafly | 2250002460 | Streamlit app `app.py` and the live demo (slide 12) |
| Ahmed Kanaan | 2250009170 | Code quality, tests and limitations: `tests/`, configuration, logging (slides 13 and 14) |
