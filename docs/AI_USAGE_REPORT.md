# AI Usage Report

**Project:** SMS Spam Detector (ARTI303 final project)
**Log written:** 30 November 2026, at the end of the AI session described below

This report is required by the project guidelines: tool names, prompt log,
generated assistance, evidence of verification and corrections, and a
statement of what was implemented independently.

Sections 1 to 4 were written by the AI tool itself and describe what happened
in the session. **Sections 5 and 6 are for the team** and must be completed
before submission.

## 1. Tools used

| Tool | Version | How it was used |
| --- | --- | --- |
| Claude (Anthropic), in the Claude app | Claude Fable 5.2 for all the work below. One earlier question was answered by Claude Opus 5.5 | One long session in which the assistant chose the topic, wrote and ran the code, and drafted the documents |

No other AI tool was used. No pretrained model or AI API is part of the
application: the spam classifier is trained from scratch on the dataset every
time the workflow runs.

## 2. Prompt log

The whole project came from one conversation on 30 November 2026. The
prompts below are quoted exactly as the team member typed them.

| No. | Prompt | What the AI did in response |
| --- | --- | --- |
| 1 | "when is the deadline" (with the project guidelines PDF attached) | Read the PDF and answered that it gives no deadline: section 6 says deadlines are announced separately by the instructor |
| 2 | "claude this is the only file I have about the project, may you do everything for me about it from github repositary to report to presentaion?" | Read the full guidelines and asked three questions before starting: which topic, how to deliver the repository, and who is in the group |
| 3 | Answer about the topic: "give me another one thats easier to explain and do nothing too complicated" | Proposed SMS spam detection under the Personal Productivity use case and started building |
| 4 | Answer about the repository: "I'll create an empty repo" | Prepared the project as a Git repository to push once the empty repository exists |
| 5 | Answer about the group members: "Leave blanks for now" | Left marked placeholders for names, IDs and contributions |

After prompt 5 the assistant worked on its own, without further prompts,
until everything listed in section 3 existed.

## 3. What the AI generated

Everything in the repository at the time of this log was produced by the AI:

| Area | Files |
| --- | --- |
| Topic and design | The choice of topic, dataset, method (TF-IDF with Multinomial Naive Bayes) and project structure |
| Application code | `app.py`, `run_pipeline.py`, every module in `spam_detector/`, `scripts/compare_alphas.py` |
| Configuration | `config.example.yaml`, `requirements.txt`, `pytest.ini`, `.streamlit/config.toml`, `.gitignore` |
| Tests | Everything in `tests/` (141 tests) |
| Example inputs | Everything in `data/samples/` (messages invented by the AI, not taken from the dataset) |
| Documentation | `README.md`, `data/README.md`, this report, all docstrings and comments |
| Results | The screenshots and charts in `docs/images/`, produced by running the code |
| Other deliverables | First drafts of the project report and of the presentation slides |

The dataset is not AI-generated. It is the public SMS Spam Collection; the AI
downloaded a copy and checked it against the figures published by its source
(see `data/README.md`).

## 4. Verification and corrections made during the AI session

The assistant ran the code as it wrote it. These are the checks it made and
the problems it found and corrected.

### Checks

| What was checked | How | Result |
| --- | --- | --- |
| The dataset copy is genuine | Compared message count, class counts and file size with the UCI page | 5,574 messages, 4,827 ham, 747 spam, 466.7 KB: all match |
| The licence allows including the file | Read the UCI dataset page | CC BY 4.0 |
| The code works | 141 automated tests, using the real dataset | All pass |
| It works on other versions | Ran the test suite in five environments: Python 3.9, 3.10 and 3.11 with the oldest supported libraries, Python 3.12 and 3.13 with the newest | 141 passed in each; the model's scores are identical in all five |
| The app works in a real browser | Started the app and operated it in headless Chrome: typed messages, uploaded valid and invalid files, opened every tab; also under the oldest supported Streamlit version | No errors; the screenshots in `docs/images/` come from this run |
| The numbers in the documents | Every figure in the README, the report and the slides was copied from the program's output, then compared again with a fresh run | See `outputs/summary.md` after running `python run_pipeline.py` |
| Facts about other spam filters and about the dataset | Read the source pages (UCI, Google, Apple, the Saudi communications regulator, the US FTC, scikit-learn) | Cited in the report |

### Problems found and corrected

| No. | Problem found | Correction |
| --- | --- | --- |
| 1 | Reading the dataset with pandas' default settings silently lost 2 of the 5,574 messages, because some messages contain quote marks | The loader now treats quote marks as normal characters; a test checks the count against the published figure |
| 2 | With scikit-learn's default smoothing (alpha = 1.0) the model caught only 59% of spam in cross-validation | Compared six values on the training data; 0.1 raises this to 88% with precision still at 99%. The comparison is reproducible with `scripts/compare_alphas.py` |
| 3 | A CSV whose messages contain commas without quotes was read without any error, but with the text cut off or shifted into the wrong column | Replaced the pandas reader with an explicit reader that checks every row and reports the row number; added tests |
| 4 | The table of misclassified messages showed adult-content spam from the dataset on screen | Added `content_filter.py`: such messages are hidden unless a box is ticked; added tests |
| 5 | The before/after examples in the Clean step could differ from run to run | Made the selection deterministic |
| 6 | On the message-length chart, the "median" label covered the tallest bar | The label is now placed on the emptier side of the line |
| 7 | An error on the command line was printed twice | Printed once |
| 8 | One app test used a test feature that does not exist in Streamlit 1.30 | Made the test work on old and new versions |
| 9 | One test expected 9 words in a sentence that has 8 | The test was wrong, not the code; corrected the test |
| 10 | The app said it accepts uploads of up to 5 MB while Streamlit's own limit showed 200 MB | Added `.streamlit/config.toml` so both limits agree |
| 11 | The error analysis said that every wrongly flagged message contains "a word seen almost only in spam". Listing the words behind each of the five showed that this holds for one of them ("nokia") | Reworded the README, the report and the slides to what the data shows: words that are more common in spam than in normal messages |
| 12 | Two helper functions lacked type hints and one lacked a docstring | Added them, so every function is documented and typed |

## 4b. Second AI session: 6 December 2026

A second, short session used Claude (Anthropic) in Claude Code, on the day of
submission. The prompts were written in Arabic; each is summarised in English.

| No. | Prompt (summary) | What the AI did in response |
| --- | --- | --- |
| 1 | Asked whether the project works, whether it is correct, how it works and what is left to do before submission | Installed the requirements, ran the 141 tests (all passed), ran `run_pipeline.py` on a spam and a normal message, explained the project, and listed what was missing: names, student IDs, contributions, the repository link and sections 5 and 6 of this report |
| 2 | Sent the course guidelines, the list of members with student IDs, and the report and slides; asked what to do and how to run the app locally | Compared every deliverable with the guidelines, re-checked two figures from the slides against a fresh run (lowering the threshold to 0.3 gives 9 missed spam and 8 false alarms; the "Sorry I missed your call" message is classified as normal), explained the local setup, and proposed dividing the project into six parts, one per member |
| 3 | Agreed to the division and asked the AI to fill in the names and push to GitHub | Filled in names, student IDs, contributions and the repository link in `README.md`, the report and the slides, added the report and slides to `docs/`, and added this section |
| 4 | Asked for the example buttons to show a different random spam or normal message on every click, and for a click on a row of the file results to show the word chart of that message | Changed `app.py`: the buttons now pick a random real message from the current training data, and the results table can be clicked (Streamlit 1.35 and newer; older versions get a drop-down list). Added `is_suitable_example` to `content_filter.py` because a first browser test showed a chat-line advert that the existing filter let through; dating and chat-line adverts are now never picked as examples. Added 4 tests |
| 5 | Asked to remove one member, who is no longer in the group, from the project, and asked whether the repository link is in the files | Removed the member from `README.md`, the report and the slides; their part (results and error analysis) moved to Salam Alsaour, together with the AI method. Confirmed the repository link is in the report, the slides and the README |

**Verification in this session.** The full suite (145 tests) was run on Python
3.13 with the newest libraries and on Python 3.11 with the oldest supported
ones (Streamlit 1.30, pandas 2.0, scikit-learn 1.3): all passed in both. The
app was also operated in headless Chrome on both Streamlit versions: three
clicks on each example button gave three different messages, and clicking the
third row of `sample_messages.csv` showed that message with its verdict and
word chart. The model, its settings and its scores were not changed.

## 5. How the team verified the AI output

*To be completed by the team. Record what you actually did, for example:*

- [ ] Installed the requirements on our own computers and ran `python -m pytest` (result: ...)
- [ ] Ran `streamlit run app.py` and tried every row of the "Example inputs and expected behaviour" table in the README (result: ...)
- [ ] Read every module and can explain what each function does (who read what: ...)
- [ ] Compared the numbers in the report with `outputs/summary.md` from our own run (result: ...)
- [ ] Checked the dataset source and licence ourselves (result: ...)
- [ ] Problems or mistakes we found in the AI's work, and how we fixed them: ...

## 6. What the team implemented independently

*To be completed by the team.*

At the time this log was written, the team had not yet written or changed
any file in the project: the code, tests and documents were all generated by
the AI in response to the prompts in section 2.

List here everything the team does after that point, with the member's name:
changes to the code, new features or tests, corrections, rewritten parts of
the report, the final slides, the demonstration.

| Member | What they did themselves | Files or sections |
| --- | --- | --- |
| Rakan Alzahrani | | |
| Abdullah Abalhareth | | |
| Salam Alsaour | | |
| Ali alghafly | | |
| Ahmed Kanaan | | |
