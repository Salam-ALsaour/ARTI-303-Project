# Data

## The dataset: SMS Spam Collection

`raw/SMSSpamCollection.tsv` is the SMS Spam Collection, a public set of 5,574
SMS messages collected for research on mobile phone spam. Each message is
labelled `ham` (a normal, wanted message; 4,827 of them) or `spam` (747).

| | |
| --- | --- |
| Authors | Tiago A. Almeida and José María Gómez Hidalgo |
| Source | UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection |
| DOI | https://doi.org/10.24432/C5CC84 |
| Also available at | Kaggle: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI page |
| Format | One text file. Each line is the label, a tab, then the raw message. No header row |

### How to cite

Almeida, T. and Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C5CC84

The paper that introduced it:

Almeida, T. A., Gómez Hidalgo, J. M. and Yamakami, A. (2011). Contributions to
the study of SMS spam filtering: new collection and results. Proceedings of the
2011 ACM Symposium on Document Engineering (DocEng '11), Mountain View, CA,
USA, pp. 259-262. https://doi.org/10.1145/2034691.2034742

### Where the messages come from

According to the UCI page, the collection combines four sources that were
free, or free for research:

| Source | Messages |
| --- | --- |
| Grumbletext, a UK forum where phone users report SMS spam | 425 spam |
| NUS SMS Corpus, collected for research at the National University of Singapore, mostly from students | 3,375 ham |
| Caroline Tag's PhD thesis | 450 ham |
| SMS Spam Corpus v.0.1 Big | 1,002 ham and 322 spam |

### How this copy was obtained and checked

The file in this repository was downloaded from a public GitHub mirror
(`justmarkham/pycon-2016-tutorial`, file `data/sms.tsv`) and renamed. It was
then checked against the figures published on the UCI page:

| Check | UCI page | This file |
| --- | --- | --- |
| Messages | 5,574 | 5,574 |
| Ham / spam | 4,827 / 747 | 4,827 / 747 |
| File size | 466.7 KB | 477,907 bytes = 466.7 KB |

SHA-256 of the file:
`7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`

The first test in `tests/test_data_loader.py` repeats the count check on every
test run. To replace the file with a fresh download, get it from the UCI or
Kaggle page above. The loader also reads the Kaggle CSV layout (columns `v1`
and `v2`).

### Known quirks (all handled by the workflow)

- **Quote marks.** Many messages contain `"`. The file must be read without
  treating quotes specially, otherwise two messages are lost (5,572 instead
  of 5,574).
- **Duplicates.** 403 rows repeat an earlier row exactly, and 11 more are the
  same message once spacing and HTML codes are tidied.
- **HTML codes.** 309 messages contain codes such as `&lt;`, `&gt;` and
  `&amp;`. Most of them are `&lt;#&gt;`, which stands where a number has been
  blanked out, as in "Wait <#> min".
- **Encoding damage.** 35 messages contain invisible control characters where
  an apostrophe, quote or dash used to be.
- **Class imbalance.** After cleaning, 12.4% of the messages are spam.

### Ethics and limitations

- The data is public and licensed for reuse with credit. No data was
  collected for this project, and no personal or confidential data was added.
- The messages are real. Some spam advertises adult services and some normal
  messages contain swearing. The app hides such messages when it lists
  examples (`spam_detector/content_filter.py`); they stay in the training
  data because a spam filter has to learn from them.
- The messages are in English, mostly from the UK and Singapore, and the
  collection was published in 2011. A model trained on it does not represent
  other languages, other countries or today's scams.

## Sample files

`samples/` holds small example inputs for trying the app and for the tests.
The messages in these files were written for this project; they are not taken
from the dataset. The README in the project folder lists what each file is
expected to do.

| File | Purpose |
| --- | --- |
| `sample_messages.csv` | 14 unlabelled messages to check in the app |
| `sample_messages.txt` | 5 messages, one per line |
| `sample_labeled.csv` | 30 labelled messages, usable as a tiny training file |
| `messy_messages.csv` | Extra columns, blank rows, HTML codes and spaces to tidy |
| `invalid_empty.csv` | An empty file |
| `invalid_missing_column.csv` | No message column |
| `invalid_too_few_labeled.csv` | Labelled, but far too small to train on |
