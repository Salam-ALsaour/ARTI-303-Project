"""What the data should look like.

One place for the column names, the two valid labels, and the alternative
names we accept, so the loader, the validator and the cleaner all agree.
"""

from __future__ import annotations

# Standard column names used everywhere after loading.
LABEL = "label"
MESSAGE = "message"

# The two classes. "ham" is the dataset's word for a normal, wanted message.
HAM = "ham"
SPAM = "spam"
VALID_LABELS = (HAM, SPAM)

# Column names we recognise in uploaded files (compared in lower case).
# "v1" and "v2" are the column names in the Kaggle copy of the dataset.
LABEL_ALIASES = ("label", "class", "category", "v1", "target", "type")
MESSAGE_ALIASES = ("message", "text", "sms", "v2", "content", "body")

# Different spellings of the two labels that we convert to "ham" or "spam".
_LABEL_SYNONYMS = {
    "ham": HAM,
    "not spam": HAM,
    "not_spam": HAM,
    "normal": HAM,
    "legit": HAM,
    "legitimate": HAM,
    "0": HAM,
    "spam": SPAM,
    "1": SPAM,
}


def normalise_label(value: object) -> str | None:
    """Return "ham" or "spam" for a raw label value, or None if it is unknown.

    >>> normalise_label(" SPAM ")
    'spam'
    >>> normalise_label("maybe") is None
    True
    """
    if value is None:
        return None
    return _LABEL_SYNONYMS.get(str(value).strip().lower())
