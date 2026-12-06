"""Keeps adult language off the screen.

The dataset is real: some of its spam advertises adult chat lines and some
normal messages contain swearing. Those messages stay in the data and in
every calculation, because a spam filter has to learn from them. They are
only hidden when the app lists example messages, so the app can be shown to
any audience. The app offers a checkbox to reveal them.
"""

from __future__ import annotations

import re

import pandas as pd

HIDDEN_TEXT = "[hidden: adult language]"

# A message is hidden when a word starts with one of these (so "sex" also covers "sexy").
_SENSITIVE_WORDS = re.compile(
    r"\b(?:adult|babe|bitch|cock|cum|fantasy|filthy|fuck|horny|naked|nude|porn|pussy|sex|shit|slut|xxx)",
    re.IGNORECASE,
)


def is_sensitive(text: object) -> bool:
    """True when the text contains adult language.

    >>> is_sensitive("See you at lunch")
    False
    >>> is_sensitive("Hot SEXY singles in your area")
    True
    """
    return bool(_SENSITIVE_WORDS.search(str(text)))


def hide_sensitive(messages: pd.Series) -> tuple[pd.Series, int]:
    """Replace every message that contains adult language with a placeholder.

    Returns:
        The messages to display and the number that were hidden.
    """
    sensitive = messages.map(is_sensitive).astype(bool)
    return messages.where(~sensitive, HIDDEN_TEXT), int(sensitive.sum())


# Stricter list for the example buttons: also leaves out dating and chat-line
# adverts, which are not explicit enough to hide in the error tables but are
# not what anyone wants to show on a projector.
_UNSUITABLE_EXAMPLE_WORDS = re.compile(
    r"\b(?:busty|chat|dating|dirty|erotic|fantasies|fancies|flirt|gay|girls?\b|hardcore"
    r"|housewives|knickers|saucy|xchat|xx)",
    re.IGNORECASE,
)


def is_suitable_example(text: object) -> bool:
    """True when a message can be shown as a random example in front of any audience.

    >>> is_suitable_example("Congratulations, you have won a holiday. Call now")
    True
    >>> is_suitable_example("Hot LIVE chat, call now")
    False
    """
    return not is_sensitive(text) and not _UNSUITABLE_EXAMPLE_WORDS.search(str(text))
