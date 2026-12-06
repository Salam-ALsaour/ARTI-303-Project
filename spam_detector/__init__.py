"""SMS Spam Detector.

A small, readable project that takes text messages through a complete data
workflow (Load, Validate, Clean, Explore, Visualize, Transform, Export,
Summary) and trains a Naive Bayes model that tells spam from normal messages.

Each workflow step lives in its own module with the same name, and
``pipeline.py`` runs them in order.
"""

__version__ = "1.0.0"
