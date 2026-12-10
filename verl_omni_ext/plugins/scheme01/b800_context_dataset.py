"""Compatibility imports for existing B800 prefill configurations."""
from .b800_context import live_window, prior_reply_units, prior_turns, reward_ground_truth
from .b800_dataset import Scheme01B800Dataset

Scheme01B800ContextDataset = Scheme01B800Dataset
