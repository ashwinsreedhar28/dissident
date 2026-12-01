"""Compatibility shim; canonical implementation lives in abliteration/checks.py."""
from abliteration.checks import (
    file_hash, fingerprint, normalized_text, provenance,
    split_overlap, unit_direction, word_grams,
)

__all__ = [
    'file_hash', 'fingerprint', 'normalized_text', 'provenance',
    'split_overlap', 'unit_direction', 'word_grams',
]
