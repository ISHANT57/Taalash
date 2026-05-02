"""
Tokenizer
IR concept: Text Transformation — splitting text into tokens.
Uses simple whitespace + punctuation splitting (no heavy NLP dependency).
"""

import re


def tokenize(text: str) -> list:
    """
    Convert text to list of lowercase tokens.
    IR concept: tokenization — the first step in text normalization.
    """
    if not text:
        return []
    # Lowercase and split on non-alphanumeric characters
    tokens = re.findall(r'\b[a-z0-9]+\b', text.lower())
    return tokens
