"""Turn raw text into a list of normalized tokens."""

import re
from typing import List


def tokenize(text: str) -> List[str]:
    """Split a text into lowercase alphanumeric tokens.

    Underscores and punctuation act as separators, so snake_case
    identifiers are split into their parts.

    Args:
        text: The text to tokenize.

    Returns:
        The list of tokens, in order of appearance.
    """
    words = re.findall(r"[A-Za-z0-9]+", text)
    result = [word.lower() for word in words]
    return result
    

if __name__ == "__main__":
    print(tokenize("def load_LoRA_model(path):"))
    # ['def', 'load', 'lora', 'model', 'path']