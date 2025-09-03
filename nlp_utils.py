import re
import string
from typing import List

import nltk
from nltk.corpus import stopwords

# First run will download once
try:
    _ = stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

STOP = set(stopwords.words("english"))
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

def normalize(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    text = text.lower().translate(PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str) -> List[str]:
    """Very light tokenization + stopword removal."""
    return [w for w in normalize(text).split() if w not in STOP]
