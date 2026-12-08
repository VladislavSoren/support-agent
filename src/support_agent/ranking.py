"""BM25 по фрагментам и объединение рангов по идентификаторам источников."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

TOKEN = re.compile(r"[^\W_]+(?:[_.:/-][^\W_]+)*", re.UNICODE)
COMPONENT = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    for token in TOKEN.findall(text):
        yield token
        yield from (part for part in COMPONENT.findall(token) if part != token)


class BM25:
    """Okapi BM25 с положительным IDF и инвертированным списком фрагментов."""

    def __init__(self, documents):
        self.postings = defaultdict(list)
        self.lengths = {}
        for chunk_id, content in documents:
            counts = Counter(tokens(content))
            self.lengths[chunk_id] = sum(counts.values())
            for token, frequency in counts.items():
                self.postings[token].append((chunk_id, frequency))
        self.mean_length = sum(self.lengths.values()) / max(1, len(self.lengths))

    def rank(self, query):
        scores = defaultdict(float)
        k1, b = 1.2, 0.75
        for token in sorted(set(tokens(query))):
            entries = self.postings.get(token, ())
            idf = math.log1p((len(self.lengths) - len(entries) + 0.5) / (len(entries) + 0.5))
            for chunk_id, frequency in entries:
                normalization = k1 * (1 - b + b * self.lengths[chunk_id] / self.mean_length)
                scores[chunk_id] += idf * frequency * (k1 + 1) / (frequency + normalization)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def reciprocal_rank_fusion(*rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, source in enumerate(dict.fromkeys(ranking), 1):
            scores[source] += 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
