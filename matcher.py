"""Compares a CV with job descriptions using TF-IDF and cosine similarity, without any library."""

import math
import re
from collections import Counter
from dataclasses import dataclass

STOP_WORDS = set("""
a about all also an and are as at be been but by can do for from has have help how i if in into is it
its job join looking more must my new of on or other our out role she he so such team than that the
their them they this to up us use used using was we well were what when which who will with within work
working would year years you your good strong experience skills knowledge plus nice ideally
""".split())


@dataclass
class Match:
    name: str
    score: float                # 0 (nothing in common) to 1 (same words)
    shared_words: list[str]     # the most important words in both texts
    missing_words: list[str]    # important in the job, but not in the CV


def split_words(text: str) -> list[str]:
    """Lower case words without stop words. Keeps names such as c++, c# and ci/cd."""
    words = re.findall(r"[a-z][a-z0-9+#/-]*", text.lower())
    words = [word.rstrip("/-") for word in words]
    return [word for word in words if word not in STOP_WORDS and (len(word) > 1 or word == "c")]


def word_rarity(texts: list[list[str]]) -> dict[str, float]:
    """IDF: a word that appears in every text says little, a rare word says a lot."""
    appears_in = Counter(word for words in texts for word in set(words))
    return {word: math.log((1 + len(texts)) / (1 + count)) + 1 for word, count in appears_in.items()}


def word_weights(words: list[str], rarity: dict[str, float]) -> dict[str, float]:
    """TF-IDF: how often a word is used in this text, times how rare it is overall."""
    return {word: count / len(words) * rarity[word] for word, count in Counter(words).items()}


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """Treats both texts as arrows and measures if they point in the same direction."""
    product = sum(weight * b[word] for word, weight in a.items() if word in b)
    lengths = math.sqrt(sum(w * w for w in a.values())) * math.sqrt(sum(w * w for w in b.values()))
    return product / lengths if lengths else 0.0


def rank_jobs(cv: str, jobs: dict[str, str], top_words: int = 6) -> list[Match]:
    """Returns the jobs, best match first."""
    cv_words = split_words(cv)
    job_words = {name: split_words(text) for name, text in jobs.items()}
    rarity = word_rarity([cv_words, *job_words.values()])
    cv_weights = word_weights(cv_words, rarity)

    matches = []
    for name, words in job_words.items():
        weights = word_weights(words, rarity)
        # Sorted by weight, then by alphabet, so that the result is always the same.
        by_weight = sorted(weights, key=lambda word: (-weights[word], word))
        matches.append(Match(
            name=name,
            score=cosine_similarity(cv_weights, weights),
            shared_words=[word for word in by_weight if word in cv_weights][:top_words],
            missing_words=[word for word in by_weight if word not in cv_weights][:top_words],
        ))
    return sorted(matches, key=lambda match: match.score, reverse=True)
