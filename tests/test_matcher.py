import pytest

from matcher import cosine_similarity, rank_jobs, split_words, word_rarity


def test_keeps_technical_names_and_drops_stop_words():
    assert split_words("You will use C++, C# and CI/CD with Python.") == ["c++", "c#", "ci/cd", "python"]


def test_rare_words_count_more():
    rarity = word_rarity([["python", "git"], ["git"], ["git"]])
    assert rarity["python"] > rarity["git"]


def test_similarity_goes_from_zero_to_one():
    assert cosine_similarity({"a": 1.0}, {"a": 5.0}) == pytest.approx(1.0)
    assert cosine_similarity({"a": 1.0}, {"b": 1.0}) == 0.0
    assert cosine_similarity({}, {"b": 1.0}) == 0.0


def test_best_job_comes_first():
    jobs = {"cook": "Cook pasta in a kitchen", "tester": "Write Python tests with pytest and Jenkins"}
    matches = rank_jobs("I write Python tests with pytest", jobs)
    assert [match.name for match in matches] == ["tester", "cook"]


def test_shows_what_the_cv_does_not_mention():
    match, = rank_jobs("Python and Git", {"job": "Python and Docker"})
    assert match.shared_words == ["python"]
    assert match.missing_words == ["docker"]


def test_an_empty_job_gets_a_score_of_zero():
    match, = rank_jobs("Python", {"empty": ""})
    assert match.score == 0.0
