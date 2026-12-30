"""Unit tests for BLEU-1..4, CIDEr-D, ROUGE-L, tokenization, and lexical diversity."""

import pytest

from scene_understanding.metrics import (
    compute_all_text_metrics,
    compute_bleu_scores,
    compute_cider_d,
    compute_diversity_stats,
    compute_rouge_l,
    tokenize_caption,
)


def test_tokenize_caption_normalizes_case_and_punctuation():
    assert tokenize_caption("A brown dog, running fast!") == ["a", "brown", "dog", "running", "fast"]
    assert tokenize_caption("   ") == []


def test_bleu_perfect_match_beats_poor_match():
    refs = [
        ["a brown dog running across the grass", "a dog runs on green grass"],
        ["two children playing soccer in a park", "kids play soccer outdoors"],
    ]
    good = ["a brown dog running across the grass", "two children playing soccer in a park"]
    poor = ["a blue airplane flying over clouds", "an empty kitchen table at night"]

    s_good = compute_bleu_scores(good, refs)
    s_poor = compute_bleu_scores(poor, refs)

    assert s_good["BLEU-1"] > 0.99
    assert s_good["BLEU-4"] > 0.99
    assert s_good["BLEU-1"] > s_poor["BLEU-1"]
    assert s_good["BLEU-4"] > s_poor["BLEU-4"]


def test_cider_d_ranking_and_length_penalty():
    refs = [
        ["a golden retriever chasing a red frisbee", "a yellow dog jumps for a red frisbee"],
        ["a man riding a bicycle down a city street", "a cyclist rides on an urban road"],
        ["a young girl swinging on a playground swing", "a little girl plays on a swing"],
    ]
    exact = [r[0] for r in refs]
    partial = ["a dog chasing a frisbee", "a man on a bicycle", "a girl on a swing"]
    unrelated = ["purple mountains under snow", "a plate of pasta", "a quiet office desk"]

    c_exact = compute_cider_d(exact, refs)
    c_partial = compute_cider_d(partial, refs)
    c_unrel = compute_cider_d(unrelated, refs)

    assert c_exact > c_partial > c_unrel
    assert c_unrel >= 0.0


def test_rouge_l_and_diversity_stats():
    refs = [["a small cat sitting on a wooden chair"]]
    assert compute_rouge_l(["a small cat sitting on a wooden chair"], refs) == 1.0
    assert compute_rouge_l(["ocean waves hitting rocks"], refs) == 0.0

    div = compute_diversity_stats(["a dog dog", "a dog runs"])
    assert div["Avg_Len"] == 3.0
    assert div["Vocab_Size"] == 3.0
    assert 0.0 < div["Distinct-1"] <= 1.0
    assert 0.0 < div["Distinct-2"] <= 1.0


def test_all_text_metrics_empty_and_mismatch():
    assert compute_all_text_metrics([], [])["CIDEr"] == 0.0
    with pytest.raises(ValueError):
        compute_bleu_scores(["one"], [["a"], ["b"]])
    with pytest.raises(ValueError):
        compute_cider_d(["one"], [["a"], ["b"]])
