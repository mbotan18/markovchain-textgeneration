import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.markov import MarkovChain
from src.preprocessing import TextPipeline


# ── training ──────────────────────────────────────────────────────────────────

def test_model_learns_correct_transitions():
    """check that the frequency table actually reflects the training text"""
    pipeline = TextPipeline()
    tokens = pipeline.tokenize("I am having breakfast. I am having lunch. I am having dinner.")
    model = MarkovChain(order=2, smoothing="none")
    model.train(tokens, show_progress=False)

    assert "having" in model.frequencies[("I", "am")]

    nexts = model.frequencies[("am", "having")]
    assert "breakfast" in nexts
    assert "lunch" in nexts
    assert "dinner" in nexts


def test_training_on_too_few_tokens_raises():
    model = MarkovChain(order=2)
    with pytest.raises(ValueError):
        model.train(["only", "two"], show_progress=False)


def test_laplace_smoothing_nonzero_for_unseen_words(sample_tokens, trained_model):
    """every word in vocab should have P > 0 with laplace smoothing"""
    probs = trained_model._get_probs(("the", "quick"))
    for word in trained_model.vocab:
        assert probs[word] > 0


# ── generation ────────────────────────────────────────────────────────────────

def test_generate_returns_string(trained_model):
    output = trained_model.generate(length=20)
    assert isinstance(output, str)
    assert len(output) > 0


def test_generate_starts_capitalised(trained_model):
    for _ in range(5):
        output = trained_model.generate(length=20)
        # find the first letter in the output — it should be uppercase
        first_letter = next((c for c in output if c.isalpha()), None)
        assert first_letter is not None and first_letter.isupper()


def test_generate_ends_with_punctuation(trained_model):
    output = trained_model.generate(length=20)
    assert output.rstrip()[-1] in ".!?"


def test_high_temperature_produces_more_variety_than_low(trained_model):
    """high temp should give more unique outputs across multiple samples"""
    low  = len(set(trained_model.generate(length=15, temperature=0.3) for _ in range(20)))
    high = len(set(trained_model.generate(length=15, temperature=1.8) for _ in range(20)))
    assert high >= low


# ── evaluation metrics ────────────────────────────────────────────────────────

def test_novel_ngram_ratio_between_0_and_1(trained_model):
    output = trained_model.generate(length=50)
    ratio = trained_model.novel_ngram_ratio(output)
    assert 0.0 <= ratio <= 1.0


def test_perplexity_raises_on_too_short_input(trained_model):
    with pytest.raises(ValueError):
        trained_model.perplexity(["one"])


def test_grammar_check_keys(trained_model):
    gc = trained_model.grammar_check(trained_model.generate(length=20))
    assert "starts_capitalised" in gc
    assert "ends_with_punctuation" in gc
    assert "has_repeated_tokens" in gc
    assert "token_count" in gc


# ── save / load ───────────────────────────────────────────────────────────────

def test_save_and_load_round_trip(trained_model):
    """loaded model should have same structure as the original"""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    try:
        trained_model.save_model(path)
        loaded = MarkovChain.load_model(path)
        assert loaded.order == trained_model.order
        assert loaded.vocab == trained_model.vocab
        assert len(loaded.frequencies) == len(trained_model.frequencies)
        # sanity check: loaded model can actually generate
        assert len(loaded.generate(length=10)) > 0
    finally:
        os.unlink(path)


# ── preprocessing ─────────────────────────────────────────────────────────────

def test_tokenize_keeps_contractions_intact():
    pipeline = TextPipeline()
    tokens = pipeline.tokenize("I don't know if it's going to work")
    assert "don't" in tokens
    assert "it's" in tokens


def test_tokenize_empty_string_raises():
    pipeline = TextPipeline()
    with pytest.raises(ValueError):
        pipeline.tokenize("")


def test_empty_file_raises(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("")
    with pytest.raises(ValueError):
        TextPipeline().load_and_clean(str(empty))


def test_split_train_test(sample_tokens):
    pipeline = TextPipeline()
    train, test = pipeline.split_train_test(sample_tokens, test_ratio=0.1)
    assert len(train) + len(test) == len(sample_tokens)
    assert len(test) == pytest.approx(len(sample_tokens) * 0.1, abs=2)