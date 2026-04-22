import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.markov import MarkovChain
from src.preprocessing import TextPipeline


def test_model_learns_correct_transitions():
    # after training, the right next words should show up in the table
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
    # should fail if there aren't enough tokens to train
    model = MarkovChain(order=2)
    with pytest.raises(ValueError):
        model.train(["only", "two"], show_progress=False)


def test_laplace_smoothing_nonzero_for_unseen_words(sample_tokens, trained_model):
    # under laplace smoothing, every word should have a non-zero probability
    probs = trained_model._get_probs(("the", "quick"))
    for word in trained_model.vocab:
        assert probs[word] > 0


def test_generate_returns_string(trained_model):
    output, tokens = trained_model.generate(length=20)
    assert isinstance(output, str) and len(output) > 0
    assert isinstance(tokens, list) and len(tokens) > 0


def test_generate_ends_with_punctuation(trained_model):
    output, _ = trained_model.generate(length=20)
    assert output.rstrip()[-1] in ".!?"


def test_high_temperature_produces_more_variety_than_low(trained_model):
    # higher temperature should give more variety in outputs (on average)
    low = len(set(trained_model.generate(length=15, temperature=0.3)[0] for _ in range(20)))
    high = len(set(trained_model.generate(length=15, temperature=1.8)[0] for _ in range(20)))
    assert high >= low


def test_novel_ngram_ratio_between_0_and_1(trained_model):
    _, tokens = trained_model.generate(length=50)
    ratio = trained_model.novel_ngram_ratio(tokens)
    assert 0.0 <= ratio <= 1.0


def test_perplexity_raises_on_too_short_input(trained_model):
    with pytest.raises(ValueError):
        trained_model.perplexity(["one"])


def test_grammar_check_keys(trained_model):
    text, _ = trained_model.generate(length=20)
    gc = trained_model.grammar_check(text)
    assert "starts_capitalised" in gc
    assert "ends_with_punctuation" in gc
    assert "has_repeated_tokens" in gc
    assert "token_count" in gc


def test_save_and_load_round_trip(trained_model):
    # save and reload, then check model still works
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    try:
        trained_model.save_model(path)
        loaded = MarkovChain.load_model(path)
        assert loaded.order == trained_model.order
        assert loaded.vocab == trained_model.vocab
        assert len(loaded.frequencies) == len(trained_model.frequencies)
        output, _ = loaded.generate(length=10)
        assert len(output) > 0
    finally:
        os.unlink(path)


def test_tokenize_keeps_contractions_intact():
    pipeline = TextPipeline()
    tokens = pipeline.tokenize("I don't know if it's going to work")
    assert "don't" in tokens
    assert "it's" in tokens


def test_tokenize_empty_string_raises():
    with pytest.raises(ValueError):
        TextPipeline().tokenize("")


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