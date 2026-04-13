import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.markov import MarkovChain
from src.preprocessing import TextPipeline


SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "The quick brown fox runs through the dark forest. "
    "The lazy dog sleeps under the old oak tree. "
    "A quick brown fox and a lazy dog met in the park. "
    "The fox jumps over the fence and runs away quickly. "
    "The dog barks at the fox but the fox keeps running."
)


@pytest.fixture
def sample_tokens():
    pipeline = TextPipeline()
    return pipeline.tokenize(SAMPLE_TEXT)


@pytest.fixture
def trained_model(sample_tokens):
    model = MarkovChain(order=2, smoothing="laplace")
    model.train(sample_tokens, show_progress=False)
    return model
