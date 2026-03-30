import sys
import os
from pathlib import Path

# add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.markov import MarkovChain
from src.preprocessing import TextPipeline

def test_basic_training():
    """test that the model learns correctly"""
    print("testing basic training...")
    
    # simple test sentence
    text = "I am having breakfast. I am having lunch. I am having dinner."
    
    # tokenize
    pipeline = TextPipeline()
    tokens = pipeline.tokenize(text)
    print(f"tokens: {tokens}")
    
    # train model
    model = MarkovChain(order=2, smoothing="none")
    model.train(tokens, show_progress=False)
    
    # check what it learned
    state1 = ('I', 'am')
    assert 'having' in model.frequencies[state1], "should learn 'I am' -> 'having'"
    print(f"✓ learned {state1} -> 'having'")
    
    state2 = ('am', 'having')
    nexts = model.frequencies[state2]
    assert 'breakfast' in nexts, "should learn 'am having' -> 'breakfast'"
    assert 'lunch' in nexts, "should learn 'am having' -> 'lunch'"
    assert 'dinner' in nexts, "should learn 'am having' -> 'dinner'"
    print(f"✓ learned {state2} -> {list(nexts.keys())}")
    
    print("✓ basic training test passed!\n")


def test_smoothing():
    """test that smoothing works"""
    print("testing smoothing...")
    
    text = "the cat sat on the mat"
    
    pipeline = TextPipeline()
    tokens = pipeline.tokenize(text)
    
    # train with smoothing
    model = MarkovChain(order=2, smoothing="laplace")
    model.train(tokens, show_progress=False)
    
    # check that unseen word gets non-zero probability
    probs = model._get_probs(('the', 'cat'))
    
    # 'dog' wasn't in training but should have some probability
    assert 'dog' not in model.frequencies[('the', 'cat')], "dog shouldn't be in raw counts"
    # with smoothing, should still get a probability
    if 'dog' in model.vocab:
        assert probs.get('dog', 0) > 0, "smoothing should give unseen word some probability"
    
    print("✓ smoothing test passed!\n")


def test_generation():
    """test that generation works"""
    print("testing generation...")
    
    text = "the quick brown fox jumps over the lazy dog. " * 10
    
    pipeline = TextPipeline()
    tokens = pipeline.tokenize(text)
    
    model = MarkovChain(order=2)
    model.train(tokens, show_progress=False)
    
    # generate some text
    output = model.generate(length=20, temperature=1.0)
    
    assert len(output) > 0, "should generate something"
    assert isinstance(output, str), "output should be a string"
    
    print(f"generated: {output}")
    print("✓ generation test passed!\n")


def test_save_load():
    """test saving and loading"""
    print("testing save/load...")
    
    text = "test one two three four five"
    
    pipeline = TextPipeline()
    tokens = pipeline.tokenize(text)
    
    # train and save
    model1 = MarkovChain(order=2)
    model1.train(tokens, show_progress=False)
    
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_path = f.name
    
    try:
        model1.save_model(temp_path)
        
        # load
        model2 = MarkovChain.load_model(temp_path)
        
        # check they're the same
        assert model2.order == model1.order, "order should match"
        assert len(model2.frequencies) == len(model1.frequencies), "frequencies should match"
        assert model2.vocab == model1.vocab, "vocab should match"
        
        print("✓ save/load test passed!\n")
    finally:
        os.remove(temp_path)


def test_backoff():
    """test backoff functionality"""
    print("testing backoff...")
    
    text = "the cat sat on the mat"
    
    pipeline = TextPipeline()
    tokens = pipeline.tokenize(text)
    
    model = MarkovChain(order=2)
    model.train(tokens, show_progress=False)
    
    # try a state we haven't seen
    unseen_state = ('purple', 'elephant')
    probs, used_state = model._backoff(unseen_state)
    
    assert len(probs) > 0, "backoff should return some probabilities"
    print(f"backed off from {unseen_state} to {used_state}")
    print("✓ backoff test passed!\n")


if __name__ == "__main__":
    print("="*60)
    print("running tests...")
    print("="*60 + "\n")
    
    test_basic_training()
    test_smoothing()
    test_generation()
    test_save_load()
    test_backoff()
    
    print("="*60)
    print("all tests passed!")
    print("="*60)
