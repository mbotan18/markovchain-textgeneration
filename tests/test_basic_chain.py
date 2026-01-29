import sys
import os

# Add 'src' to python path so we can import the modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from markov import MarkovChain
from preprocessing import TextPipeline

def test_chain_logic():
    # 1. Define a simple test sentence
    text = "I am having breakfast. I am having lunch."
    
    # 2. Run Preprocessing
    pipeline = TextPipeline()
    tokens = pipeline.tokenize(text)
    # Expected tokens: ['I', 'am', 'having', 'breakfast', '.', 'I', 'am', 'having', 'lunch', '.']
    
    # 3. Train Markov Chain (Order 2)
    # Logic check:
    # State ("I", "am") should predict -> "having"
    # State ("am", "having") should predict -> "breakfast" AND "lunch"
    
    mc = MarkovChain(order=2)
    mc.train(tokens)
    
    # 4. Assertions (Proof it works)
    print("Testing State ('I', 'am')...")
    prediction_1 = mc.model[('I', 'am')]
    assert 'having' in prediction_1
    print("PASS: ('I', 'am') -> 'having'")

    print("Testing State ('am', 'having')...")
    prediction_2 = mc.model[('am', 'having')]
    assert 'breakfast' in prediction_2
    assert 'lunch' in prediction_2
    print(f"PASS: ('am', 'having') -> {prediction_2}")

if __name__ == "__main__":
    test_chain_logic()