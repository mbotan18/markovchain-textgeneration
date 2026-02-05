import sys
import os

# add src to path so imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from markov import MarkovChain
from preprocessing import TextPipeline

def test_chain_logic():
    # simple test sentence
    text = "I am having breakfast. I am having lunch."
    
    # tokenize
    pipeline = TextPipeline()
    tokens = pipeline.tokenize(text)
    # should get: ['I', 'am', 'having', 'breakfast', '.', 'I', 'am', 'having', 'lunch', '.']
    
    # train with order 2
    # so ("I", "am") should give us "having"
    # and ("am", "having") should give us both "breakfast" and "lunch"
    
    mc = MarkovChain(order=2)
    mc.train(tokens)
    
    # check if it works
    print("testing ('I', 'am')...")
    prediction_1 = mc.model[('I', 'am')]
    assert 'having' in prediction_1
    print("pass!")

    print("testing ('am', 'having')...")
    prediction_2 = mc.model[('am', 'having')]
    assert 'breakfast' in prediction_2
    assert 'lunch' in prediction_2
    print(f"pass! got: {prediction_2}")

if __name__ == "__main__":
    test_chain_logic()
