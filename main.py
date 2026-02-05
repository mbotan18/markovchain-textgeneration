import os
import json
from src.markov import MarkovChain

# just getting the paths sorted
base_dir = os.path.dirname(os.path.abspath(__file__))
processed_dir = os.path.join(base_dir, 'data', 'processed')

def load_tokens(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def run_test():
    # make sure processed folder exists
    if not os.path.exists(processed_dir):
        print(f"can't find: {processed_dir}")
        return

    # grab all the json files
    files = [f for f in os.listdir(processed_dir) if f.endswith('.json')]
    if not files:
        print("no data found! run the preprocessing first")
        return

    # load everything up
    all_tokens = []
    print(f"loading from {len(files)} files...")
    
    for filename in files:
        file_path = os.path.join(processed_dir, filename)
        try:
            file_tokens = load_tokens(file_path)
            all_tokens.extend(file_tokens)
            print(f"loaded {len(file_tokens)} tokens from {filename}")
        except Exception as e:
            print(f"error with {filename}: {e}")

    print(f"total tokens: {len(all_tokens)}")

    # train the model - using order 2 for trigrams
    mc = MarkovChain(order=2) 
    print("training...")
    mc.train(all_tokens)
    print(f"done! got {len(mc.model)} unique states")

    # test it with random generation
    print("\n=== random generation test ===")
    for i in range(3):
        print(f"{i+1}: {mc.generate(length=30)}")

    # interactive part where you can give it a seed
    print("\n=== seed input (type 'q' to quit) ===")
    print("enter 2 words to start with")
    
    while True:
        user_input = input("\nseed: ")
        if user_input.lower() == 'q':
            break
        
        result = mc.generate(length=40, start_seed=user_input)
        print(f"> {result}")

if __name__ == "__main__":
    run_test()
