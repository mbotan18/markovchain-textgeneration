import os
import json
from src.markov import MarkovChain

# 1. Configuration
# Get absolute path to ensure we find the folders correctly
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

def load_tokens(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def run_test():
    # Check if we have processed data
    if not os.path.exists(PROCESSED_DIR):
        print(f"Directory not found: {PROCESSED_DIR}")
        return

    # Find all JSON files in the processed directory
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith('.json')]
    if not files:
        print("No processed data found! Please run the preprocessing step (TextPipeline) first.")
        return

    # 2. Load and Combine Data
    all_tokens = []
    print(f"--- Loading data from {len(files)} files ---")
    
    for filename in files:
        file_path = os.path.join(PROCESSED_DIR, filename)
        try:
            file_tokens = load_tokens(file_path)
            all_tokens.extend(file_tokens) # Add these tokens to the main list
            print(f" -> Loaded {len(file_tokens)} tokens from {filename}")
        except Exception as e:
            print(f" -> Error loading {filename}: {e}")

    print(f"Total State Space: {len(all_tokens)} tokens")

    # 3. Initialize and Train
    # We use Order 2 (Trigrams)
    mc = MarkovChain(order=2) 
    print("Training model...")
    mc.train(all_tokens)
    print(f"Model trained with {len(mc.model)} unique states.")

    # 4. Test A: Automatic Generation
    print("\n--- TEST A: Random Automatic Generation ---")
    # Generate 3 samples to see the variety
    for i in range(3):
        print(f"Sample {i+1}: {mc.generate(length=30)}")

    # 5. Test B: User Input (Interactive Mode)
    print("\n--- TEST B: User Input (Seed) ---")
    print("Enter exactly 2 words to start (e.g. 'of the', 'I was'). Type 'q' to quit.")
    
    while True:
        user_input = input("\nEnter seed: ")
        if user_input.lower() == 'q':
            break
        
        # Pass the input directly to the generate function
        # The validation logic inside markov.py will handle errors
        result = mc.generate(length=40, start_seed=user_input)
        print(f"Result: {result}")

if __name__ == "__main__":
    run_test()