import random
import json
from collections import defaultdict

class MarkovChain:
    def __init__(self, order=2):
        """
        order (n): The size of the context window.
                   2 = Trigram Model (uses 2 previous words to predict the next)
        """
        self.order = order
        self.model = defaultdict(list)

    def train(self, tokens):
        """
        Builds the Transition Matrix based on the provided tokens.
        """
        # Loop through the text and create n-gram mappings
        for i in range(len(tokens) - self.order):
            current_state = tuple(tokens[i : i + self.order])
            next_token = tokens[i + self.order]
            self.model[current_state].append(next_token)
        
        print(f"Model trained. Vocabulary size (states): {len(self.model)}")

    def generate(self, length=50, start_seed=None, temperature=1.0):
        """
        Generates text.
        start_seed: Optional string (e.g. "I am") to start the chain.
        """
        if not self.model:
            return "Error: Model is empty. Please train first."

        # 1. Determine the Start State
        if start_seed:
            # User provided a seed (Interactive Mode)
            # Convert string "I am" -> tuple ("I", "am")
            current_state = tuple(start_seed.split())
            
            # Validation: Does this specific n-gram exist in our training data?
            if current_state not in self.model:
                return f"Error: The seed '{start_seed}' is not in the model. Try different words."
        else:
            # No seed provided (Automatic Mode)
            # Pick a random valid state from the model
            current_state = random.choice(list(self.model.keys()))

        # Initialize output with the starting words
        output = list(current_state)

        # 2. The Generation Loop
        for _ in range(length):
            # If the chain hits a dead end (state not in model), stop early
            if current_state not in self.model:
                break

            # Get possible next words
            possibilities = self.model[current_state]
            
            # Select one (Uniform distribution for now)
            next_word = random.choice(possibilities)
            output.append(next_word)

            # Update state: drop the first word, add the new word
            # (A, B) + C -> (B, C)
            current_state = tuple(output[-self.order:])

        # Join tokens
        return " ".join(output)

    def save_model(self, filepath):
        """Saves the model to a JSON file."""
        export_data = {
            "order": self.order,
            "chain": {" ".join(k): v for k, v in self.model.items()}
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f)
        print(f"Model saved to {filepath}")