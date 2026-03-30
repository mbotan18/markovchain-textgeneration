import random
import json
import math
from collections import defaultdict
import sys

class MarkovChain:
    """
    Markov chain text generator with smoothing and temperature control.
    
    order: how many previous words to consider (default 2 = trigram)
    smoothing: "laplace" for add-1, "none" for raw counts
    """
    
    def __init__(self, order=2, smoothing="laplace"):
        self.order = order
        self.smoothing = smoothing
        
        # store raw counts so we can calculate probabilities later
        # structure: {(word1, word2): {next_word: count}}
        self.frequencies = defaultdict(lambda: defaultdict(int))
        
        # vocabulary for smoothing calculations
        self.vocab = set()
        
        # cache probabilities so we don't recalculate them every time
        self._prob_cache = {}
    
    def train(self, tokens, show_progress=True):
        """Train the model on a list of tokens"""
        if len(tokens) <= self.order:
            raise ValueError(f"need more than {self.order} tokens to train")
        
        # reset everything
        self.frequencies = defaultdict(lambda: defaultdict(int))
        self.vocab = set(tokens)
        self._prob_cache = {}
        
        total = len(tokens) - self.order
        
        if show_progress:
            print(f"training on {total:,} n-grams...")
        
        # progress tracking
        update_every = max(1, total // 100)
        last_pct = -1
        
        # build frequency table
        for i in range(total):
            state = tuple(tokens[i : i + self.order])
            next_word = tokens[i + self.order]
            self.frequencies[state][next_word] += 1
            
            # progress bar
            if show_progress:
                pct = int((i + 1) * 100 / total)
                if pct > last_pct:
                    last_pct = pct
                    bar_len = 40
                    filled = int(bar_len * (i + 1) / total)
                    bar = '█' * filled + '-' * (bar_len - filled)
                    sys.stdout.write(f"\r[{bar}] {pct}%")
                    sys.stdout.flush()
        
        if show_progress:
            bar = '█' * 40
            sys.stdout.write(f"\r[{bar}] 100%\n")
            print(f"done! {len(self.frequencies):,} unique states, vocab size: {len(self.vocab):,}")

        # store all trigrams seen in training for novel trigram ratio
        self.training_trigrams = set()
        for i in range(len(tokens) - 2):
            self.training_trigrams.add((tokens[i], tokens[i+1], tokens[i+2]))
    
    def _get_probs(self, state):
        """
        Calculate probability distribution for next word given state.
        Uses smoothing to handle unseen words/states.
        """
        # check cache first
        if state in self._prob_cache:
            return self._prob_cache[state]
        
        counts = self.frequencies.get(state, {})
        vocab_size = len(self.vocab)
        
        if self.smoothing == "none":
            # no smoothing - just raw probabilities
            if not counts:
                return {}
            total = sum(counts.values())
            probs = {word: count / total for word, count in counts.items()}
        
        elif self.smoothing == "laplace":
            # add-one smoothing (helps with unseen words)
            # formula: P(w) = (count(w) + 1) / (total + vocab_size)
            total = sum(counts.values()) + vocab_size
            probs = {word: (counts.get(word, 0) + 1) / total for word in self.vocab}
        
        else:
            probs = {}
        
        # cache it
        self._prob_cache[state] = probs
        return probs
    
    def _backoff(self, state):
        """
        Stupid backoff - if we don't have data for the full state,
        try using fewer words of context.
        
        e.g., if ("the", "quick", "brown") not found,
        try ("quick", "brown"), then ("brown"), then give up
        """
        # try full state first
        probs = self._get_probs(state)
        if probs:
            return probs, state
        
        # backoff: drop first word and try again
        while len(state) > 1:
            state = state[1:]  # remove first word
            probs = self._get_probs(state)
            if probs:
                # found something! return with reduced weight
                discounted = {w: p * 0.4 for w, p in probs.items()}
                return discounted, state
        
        # nothing worked - return uniform over vocab
        uniform = {w: 1.0 / len(self.vocab) for w in self.vocab}
        return uniform, ()
    
    def _sample_with_temperature(self, probs, temperature=1.0):
        """
        Sample a word using temperature-based sampling.
        
        temperature < 1.0: more deterministic (picks high-prob words)
        temperature = 1.0: normal sampling
        temperature > 1.0: more random/creative
        """
        if not probs:
            return random.choice(list(self.vocab))
        
        words = list(probs.keys())
        probabilities = list(probs.values())
        
        if temperature == 1.0:
            # normal sampling
            return random.choices(words, weights=probabilities)[0]
        
        # apply temperature scaling
        # formula: P'(w) = P(w)^(1/T) / sum(P(w)^(1/T))
        scaled = [p ** (1.0 / temperature) for p in probabilities]
        total = sum(scaled)
        
        if total == 0:
            return random.choice(words)
        
        normalized = [s / total for s in scaled]
        return random.choices(words, weights=normalized)[0]
    
    def generate(self, length=50, start_seed=None, temperature=1.0, use_backoff=True):
        """
        Generate text.
        
        length: number of words to generate
        start_seed: starting words (space-separated string)
        temperature: sampling temperature (default 1.0)
        use_backoff: whether to use backoff for unseen states
        """
        if not self.frequencies:
            return "error: model not trained yet"
        
        # get starting state
        if start_seed:
            words = start_seed.strip().split()
            if len(words) != self.order:
                return f"error: seed must have exactly {self.order} words for order-{self.order} model"
            state = tuple(words)
            
            # check if we've seen this state
            if state not in self.frequencies and not use_backoff:
                return f"error: seed '{start_seed}' not in training data (try use_backoff=True)"
        else:
            # random start
            state = random.choice(list(self.frequencies.keys()))
        
        output = list(state)
        
        # generate tokens
        for _ in range(length):
            if use_backoff:
                probs, used_state = self._backoff(state)
            else:
                probs = self._get_probs(state)
                if not probs:
                    break  # dead end
            
            # sample next word
            next_word = self._sample_with_temperature(probs, temperature)
            output.append(next_word)
            
            # update state (sliding window)
            state = tuple(output[-self.order:])
        
        NO_SPACE_BEFORE = set(",.'!?;:")
        result = []
        for i, token in enumerate(output):
            if i == 0:
                result.append(token)
            elif token in NO_SPACE_BEFORE:
                result.append(token)
            else:
                result.append(" " + token)
        return "".join(result)
    
    def inspect_state(self, state_words):
        """
        Show the probability distribution for a given state.
        Useful for understanding what the model learned.
        """
        if isinstance(state_words, str):
            state = tuple(state_words.split())
        else:
            state = tuple(state_words)
        
        if len(state) != self.order:
            print(f"error: state must have {self.order} words")
            return
        
        probs = self._get_probs(state)
        
        if not probs:
            print(f"state {state} not found in model")
            return
        
        # get raw counts too
        counts = self.frequencies.get(state, {})
        total_count = sum(counts.values())
        
        print(f"\nstate: {state}")
        print(f"total occurrences: {total_count}")
        print(f"smoothing: {self.smoothing}")
        print(f"\ntop 10 most likely next words:")
        print(f"{'word':<15} {'count':<8} {'probability':<12}")
        print("-" * 40)
        
        # sort by probability
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:10]
        
        for word, prob in sorted_probs:
            count = counts.get(word, 0)
            print(f"{word:<15} {count:<8} {prob:.4f} ({prob*100:.2f}%)")
    
    def _get_prob_of(self, state, word):
        """
        Compute probability of a single word given a state without
        building a full vocab-sized dict — used by perplexity for speed.
        """
        counts = self.frequencies.get(state, {})
        vocab_size = len(self.vocab)

        if self.smoothing == "laplace":
            total = sum(counts.values()) + vocab_size
            return (counts.get(word, 0) + 1) / total
        else:
            if not counts:
                return 0.0
            total = sum(counts.values())
            return counts.get(word, 0) / total

    def perplexity(self, tokens):
        """
        Calculate perplexity of the model on a sequence of tokens.

        Perplexity = exp( -1/N * sum( log P(w_i | context) ) )

        Lower = more coherent. Higher = more uncertain.

        tokens: list of tokens (e.g. held-out test set)
        returns: float perplexity score
        """
        if len(tokens) <= self.order:
            raise ValueError(f"need more than {self.order} tokens to evaluate")

        log_prob_sum = 0.0
        count = 0

        for i in range(len(tokens) - self.order):
            state    = tuple(tokens[i : i + self.order])
            next_word = tokens[i + self.order]
            prob     = self._get_prob_of(state, next_word)

            if prob <= 0:
                continue

            log_prob_sum += math.log(prob)
            count += 1

        if count == 0:
            return float('inf')

        return math.exp(-log_prob_sum / count)

    def novel_trigram_ratio(self, text):
        """
        Calculate the proportion of trigrams in generated text that never
        appeared in the training corpus.

        A high ratio means the model is combining words in new ways (generative).
        A low ratio means the output closely reproduces training sequences (reproductive).

        text: generated string (space-separated tokens)
        returns: float between 0.0 and 1.0
        """
        if not hasattr(self, 'training_trigrams') or not self.training_trigrams:
            raise RuntimeError("training_trigrams not available — retrain the model")

        tokens = text.split()
        if len(tokens) < 3:
            return 0.0

        output_trigrams = [
            (tokens[i], tokens[i+1], tokens[i+2])
            for i in range(len(tokens) - 2)
        ]

        if not output_trigrams:
            return 0.0

        novel = sum(1 for tg in output_trigrams if tg not in self.training_trigrams)
        return novel / len(output_trigrams)

    def get_stats(self):
        """Get model statistics"""
        if not self.frequencies:
            return {"error": "model not trained"}
        
        # calculate average successors per state
        successor_counts = [len(nexts) for nexts in self.frequencies.values()]
        avg_successors = sum(successor_counts) / len(successor_counts) if successor_counts else 0
        
        return {
            "order": self.order,
            "smoothing": self.smoothing,
            "unique_states": len(self.frequencies),
            "vocab_size": len(self.vocab),
            "avg_successors_per_state": round(avg_successors, 2),
            "total_transitions": sum(sum(nexts.values()) for nexts in self.frequencies.values())
        }
    
    def save_model(self, filepath):
        """Save model to JSON file"""
        # convert defaultdicts to regular dicts for JSON
        freq_data = {
            " ".join(state): dict(nexts) 
            for state, nexts in self.frequencies.items()
        }
        
        data = {
            "order": self.order,
            "smoothing": self.smoothing,
            "vocab": list(self.vocab),
            "frequencies": freq_data,
            "training_trigrams": [list(tg) for tg in getattr(self, 'training_trigrams', set())],
            "stats": self.get_stats()
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"saved model to {filepath}")
    
    @classmethod
    def load_model(cls, filepath):
        """Load model from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # create instance
        model = cls(order=data["order"], smoothing=data["smoothing"])
        model.vocab = set(data["vocab"])
        model.training_trigrams = set(tuple(tg) for tg in data.get("training_trigrams", []))
        
        # rebuild frequencies
        model.frequencies = defaultdict(lambda: defaultdict(int))
        for state_str, nexts in data["frequencies"].items():
            state = tuple(state_str.split())
            for word, count in nexts.items():
                model.frequencies[state][word] = count
        
        print(f"loaded model: {data['stats']['unique_states']:,} states, vocab: {data['stats']['vocab_size']:,}")
        return model