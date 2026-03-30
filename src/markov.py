import random
import json
import math
from collections import defaultdict
import sys


class MarkovChain:
    """
    Markov chain text generator.
    Basically: given the last N words, predict what comes next.

    order: how many previous words to look at (2 = trigram model, works best)
    smoothing: "laplace" adds 1 to every count so unseen words don't get prob 0
    backoff_discount: how much to discount probabilities when backing off to
        shorter context. 0.4 is the value used in most n-gram backoff literature.
    """

    def __init__(self, order=2, smoothing="laplace", backoff_discount=0.4):
        self.order = order
        self.smoothing = smoothing
        self.backoff_discount = backoff_discount
        # {(word1, word2): {next_word: count}}
        self.frequencies = defaultdict(lambda: defaultdict(int))
        self.vocab = set()
        self._prob_cache = {}  # cache so we don't recalculate the same state twice

    def train(self, tokens, show_progress=True):
        """Build the frequency table from a list of tokens."""
        if len(tokens) <= self.order:
            raise ValueError(f"need more than {self.order} tokens to train")

        self.frequencies = defaultdict(lambda: defaultdict(int))
        self.vocab = set(tokens)
        self._prob_cache = {}

        total = len(tokens) - self.order

        if show_progress:
            print(f"training on {total:,} n-grams...")

        # slide a window over the tokens and count (state -> next_word) pairs
        for i in range(total):
            state = tuple(tokens[i: i + self.order])
            next_word = tokens[i + self.order]
            self.frequencies[state][next_word] += 1

            if show_progress and i % max(1, total // 40) == 0:
                pct = int(i * 100 / total)
                filled = pct // 2
                sys.stdout.write(f"\r[{'█' * filled}{'.' * (50 - filled)}] {pct}%")
                sys.stdout.flush()

        if show_progress:
            sys.stdout.write(f"\r[{'█' * 50}] 100%\n")
            print(f"done! {len(self.frequencies):,} unique states, vocab: {len(self.vocab):,}")

        # store (order+1)-grams so the novel ratio works correctly for all orders,
        # not just order-2 (where trigrams would be correct by coincidence)
        n = self.order + 1
        self.training_ngrams = {
            tuple(tokens[i: i + n])
            for i in range(len(tokens) - (n - 1))
        }

    def _get_probs(self, state):
        """
        Returns a probability dict for the next word given a state.
        Laplace smoothing: P(w) = (count(w) + 1) / (total_count + vocab_size)
        This means every word gets a tiny non-zero probability even if unseen.
        """
        if state in self._prob_cache:
            return self._prob_cache[state]

        counts = self.frequencies.get(state, {})
        vocab_size = len(self.vocab)

        if self.smoothing == "laplace":
            total = sum(counts.values()) + vocab_size
            probs = {word: (counts.get(word, 0) + 1) / total for word in self.vocab}
        elif self.smoothing == "none":
            if not counts:
                return {}
            total = sum(counts.values())
            probs = {word: count / total for word, count in counts.items()}
        else:
            probs = {}

        self._prob_cache[state] = probs
        return probs

    def _backoff(self, state):
        """
        Stupid backoff: if we haven't seen this exact state, drop the oldest
        word and try with one less context word. Keeps going until we find
        something or fall back to a uniform distribution.
        """
        probs = self._get_probs(state)
        if probs:
            return probs

        while len(state) > 1:
            state = state[1:]
            probs = self._get_probs(state)
            if probs:
                return {w: p * self.backoff_discount for w, p in probs.items()}

        # fallback: uniform distribution over vocab
        return {w: 1.0 / len(self.vocab) for w in self.vocab}

    def _sample(self, probs, temperature=1.0):
        """
        Sample a word from the probability distribution.

        Temperature controls randomness:
          < 1.0 -> more predictable (sharpens the distribution)
          = 1.0 -> normal sampling
          > 1.0 -> more random/creative (flattens the distribution)

        The math: scale each prob by p^(1/T), then renormalize.
        """
        if not probs:
            return random.choice(list(self.vocab))

        words = list(probs.keys())
        weights = list(probs.values())

        if temperature != 1.0:
            weights = [p ** (1.0 / temperature) for p in weights]
            total = sum(weights)
            if total == 0:
                return random.choice(words)
            weights = [w / total for w in weights]

        return random.choices(words, weights=weights)[0]

    def _postprocess(self, output):
        """
        Clean up the raw token list before returning as a string:
        - capitalise the first word
        - remove consecutive duplicate tokens ("the the" -> "the")
        - ensure the output ends with terminal punctuation
        - attach punctuation to the preceding word (no leading space)
        """
        if not output:
            return ""

        # remove consecutive duplicates
        deduped = [output[0]]
        for token in output[1:]:
            if token != deduped[-1]:
                deduped.append(token)

        deduped[0] = deduped[0].capitalize()

        # if the first token is punctuation, capitalize the first actual word instead
        for i, token in enumerate(deduped):
            if token[0].isalpha():
                deduped[i] = token.capitalize()
                break

        if deduped[-1] not in {'.', '!', '?'}:
            deduped.append('.')

        NO_SPACE_BEFORE = set(",.'!?;:—–…\u201c\u201d\u2018\u2019()")
        result = [deduped[0]]
        for token in deduped[1:]:
            result.append(token if token in NO_SPACE_BEFORE else " " + token)

        return "".join(result)

    def generate(self, length=50, start_seed=None, temperature=1.0, use_backoff=True):
        """
        Generate text one word at a time by repeatedly sampling from the
        learned distribution.

        length: words to generate
        start_seed: optional starting phrase (must be exactly `order` words)
        temperature: controls randomness (see _sample)
        use_backoff: whether to handle unseen states gracefully
        """
        if not self.frequencies:
            return "error: model hasn't been trained yet"

        if start_seed:
            words = start_seed.strip().split()
            if len(words) != self.order:
                return f"error: seed needs exactly {self.order} words for an order-{self.order} model"
            state = tuple(words)
            if state not in self.frequencies and not use_backoff:
                return f"error: '{start_seed}' not seen in training data"
        else:
            state = random.choice(list(self.frequencies.keys()))

        output = list(state)

        for _ in range(length):
            probs = self._backoff(state) if use_backoff else self._get_probs(state)
            if not probs:
                break
            output.append(self._sample(probs, temperature))
            state = tuple(output[-self.order:])

        return self._postprocess(output)

    def grammar_check(self, text):
        """
        Basic checks on generated text — used in the evaluation section.
        Returns a dict of flags rather than a pass/fail so the report can
        quote specific numbers.
        """
        tokens = text.split()
        return {
            "starts_capitalised": bool(tokens) and tokens[0][0].isupper(),
            "ends_with_punctuation": bool(text.rstrip()) and text.rstrip()[-1] in '.!?',
            # case-insensitive so "The the" is still caught after capitalisation
            "has_repeated_tokens": any(a.lower() == b.lower() for a, b in zip(tokens, tokens[1:])),
            "token_count": len(tokens),
        }

    def inspect_state(self, state_words):
        """Print the top 10 most likely next words for a given state."""
        state = tuple(state_words.split()) if isinstance(state_words, str) else tuple(state_words)

        if len(state) != self.order:
            print(f"error: state must be exactly {self.order} words")
            return

        probs = self._get_probs(state)
        if not probs:
            print(f"state {state} not found in model")
            return

        counts = self.frequencies.get(state, {})
        total_count = sum(counts.values())

        print(f"\nstate: {state}  (seen {total_count} times, smoothing={self.smoothing})")
        print(f"\n{'word':<15} {'count':<8} {'probability':<12}")
        print("-" * 40)
        for word, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"{word:<15} {counts.get(word, 0):<8} {prob:.4f} ({prob * 100:.2f}%)")

    def _get_prob_of(self, state, word):
        """
        P(word | state) — used by perplexity so we don't build a full vocab
        dict every time (that would be slow on large models).
        """
        counts = self.frequencies.get(state, {})
        if self.smoothing == "laplace":
            total = sum(counts.values()) + len(self.vocab)
            return (counts.get(word, 0) + 1) / total
        else:
            if not counts:
                return 0.0
            return counts.get(word, 0) / sum(counts.values())

    def perplexity(self, tokens):
        """
        Perplexity = exp(-1/N * sum(log P(w_i | context)))

        Measures how "surprised" the model is by a sequence.
        Lower = more coherent / better fit. Higher = model struggles.
        """
        if len(tokens) <= self.order:
            raise ValueError(f"need more than {self.order} tokens")

        log_prob_sum = 0.0
        count = 0

        for i in range(len(tokens) - self.order):
            state = tuple(tokens[i: i + self.order])
            prob = self._get_prob_of(state, tokens[i + self.order])

            if prob <= 0:
                continue

            prob = max(prob, 1e-10)  # avoid log(0) on very small probabilities
            log_prob_sum += math.log(prob)
            count += 1

        if count == 0:
            print("warning: every token had probability 0, returning inf")
            return float('inf')

        return math.exp(-log_prob_sum / count)

    def novel_ngram_ratio(self, text):
        """
        What fraction of (order+1)-grams in the output never appeared in the
        training corpus? High = model is combining words in new ways. Low =
        basically reproducing training sequences.
        """
        if not hasattr(self, 'training_ngrams') or not self.training_ngrams:
            raise RuntimeError("training_ngrams not available — retrain the model")

        tokens = text.split()
        n = self.order + 1
        if len(tokens) < n:
            return 0.0

        output_ngrams = [tuple(tokens[i: i + n]) for i in range(len(tokens) - (n - 1))]
        novel = sum(1 for ng in output_ngrams if ng not in self.training_ngrams)
        return novel / len(output_ngrams)

    def get_stats(self):
        """Return a dict of model stats — useful for sanity checks."""
        if not self.frequencies:
            return {"error": "model not trained"}

        successor_counts = [len(nexts) for nexts in self.frequencies.values()]
        avg_successors = sum(successor_counts) / len(successor_counts)

        return {
            "order": self.order,
            "smoothing": self.smoothing,
            "unique_states": len(self.frequencies),
            "vocab_size": len(self.vocab),
            "avg_successors_per_state": round(avg_successors, 2),
            "total_transitions": sum(sum(v.values()) for v in self.frequencies.values()),
        }

    def compare_to_corpus(self, generated_text, pipeline):
        """
        Compare generated text metrics against the training corpus.
        Useful for the evaluation section of the report.
        """
        gen_grade = pipeline.flesch_kincaid_grade(generated_text)
        corpus_grade = pipeline.flesch_kincaid_grade(self._corpus_text) if hasattr(self, '_corpus_text') else None
        return {
            "generated_fk_grade": gen_grade,
            "corpus_fk_grade": corpus_grade,
            "grade_difference": round(abs(gen_grade - corpus_grade), 2) if corpus_grade else None,
            "novel_ngram_ratio": self.novel_ngram_ratio(generated_text),
        }

    def save_model(self, filepath):
        """Serialize the model to JSON."""
        data = {
            "order": self.order,
            "smoothing": self.smoothing,
            "backoff_discount": self.backoff_discount,
            "vocab": list(self.vocab),
            "frequencies": {" ".join(state): dict(nexts) for state, nexts in self.frequencies.items()},
            "training_ngrams": [list(ng) for ng in getattr(self, "training_ngrams", set())],
            "stats": self.get_stats(),
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"saved model to {filepath}")

    @classmethod
    def load_model(cls, filepath):
        """Load a previously saved model from JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = cls(order=data["order"], smoothing=data["smoothing"],
                    backoff_discount=data.get("backoff_discount", 0.4))
        model.vocab = set(data["vocab"])
        model.training_ngrams = {tuple(ng) for ng in data.get("training_ngrams", [])}

        model.frequencies = defaultdict(lambda: defaultdict(int))
        for state_str, nexts in data["frequencies"].items():
            state = tuple(state_str.split())
            for word, count in nexts.items():
                model.frequencies[state][word] = count

        print(f"loaded model: {data['stats']['unique_states']:,} states, vocab: {data['stats']['vocab_size']:,}")
        return model