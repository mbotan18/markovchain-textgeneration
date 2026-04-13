import random
import json
import math
from collections import defaultdict, Counter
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
        # {(word1, word2): {next_word: count}} — primary (order-N) table
        self.frequencies = defaultdict(lambda: defaultdict(int))
        # lower-order tables built during training so backoff has data to use
        # self._lower_order[k] = {(w1,...,wk): {next_word: count}}
        self._lower_order = {}
        self.vocab = set()
        self._unigram_counts = Counter()     # raw unigram counts for interpolation
        self._unigram_total = 0
        self._prob_cache = {}  # cache so we don't recalculate the same state twice

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, tokens, show_progress=True):
        """Build the frequency table from a list of tokens."""
        if len(tokens) <= self.order:
            raise ValueError(f"need more than {self.order} tokens to train")

        self.frequencies = defaultdict(lambda: defaultdict(int))
        self._lower_order = {}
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

        # ---- build lower-order n-gram tables for backoff ----
        # For order=2 (trigram) we need: order-1 bigram table and order-0 unigram table.
        # For order=3 we need: trigram, bigram, and unigram tables.
        for k in range(1, self.order):
            table = defaultdict(lambda: defaultdict(int))
            for i in range(len(tokens) - k):
                state = tuple(tokens[i: i + k])
                table[state][tokens[i + k]] += 1
            self._lower_order[k] = table

        # unigram counts (unconditional word frequencies)
        self._unigram_counts = Counter(tokens)
        self._unigram_total = len(tokens)

        # store (order+1)-grams so the novel ratio works correctly for all orders,
        # not just order-2 (where trigrams would be correct by coincidence)
        n = self.order + 1
        self.training_ngrams = {
            tuple(tokens[i: i + n])
            for i in range(len(tokens) - (n - 1))
        }

    # ------------------------------------------------------------------
    # Probability helpers
    # ------------------------------------------------------------------

    def _counts_for_state(self, state):
        """
        Look up the successor counts for a state of any length.
        Routes to the correct table (primary or lower-order).
        """
        k = len(state)
        if k == self.order:
            return self.frequencies.get(state, {})
        elif k in self._lower_order:
            return self._lower_order[k].get(state, {})
        return {}

    def _get_probs(self, state):
        """
        Returns a probability dict for the next word given a state.

        For generation/sampling this only needs to include the *observed*
        successors — Laplace smoothing is accounted for in the weights but
        we don't materialise the entire vocabulary (which would be 17k+
        entries per state and blow up memory).  Perplexity uses the separate
        _interpolated_prob method instead of this one.
        """
        if state in self._prob_cache:
            return self._prob_cache[state]

        counts = self._counts_for_state(state)

        if not counts:
            return {}

        if self.smoothing == "laplace":
            # Laplace-adjusted weights over observed successors only.
            # The +1 per word and +|V| denominator are kept so relative
            # ordering is correct; we just don't materialise entries for
            # the thousands of unseen words (they'd each get ~1/|V| and
            # almost never be sampled anyway).
            vocab_size = len(self.vocab)
            total = sum(counts.values()) + vocab_size
            probs = {word: (count + 1) / total for word, count in counts.items()}
        elif self.smoothing == "none":
            total = sum(counts.values())
            probs = {word: count / total for word, count in counts.items()}
        else:
            probs = {}

        self._prob_cache[state] = probs
        return probs

    def _backoff(self, state):
        """
        Stupid backoff: if we haven't seen this exact state, drop the oldest
        word and try with one less context word.  Now properly consults the
        lower-order frequency tables built during training.
        """
        probs = self._get_probs(state)
        if probs:
            return probs

        # try progressively shorter contexts using lower-order tables
        current = state
        while len(current) > 1:
            current = current[1:]
            probs = self._get_probs(current)
            if probs:
                return {w: p * self.backoff_discount for w, p in probs.items()}

        # last resort: unigram distribution
        if self._unigram_total > 0:
            return {w: c / self._unigram_total
                    for w, c in self._unigram_counts.items()}

        # absolute fallback: uniform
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

    # ------------------------------------------------------------------
    # Text generation
    # ------------------------------------------------------------------

    def _postprocess(self, output):
        """
        Clean up the raw token list before returning as a string:
        - remove consecutive duplicate tokens ("the the" -> "the")
        - ensure the output ends with terminal punctuation
        - attach punctuation to the preceding word (no leading space)

        Capitalisation is deliberately omitted — it would change tokens so
        they no longer match the training vocabulary, breaking perplexity
        and novel n-gram calculations on the generated output.
        """
        if not output:
            return ""

        deduped = [output[0]]
        for token in output[1:]:
            if token != deduped[-1]:
                deduped.append(token)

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
            return "error: model hasn't been trained yet", []

        if start_seed:
            words = start_seed.strip().split()
            if len(words) != self.order:
                return f"error: seed needs exactly {self.order} words for an order-{self.order} model", []
            state = tuple(words)
            if state not in self.frequencies and not use_backoff:
                return f"error: '{start_seed}' not seen in training data", []
        else:
            state = random.choice(list(self.frequencies.keys()))

        output = list(state)

        for _ in range(length):
            probs = self._backoff(state) if use_backoff else self._get_probs(state)
            if not probs:
                break
            output.append(self._sample(probs, temperature))
            state = tuple(output[-self.order:])

        return self._postprocess(output), output

    def grammar_check(self, text):
        """
        Basic checks on generated text — used in the evaluation section.
        Returns a dict of flags rather than a pass/fail so the report can
        quote specific numbers.
        """
        tokens = text.split()
        first_letter = next((c for c in text if c.isalpha()), None)
        return {
            "starts_capitalised": first_letter is not None and first_letter.isupper(),
            "ends_with_punctuation": bool(text.rstrip()) and text.rstrip()[-1] in '.!?',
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

    # ------------------------------------------------------------------
    # Perplexity — uses Jelinek-Mercer interpolation
    # ------------------------------------------------------------------

    def _interpolated_prob(self, state, word):
        """
        Compute P(word | state) using Jelinek-Mercer interpolation across
        all n-gram levels down to unigram.

        P(w|s) = lambda_n * P_ml(w|state)
               + lambda_{n-1} * P_ml(w|state[1:])
               + ...
               + lambda_1 * P_ml(w|state[-1:])
               + lambda_0 * P_uni(w)

        The lambdas are fixed weights that sum to 1.  This approach:
        - never returns zero for any word in the vocabulary
        - is consistent with how backoff-based generation works
        - produces perplexity values in a sensible range for English text

        The unigram level uses add-one smoothing so that words in the
        vocabulary but absent from training still receive a small non-zero
        probability, preventing infinite perplexity.
        """
        order = self.order
        n_levels = order + 1  # includes unigram level

        # lambda weights: quadratic weighting gives most mass to highest order
        # order=1: [1, 4] -> [0.2, 0.8]
        # order=2: [1, 4, 9] -> [~0.07, ~0.29, ~0.64]
        # order=3: [1, 4, 9, 16] -> [~0.03, ~0.13, ~0.30, ~0.53]
        raw = [(i + 1) ** 2 for i in range(n_levels)]
        total_raw = sum(raw)
        lambdas = [r / total_raw for r in raw]

        prob = 0.0

        # level 0: unigram P(w) with add-one smoothing
        vocab_size = len(self.vocab)
        if self._unigram_total > 0:
            p_uni = (self._unigram_counts.get(word, 0) + 1) / (self._unigram_total + vocab_size)
        else:
            p_uni = 1.0 / max(vocab_size, 1)
        prob += lambdas[0] * p_uni

        # levels 1 .. order: progressively longer contexts
        for level in range(1, n_levels):
            # context of length `level`
            if level <= len(state):
                ctx = state[-level:] if level < len(state) else state
            else:
                # state shorter than this level — fall back to unigram
                prob += lambdas[level] * p_uni
                continue

            counts = self._counts_for_state(ctx)
            if counts:
                total = sum(counts.values())
                p_ml = counts.get(word, 0) / total
            else:
                p_ml = 0.0

            prob += lambdas[level] * p_ml

        return max(prob, 1e-10)

    def _get_prob_of(self, state, word):
        """
        P(word | state) — used by perplexity.
        Uses interpolated probability across all n-gram levels so the
        measurement is consistent with how the model actually generates.
        """
        return self._interpolated_prob(state, word)

    def perplexity(self, tokens):
        """
        Perplexity = exp(-1/N * sum(log P(w_i | context)))

        Measures how "surprised" the model is by a sequence.
        Lower = more coherent / better fit. Higher = model struggles.

        Uses interpolated probabilities across all n-gram levels so every
        token contributes (no tokens are skipped) and the metric reflects
        the model's actual predictive ability.
        """
        if len(tokens) <= self.order:
            raise ValueError(f"need more than {self.order} tokens")

        log_prob_sum = 0.0
        count = 0

        for i in range(len(tokens) - self.order):
            state = tuple(tokens[i: i + self.order])
            word = tokens[i + self.order]

            prob = self._get_prob_of(state, word)
            log_prob_sum += math.log(prob)
            count += 1

        if count == 0:
            print("warning: no tokens to evaluate, returning inf")
            return float('inf')

        return math.exp(-log_prob_sum / count)

    # ------------------------------------------------------------------
    # Novel n-gram ratio
    # ------------------------------------------------------------------

    def novel_ngram_ratio(self, text):
        """
        What fraction of (order+1)-grams in the output never appeared in the
        training corpus? High = model is combining words in new ways. Low =
        basically reproducing training sequences.

        Accepts either a string or an already-tokenised list. Pass a list when
        you have pipeline tokens to avoid splitting on spaces (which would break
        on punctuation attached to words by _postprocess).
        """
        if not hasattr(self, 'training_ngrams') or not self.training_ngrams:
            raise RuntimeError("training_ngrams not available — retrain the model")

        # accept pre-tokenised list to avoid the text.split() pitfall where
        # _postprocess glues punctuation to words ("raven." != "raven" + ".")
        tokens = text if isinstance(text, list) else text.split()
        n = self.order + 1
        if len(tokens) < n:
            return 0.0

        output_ngrams = [tuple(tokens[i: i + n]) for i in range(len(tokens) - (n - 1))]
        novel = sum(1 for ng in output_ngrams if ng not in self.training_ngrams)
        return novel / len(output_ngrams)

    # ------------------------------------------------------------------
    # Stats / comparison
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, filepath):
        """Serialize the model to JSON."""
        # convert lower-order tables for serialisation
        lower_serialised = {}
        for k, table in self._lower_order.items():
            lower_serialised[str(k)] = {
                " ".join(state): dict(nexts)
                for state, nexts in table.items()
            }

        data = {
            "order": self.order,
            "smoothing": self.smoothing,
            "backoff_discount": self.backoff_discount,
            "vocab": list(self.vocab),
            "frequencies": {" ".join(state): dict(nexts) for state, nexts in self.frequencies.items()},
            "lower_order": lower_serialised,
            "unigram_counts": dict(self._unigram_counts),
            "unigram_total": self._unigram_total,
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

        # restore lower-order tables
        model._lower_order = {}
        for k_str, table_data in data.get("lower_order", {}).items():
            k = int(k_str)
            table = defaultdict(lambda: defaultdict(int))
            for state_str, nexts in table_data.items():
                state = tuple(state_str.split())
                for word, count in nexts.items():
                    table[state][word] = count
            model._lower_order[k] = table

        # restore unigram counts
        raw_counts = data.get("unigram_counts", {})
        model._unigram_counts = Counter({k: int(v) for k, v in raw_counts.items()})
        model._unigram_total = data.get("unigram_total", sum(model._unigram_counts.values()))

        stats = data.get("stats", {})
        print(f"loaded model: {stats.get('unique_states', '?'):,} states, vocab: {stats.get('vocab_size', '?'):,}")
        return model
