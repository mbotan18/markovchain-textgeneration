import random
import json
import math
import sys
from collections import defaultdict, Counter


class MarkovChain:
    # Markov chain text generator
    # order = how many previous words we use as context (2 = trigram)
    # smoothing = "laplace" or "none"
    # backoff_discount = penalty when we fall back to a shorter context

    def __init__(self, order=2, smoothing="laplace", backoff_discount=0.4):
        self.order = order
        self.smoothing = smoothing
        self.backoff_discount = backoff_discount

        # main table: {(w1, w2): {next_word: count}}
        self.frequencies = defaultdict(lambda: defaultdict(int))

        # extra tables for shorter contexts (used for backoff)
        self._lower_order = {}

        self.vocab = set()

        # unigram (single word) counts, needed for perplexity
        self._unigram_counts = Counter()
        self._unigram_total = 0

        # cache so we don't recompute the same probs over and over
        self._prob_cache = {}

    # ---------- Training ----------

    def train(self, tokens, show_progress=True):
        # build frequency table from list of tokens
        if len(tokens) <= self.order:
            raise ValueError("need more than " + str(self.order) + " tokens to train")

        # reset everything in case train is called twice
        self.frequencies = defaultdict(lambda: defaultdict(int))
        self._lower_order = {}
        self.vocab = set(tokens)
        self._prob_cache = {}

        total = len(tokens) - self.order

        if show_progress:
            print("training on " + str(total) + " n-grams...")

        # slide window through tokens, counting (state -> next word)
        for i in range(total):
            state = tuple(tokens[i:i + self.order])
            next_word = tokens[i + self.order]
            self.frequencies[state][next_word] += 1

            # progress bar
            if show_progress and i % max(1, total // 40) == 0:
                pct = int(i * 100 / total)
                filled = pct // 2
                bar = "#" * filled + "." * (50 - filled)
                sys.stdout.write("\r[" + bar + "] " + str(pct) + "%")
                sys.stdout.flush()

        if show_progress:
            sys.stdout.write("\r[" + "#" * 50 + "] 100%\n")
            print("done! " + str(len(self.frequencies)) + " states, vocab = " + str(len(self.vocab)))

        # build lower-order tables (for backoff)
        for k in range(1, self.order):
            table = defaultdict(lambda: defaultdict(int))
            for i in range(len(tokens) - k):
                state = tuple(tokens[i:i + k])
                table[state][tokens[i + k]] += 1
            self._lower_order[k] = table

        # unigram counts
        self._unigram_counts = Counter(tokens)
        self._unigram_total = len(tokens)

        # store (order+1)-grams so we can check novel n-gram ratio later
        n = self.order + 1
        self.training_ngrams = set()
        for i in range(len(tokens) - (n - 1)):
            self.training_ngrams.add(tuple(tokens[i:i + n]))

    # ---------- Probability helpers ----------

    def _counts_for_state(self, state):
        # look up successor counts for any state length
        k = len(state)
        if k == self.order:
            return self.frequencies.get(state, {})
        if k in self._lower_order:
            return self._lower_order[k].get(state, {})
        return {}

    def _get_probs(self, state):
        # turn counts into probabilities for sampling
        if state in self._prob_cache:
            return self._prob_cache[state]

        counts = self._counts_for_state(state)

        if not counts:
            return {}

        probs = {}
        if self.smoothing == "laplace":
            # add-one smoothing (only on observed words to save memory)
            vocab_size = len(self.vocab)
            total = sum(counts.values()) + vocab_size
            for word in counts:
                probs[word] = (counts[word] + 1) / total
        elif self.smoothing == "none":
            total = sum(counts.values())
            for word in counts:
                probs[word] = counts[word] / total

        self._prob_cache[state] = probs
        return probs

    def _backoff(self, state):
        # stupid backoff: if state not found, chop off the first word and try again
        probs = self._get_probs(state)
        if probs:
            return probs

        # try shorter and shorter contexts
        current = state
        while len(current) > 1:
            current = current[1:]
            probs = self._get_probs(current)
            if probs:
                # apply the backoff discount
                result = {}
                for w in probs:
                    result[w] = probs[w] * self.backoff_discount
                return result

        # fallback: unigram distribution
        if self._unigram_total > 0:
            result = {}
            for w in self._unigram_counts:
                result[w] = self._unigram_counts[w] / self._unigram_total
            return result

        # last resort: uniform over vocab
        result = {}
        for w in self.vocab:
            result[w] = 1.0 / len(self.vocab)
        return result

    def _sample(self, probs, temperature=1.0):
        # pick a word based on the probabilities
        # temperature > 1 = more random, < 1 = more predictable
        if not probs:
            return random.choice(list(self.vocab))

        words = list(probs.keys())
        weights = list(probs.values())

        if temperature != 1.0:
            # apply temperature scaling: p^(1/T)
            new_weights = []
            for p in weights:
                new_weights.append(p ** (1.0 / temperature))
            total = sum(new_weights)
            if total == 0:
                return random.choice(words)
            weights = [w / total for w in new_weights]

        return random.choices(words, weights=weights)[0]

    # ---------- Text generation ----------

    def _postprocess(self, output):
        # clean up output before returning it as a string
        if not output:
            return ""

        # remove consecutive duplicates ("the the" -> "the")
        deduped = [output[0]]
        for tok in output[1:]:
            if tok != deduped[-1]:
                deduped.append(tok)

        # make sure it ends with a full stop / ! / ?
        if deduped[-1] not in {".", "!", "?"}:
            deduped.append(".")

        # don't put a space before punctuation
        no_space_before = set(",.'!?;:—–…\u201c\u201d\u2018\u2019()")
        result = [deduped[0]]
        for tok in deduped[1:]:
            if tok in no_space_before:
                result.append(tok)
            else:
                result.append(" " + tok)

        return "".join(result)

    def generate(self, length=50, start_seed=None, temperature=1.0, use_backoff=True):
        # generate text one word at a time
        if not self.frequencies:
            return "error: model hasn't been trained yet", []

        # pick starting state
        if start_seed:
            words = start_seed.strip().split()
            if len(words) != self.order:
                return "error: seed needs exactly " + str(self.order) + " words", []
            state = tuple(words)
            if state not in self.frequencies and not use_backoff:
                return "error: '" + start_seed + "' not in training data", []
        else:
            state = random.choice(list(self.frequencies.keys()))

        output = list(state)

        # sample next word `length` times
        for _ in range(length):
            if use_backoff:
                probs = self._backoff(state)
            else:
                probs = self._get_probs(state)
            if not probs:
                break
            next_word = self._sample(probs, temperature)
            output.append(next_word)
            state = tuple(output[-self.order:])

        return self._postprocess(output), output

    def grammar_check(self, text):
        # quick sanity checks on generated text
        tokens = text.split()

        # find first letter in the string (skip punctuation at the start)
        first_letter = None
        for c in text:
            if c.isalpha():
                first_letter = c
                break

        starts_cap = first_letter is not None and first_letter.isupper()
        ends_punct = bool(text.rstrip()) and text.rstrip()[-1] in ".!?"

        # check for repeated words like "the the"
        repeated = False
        for i in range(len(tokens) - 1):
            if tokens[i].lower() == tokens[i + 1].lower():
                repeated = True
                break

        return {
            "starts_capitalised": starts_cap,
            "ends_with_punctuation": ends_punct,
            "has_repeated_tokens": repeated,
            "token_count": len(tokens),
        }

    def inspect_state(self, state_words):
        # print the top 10 most likely next words for a state
        if isinstance(state_words, str):
            state = tuple(state_words.split())
        else:
            state = tuple(state_words)

        if len(state) != self.order:
            print("error: state must be " + str(self.order) + " words")
            return

        probs = self._get_probs(state)
        if not probs:
            print("state " + str(state) + " not found")
            return

        counts = self.frequencies.get(state, {})
        total = sum(counts.values())

        print("\nstate: " + str(state) + "  (seen " + str(total) + " times)")
        print("\n" + "word".ljust(15) + " " + "count".ljust(8) + " probability")
        print("-" * 40)

        # sort by probability, highest first
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        for word, prob in sorted_probs[:10]:
            c = counts.get(word, 0)
            print(word.ljust(15) + " " + str(c).ljust(8) + " " +
                  "{:.4f}".format(prob) + " ({:.2f}%)".format(prob * 100))

    # ---------- Perplexity ----------

    def _interpolated_prob(self, state, word):
        # compute P(word|state) by mixing probabilities at all n-gram levels
        # this is called Jelinek-Mercer interpolation
        # We use quadratic weights so the longest context has the most influence

        order = self.order
        n_levels = order + 1  # include unigram level

        # work out lambda weights (they sum to 1)
        raw = [(i + 1) ** 2 for i in range(n_levels)]
        total_raw = sum(raw)
        lambdas = [r / total_raw for r in raw]

        prob = 0.0
        vocab_size = len(self.vocab)

        # unigram probability (with add-one smoothing so it's never zero)
        if self._unigram_total > 0:
            p_uni = (self._unigram_counts.get(word, 0) + 1) / (self._unigram_total + vocab_size)
        else:
            p_uni = 1.0 / max(vocab_size, 1)
        prob += lambdas[0] * p_uni

        # then add contributions for each higher level
        for level in range(1, n_levels):
            if level <= len(state):
                if level < len(state):
                    ctx = state[-level:]
                else:
                    ctx = state
            else:
                # context shorter than this level, fall back to unigram
                prob += lambdas[level] * p_uni
                continue

            counts = self._counts_for_state(ctx)
            if counts:
                total = sum(counts.values())
                p_ml = counts.get(word, 0) / total
            else:
                p_ml = 0.0

            prob += lambdas[level] * p_ml

        # keep it safely above 0 to avoid log(0)
        return max(prob, 1e-10)

    def _get_prob_of(self, state, word):
        # just calls the interpolated version
        return self._interpolated_prob(state, word)

    def perplexity(self, tokens):
        # perplexity = exp(-1/N * sum(log P(w|context)))
        # lower = model "understands" the text better
        if len(tokens) <= self.order:
            raise ValueError("need more than " + str(self.order) + " tokens")

        log_prob_sum = 0.0
        count = 0

        for i in range(len(tokens) - self.order):
            state = tuple(tokens[i:i + self.order])
            word = tokens[i + self.order]
            p = self._get_prob_of(state, word)
            log_prob_sum += math.log(p)
            count += 1

        if count == 0:
            print("warning: no tokens to evaluate")
            return float("inf")

        return math.exp(-log_prob_sum / count)

    # ---------- Novel n-gram ratio ----------

    def novel_ngram_ratio(self, text):
        # what fraction of output n-grams weren't in the training data?
        # if it's close to 0, the model is just copying training sentences
        if not hasattr(self, "training_ngrams") or not self.training_ngrams:
            raise RuntimeError("training_ngrams missing, retrain the model")

        # accept either a string or a list of tokens
        if isinstance(text, list):
            tokens = text
        else:
            tokens = text.split()

        n = self.order + 1
        if len(tokens) < n:
            return 0.0

        output_ngrams = []
        for i in range(len(tokens) - (n - 1)):
            output_ngrams.append(tuple(tokens[i:i + n]))

        novel = 0
        for ng in output_ngrams:
            if ng not in self.training_ngrams:
                novel += 1

        return novel / len(output_ngrams)

    # ---------- Stats / comparison ----------

    def get_stats(self):
        # returns a dict of stats about the model
        if not self.frequencies:
            return {"error": "model not trained"}

        successor_counts = [len(nexts) for nexts in self.frequencies.values()]
        avg_succ = sum(successor_counts) / len(successor_counts)

        total_trans = 0
        for v in self.frequencies.values():
            total_trans += sum(v.values())

        return {
            "order": self.order,
            "smoothing": self.smoothing,
            "unique_states": len(self.frequencies),
            "vocab_size": len(self.vocab),
            "avg_successors_per_state": round(avg_succ, 2),
            "total_transitions": total_trans,
        }

    def compare_to_corpus(self, generated_text, pipeline):
        # compares generated text readability to the corpus
        gen_grade = pipeline.flesch_kincaid_grade(generated_text)
        corpus_grade = None
        if hasattr(self, "_corpus_text"):
            corpus_grade = pipeline.flesch_kincaid_grade(self._corpus_text)

        diff = None
        if corpus_grade is not None:
            diff = round(abs(gen_grade - corpus_grade), 2)

        return {
            "generated_fk_grade": gen_grade,
            "corpus_fk_grade": corpus_grade,
            "grade_difference": diff,
            "novel_ngram_ratio": self.novel_ngram_ratio(generated_text),
        }

    # ---------- Save / load ----------

    def save_model(self, filepath):
        # save the trained model to a JSON file
        # we have to convert tuples to strings since JSON doesn't support tuple keys

        lower_serialised = {}
        for k, table in self._lower_order.items():
            inner = {}
            for state, nexts in table.items():
                inner[" ".join(state)] = dict(nexts)
            lower_serialised[str(k)] = inner

        freq_serialised = {}
        for state, nexts in self.frequencies.items():
            freq_serialised[" ".join(state)] = dict(nexts)

        training_ngrams_list = []
        for ng in getattr(self, "training_ngrams", set()):
            training_ngrams_list.append(list(ng))

        data = {
            "order": self.order,
            "smoothing": self.smoothing,
            "backoff_discount": self.backoff_discount,
            "vocab": list(self.vocab),
            "frequencies": freq_serialised,
            "lower_order": lower_serialised,
            "unigram_counts": dict(self._unigram_counts),
            "unigram_total": self._unigram_total,
            "training_ngrams": training_ngrams_list,
            "stats": self.get_stats(),
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print("saved model to " + filepath)

    @classmethod
    def load_model(cls, filepath):
        # load a model from a JSON file
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = cls(
            order=data["order"],
            smoothing=data["smoothing"],
            backoff_discount=data.get("backoff_discount", 0.4),
        )
        model.vocab = set(data["vocab"])
        model.training_ngrams = set()
        for ng in data.get("training_ngrams", []):
            model.training_ngrams.add(tuple(ng))

        # rebuild frequencies
        model.frequencies = defaultdict(lambda: defaultdict(int))
        for state_str, nexts in data["frequencies"].items():
            state = tuple(state_str.split())
            for word, count in nexts.items():
                model.frequencies[state][word] = count

        # rebuild lower-order tables
        model._lower_order = {}
        for k_str, table_data in data.get("lower_order", {}).items():
            k = int(k_str)
            table = defaultdict(lambda: defaultdict(int))
            for state_str, nexts in table_data.items():
                state = tuple(state_str.split())
                for word, count in nexts.items():
                    table[state][word] = count
            model._lower_order[k] = table

        # rebuild unigram counts
        raw_counts = data.get("unigram_counts", {})
        model._unigram_counts = Counter()
        for k, v in raw_counts.items():
            model._unigram_counts[k] = int(v)
        model._unigram_total = data.get("unigram_total", sum(model._unigram_counts.values()))

        stats = data.get("stats", {})
        print("loaded model: " + str(stats.get("unique_states", "?")) +
              " states, vocab = " + str(stats.get("vocab_size", "?")))
        return model