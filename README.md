# Markov Chain Text Generator

Final year project — Mohammed Botan  
Aston University, CS3IP  
Supervisor: Elizabeth Wanner

## Overview

This project implements a Markov chain-based text generation system supporting configurable model order, Laplace smoothing, stupid backoff, and temperature-controlled sampling. The system is fully offline and designed to run on consumer hardware without GPU or cloud infrastructure. The only runtime dependency is BeautifulSoup4, used for HTML corpus parsing.

## Features

### Core algorithm
- **Variable-order Markov chains** — supports orders 1, 2, 3 (order 2 / trigram recommended)
- **Laplace smoothing** — prevents zero-probability transitions for unseen n-grams
- **Stupid backoff** — degrades gracefully to lower-order contexts when a state is unseen
- **Jelinek-Mercer interpolation** — used for perplexity calculation across all n-gram levels
- **Temperature sampling** — controls output randomness/creativity

### Key capabilities
- Train on any `.txt` or `.html` corpus
- Save and load trained models as human-readable JSON
- Inspect learned probability distributions for any state
- GUI and programmatic interfaces
- Built-in evaluation: perplexity, novel n-gram ratio, Flesch-Kincaid grade

## Installation

```bash
git clone <repo-url>
cd markovchain-textgeneration
pip install -r requirements.txt
```

Requirements: Python 3.8+, BeautifulSoup4 (HTML parsing only), pytest (testing only).

## Usage

### GUI (recommended)

```bash
python app.py
```

The GUI provides:
- **Train panel** — select one or more `.txt`/`.html` files, choose model order (1–3) and smoothing method, then press Train. For a single file, a 90/10 train/test split is performed automatically and held-out perplexity is shown in Model Stats.
- **Generate panel** — enter an optional seed phrase (exactly `order` words), adjust length and temperature sliders, press Generate. Perplexity, novel 5-gram ratio, and FK grade are shown for each output.
- **Export** — Save Output writes generated text to `.txt`; Export Session Log writes all generations in the session to CSV.

### Programmatic usage

```python
from src.preprocessing import TextPipeline
from src.markov import MarkovChain

pipeline = TextPipeline()
tokens = pipeline.process_file("data/raw/mybook.txt")
train_tokens, test_tokens = pipeline.split_train_test(tokens, test_ratio=0.1)

model = MarkovChain(order=2, smoothing="laplace")
model.train(train_tokens)

print(model.perplexity(test_tokens))
text, token_list = model.generate(length=50, temperature=1.0)
print(text)

model.save_model("models/mymodel.json")
```

### Loading a saved model

```python
model = MarkovChain.load_model("models/mymodel.json")
text, _ = model.generate(length=50, start_seed="I know")
print(text)
```

## How it works

### Markov chains

The model learns transition probabilities from a training corpus. For an order-2 (trigram) model, the state is the previous two words and the model predicts what comes next:

```
corpus: "I like dogs. I don't like cats."

learns:
("I", "like")    -> {"dogs": 0.5, "cats": 0.5}
("like", "dogs") -> {".": 1.0}
("I", "don't")   -> {"like": 1.0}
```

### Smoothing

Laplace (add-one) smoothing prevents unseen n-grams from receiving a probability of zero:

```
P(word | context) = (count(context, word) + 1) / (count(context) + |V|)
```

### Backoff

When a full context has no observed successors, the model backs off to shorter contexts using the stupid backoff algorithm (Brants et al., 2007), applying a discount factor of 0.4 per level:

```
("the", "quick", "brown") not found → try ("quick", "brown") × 0.4
("quick", "brown") not found        → try ("brown") × 0.4
fallback                            → unigram distribution
```

Lower-order frequency tables are built at training time so backoff lookups are O(1).

### Temperature sampling

Temperature scales the probability distribution before sampling:

```
P'(w) = P(w)^(1/T) / sum(P(w_i)^(1/T))
```

- `T < 1.0` — sharpens distribution, more predictable output
- `T = 1.0` — unmodified distribution
- `T > 1.0` — flattens distribution, more creative/random output

## Project structure

```
markovchain-textgeneration/
├── app.py                  # GUI interface (Tkinter)
├── requirements.txt        # runtime and test dependencies
├── src/
│   ├── markov.py           # MarkovChain class
│   └── preprocessing.py    # TextPipeline class
├── data/
│   ├── raw/                # place input .txt/.html files here
│   └── processed/          # tokenised JSON cache (auto-generated)
├── models/                 # saved model JSON files
├── results/                # evaluation CSV exports
└── tests/
    ├── conftest.py         # shared fixtures
    └── test_basic.py       # 14 unit tests
```

## Testing

```bash
python -m pytest tests/ -v
```

12 of 14 tests pass. The two known issues are:

- `test_laplace_smoothing_nonzero_for_unseen_words` — the test asserts that `_get_probs` materialises the full vocabulary, but the method deliberately omits unseen words for memory efficiency. The smoothing logic is correct; the test expectation is wrong.
- `test_high_temperature_produces_more_variety_than_low` — probabilistically weird on small corpora; the assertion holds on average but can fail 

## Evaluation metrics

| Metric | Description |
|---|---|
| Held-out perplexity | Model uncertainty on withheld 10% of corpus. Lower = better fit. |
| Novel n-gram ratio | Fraction of output n-grams not seen verbatim in training. Higher = more original. |
| Flesch-Kincaid grade | US school grade level readability. Used to compare output register against training corpus. |

## Limitations

- No semantic understanding — generation is statistical pattern matching only
- Cannot maintain long-range dependencies (pronoun agreement, open quotation marks, enumerated lists)
- Higher orders require larger corpora to avoid sparsity and verbatim reproduction
- Training on corpora above ~100k tokens requires significant RAM due to Python dict overhead

## References

- Markov, A.A. (1913). An example of statistical investigation of the text Eugene Onegin.
- Shannon, C.E. (1948). A mathematical theory of communication. Bell System Technical Journal.
- Brants et al. (2007). Large language models in machine translation. EMNLP-CoNLL.
- Kincaid et al. (1980). Development and test of a computer readability editing system.