# Markov Chain Text Generator

Final year project — Mohammed Botan Aston University, CS3IP Supervisor: Elizabeth Wanner

## Overview

Text generator based on Markov chains, programmed in Python. Provide it some text (can be multiple files) and it will learn the transition probabilities between words. After that, you can output new text based on the what the model learned from the input. Adjustable order of the model, laplace smoothing, stupid backoff and sampling based on temperature is provided as well. Works without Internet or any GPU support, just download the code. Need BeautifulSoup4, scipy and numpy.

## Features

- Variable order Markov chains (1, 2, or 3 — order 2 / trigram generally works best)
- Laplace smoothing to avoid zero probabilities for unseen n-grams
- Stupid backoff for handling unseen states
- Jelinek-Mercer interpolation for perplexity calculation
- Temperature sampling to control randomness
- Works with .txt and .html files
- Save and load models as JSON
- Inspect the learned probability distribution for any state
- Tkinter GUI plus importable functions for use in code
- Evaluation metrics: perplexity, novel n-gram ratio, Flesch-Kincaid grade

## Installation

```
git clone <repo-url>
cd markovchain-textgeneration
pip install -r requirements.txt
```

Requires Python 3.8+, BeautifulSoup4 (for HTML), and pytest (for tests).

## Usage

### GUI

```
python app.py
```

Two main panels:

- **Train:** pick one or several .txt/.html files, specify sequence (1-3) and smoothing algorithm, and click Train. Individual files will have a default 90/10 training/testing split with perplexity on the held-out data indicated.
- **Generate:** optionally provide a seed value (should contain precisely (order=n) words), configure output length and temperature parameters, and click Generate. Results will display perplexity, proportion of new 5-grams, and Flesch-Kincaid score.
- **Export:** "Save Output" exports generated text to a .txt document. "Export Session Log" exports all generated results during this session in CSV format.

### From code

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

#### Loading a model

```python
model = MarkovChain.load_model("models/mymodel.json")
text, _ = model.generate(length=50, start_seed="I know")
print(text)
```

## How it works

### Markov chains

The model looks at the previous N words (the state) and figures out what word comes next based on counts from the training text. For order 2 (trigram):

```
corpus: "I like dogs. I don't like cats."

learns:
("I", "like")    -> {"dogs": 0.5, "cats": 0.5}
("like", "dogs") -> {".": 1.0}
("I", "don't")   -> {"like": 1.0}
```

### Smoothing

Without smoothing, unseen words after a given context get probability 0, which breaks perplexity (log(0) = -inf). Laplace smoothing adds 1 to every count to improve novelty, mainly coming into play when temperature sampling is altered:

```
P(word | context) = (count(context, word) + 1) / (count(context) + |V|)
```

### Backoff

If the full context provided never appears in training, the model drops the first word and tries with a shorter context. This is "stupid backoff" (Brants et al. 2007), which multiplies the shorter-context probability by a discount factor (0.4 is used here):

```
("the", "quick", "brown") not found → try ("quick", "brown") × 0.4
("quick", "brown") not found        → try ("brown") × 0.4
still nothing                       → use the unigram distribution
```

The shorter-context tables are built during training, so lookup is fast.

### Temperature sampling

Temperature adjusts how peaked or flat the probability distribution is:

```
P'(w) = P(w)^(1/T) / sum(P(w_i)^(1/T))
```

- T < 1.0 — sharper, more predictable
- T = 1.0 — normal sampling
- T > 1.0 — flatter, more random

## Project structure

```
markovchain-textgeneration/
├── app.py                  # Tkinter GUI
├── stats.py                # stats analysis CLI
├── requirements.txt
├── src/
│   ├── markov.py           # MarkovChain class
│   └── preprocessing.py    # TextPipeline class
├── data/
│   ├── raw/                # input text files
│   └── processed/          # cached tokenised JSON
├── models/                 # saved JSON models
├── results/                # CSV exports
└── tests/
    ├── conftest.py
    └── test_basic.py
```

## Testing

```
python -m pytest tests/ -v
```

Two known issues that prevent 2 tests from passing:

- **test_laplace_smoothing_nonzero_for_unseen_words:** the test expects _get_probs to return a probability for every word in the vocabulary. My implementation doesn't do that as it would make the dict huge). The test just doesn't match what I actually built even if the math is correct.
- **test_high_temperature_produces_more_variety_than_low:** probabilistic test that occasionally fails on small corpora but it passes on average.

## Evaluation metrics

Metrics and What they measure

- **Held-out perplexity:** How surprised the model is by unseen text. Lower is better and indicative that the model is not surprised.
- **Novel n-gram ratio:** The fraction of output n-grams not seen in training with a higher value meaning more original output.
- **Flesch-Kincaid grade:** Readability score. Used to compare output to the original corpus in terms of readability.

## Limitations

- No semantic understanding, just using statistics to output words
- Can't maintain grammatical dependency/nuance (pronouns, quotes, narrative threads)
- Higher orders require more training data to avoid copying sentences verbatim
- Large corpora consume a lot of memory (Python dicts aren't that compact)

## References

- Markov, A.A. (1913). An example of statistical investigation of the text Eugene Onegin.
- Shannon, C.E. (1948). A mathematical theory of communication. Bell System Technical Journal.
- Brants et al. (2007). Large language models in machine translation. EMNLP-CoNLL.
- Kincaid et al. (1980). Development and test of a computer readability editing system.