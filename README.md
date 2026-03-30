# markov chain text generator

final year project - mohammed botan  
aston university, cs3ip  
supervisor: elizabeth wanner

## overview

this project implements a markov chain-based text generation system with advanced features like smoothing, temperature control, and backoff handling. the goal is to create a flexible, interpretable text generator that can be trained on any text corpus.

## features

### core algorithm
- **variable-order markov chains** - supports orders 1, 2, 3 (default: 2)
- **laplace smoothing** - handles unseen word combinations gracefully
- **stupid backoff** - degrades to lower orders when context not found
- **temperature sampling** - control randomness/creativity of output

### key capabilities
- train on any text or html corpus
- save and load trained models
- inspect learned probability distributions
- compare different model configurations
- multiple generation modes

## installation

```bash
# clone repo
git clone <repo-url>
cd markovchain-textgeneration

# install dependencies
pip install -r requirements.txt
```

## quick start

```bash
# 1. put your text files in data/raw/
# 2. process them into tokens
python process_data.py

# 3. train and generate
python main.py --train data/raw/yourfile.txt --save models/mymodel.json

# 4. generate text
python main.py --model models/mymodel.json --length 100
```

## usage examples

### basic generation
```bash
# train from a book
python main.py --train data/raw/shakespeare.txt --save models/shakespeare.json

# generate 50 words
python main.py --model models/shakespeare.json --length 50

# generate with seed words
python main.py --model models/shakespeare.json --seed "to be" --length 40
```

### temperature control
temperature controls randomness:
- **< 1.0**: more predictable, coherent
- **= 1.0**: normal sampling
- **> 1.0**: more creative, random

```bash
# more coherent
python main.py --model models/shakespeare.json --temperature 0.7

# more creative
python main.py --model models/shakespeare.json --temperature 1.5

# compare multiple temperatures
python main.py --model models/shakespeare.json --compare-temps
```

### model analysis
```bash
# show model statistics
python main.py --model models/shakespeare.json --stats

# inspect what model learned for specific words
python main.py --model models/shakespeare.json --inspect "to be"

# compare different orders
python main.py --train data/raw/book.txt --compare-orders
```

## how it works

### markov chains
the model learns patterns from text:
- looks at N previous words (the "state")
- predicts what word comes next
- builds a probability distribution

example with order 2:
```
text: "the cat sat on the mat"

learns:
("the", "cat") -> "sat"
("cat", "sat") -> "on"
("sat", "on") -> "the"
```

### smoothing
problem: what if we ask for a word combination that wasn't in training?

solution: **laplace smoothing** (add-one)
- gives every word a small non-zero probability
- formula: P(word) = (count + 1) / (total + vocab_size)

### backoff
if we haven't seen a full context, try shorter context:
- ("the", "quick", "brown") not found? try ("quick", "brown")
- ("quick", "brown") not found? try ("brown")
- apply discount factor (0.4) to backoff probabilities

### temperature
controls how deterministic vs random the output is:
- scales probabilities: P'(w) = P(w)^(1/T)
- low T: picks high-probability words more often
- high T: flattens distribution, more random

## project structure

```
markovchain-textgeneration/
├── main.py                 # main program with CLI
├── process_data.py         # preprocessing pipeline
├── src/
│   ├── markov.py          # markov chain implementation
│   └── preprocessing.py   # text cleaning and tokenization
├── data/
│   ├── raw/              # put your .txt/.html files here
│   └── processed/        # tokenized output (json)
├── models/               # saved models
├── tests/                # unit tests
└── results/              # evaluation results
```

## technical details

### model storage
models are saved as JSON with:
- order and smoothing settings
- complete frequency table
- vocabulary
- statistics

### performance
- training: O(n) where n = number of tokens
- generation: O(m) where m = output length
- memory: depends on corpus size and order

typical stats for 100k token corpus (order 2):
- states: ~20-30k
- vocab: ~5-10k
- file size: ~1-5 MB

## limitations

- no semantic understanding (just pattern matching)
- output quality depends heavily on training data
- higher orders need more data to avoid sparsity
- can produce nonsensical output if context is rare

## future improvements

- [ ] add more smoothing methods (kneser-ney, etc.)
- [ ] implement beam search for better generation
- [ ] add evaluation metrics (perplexity, etc.)
- [ ] optimize for larger corpora
- [ ] web interface for easier interaction

## references

- markov, a.a. (1913). "example of statistical investigation"
- brants et al. (2007). "large language models in machine translation"
- chen & goodman (1999). "an empirical study of smoothing techniques"

## testing

```bash
# run tests
python -m pytest tests/

# specific test
python tests/test_basic.py
```

## license

see LICENSE file
