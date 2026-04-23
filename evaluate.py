"""
Batch evaluation script — runs Tests 1–4 from the report end-to-end
and also supports the unigram / verbatim / random baselines for Table 5.5.

Produces one CSV per test with n=100 generations per condition, plus a summary
file with means and 95% confidence intervals.

No scipy / numpy required — stays within the dependency-free promise of the
deployed system.

Usage:
    # run all four tests
    python evaluate.py --corpus data/raw/dorian_gray.txt \\
        --corpora data/raw/usher.txt data/raw/jekyll.txt data/raw/dorian_gray.txt \\
        --out results/

    # run a single test
    python evaluate.py --test 1 --corpus data/raw/dorian_gray.txt --out results/

    # run only the Table 5.5 baselines
    python evaluate.py --test baselines --corpus data/raw/dorian_gray.txt --out results/
"""

import argparse
import csv
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from src.markov import MarkovChain
from src.preprocessing import TextPipeline


N_GENS = 100
GEN_LENGTH = 50


def ci95(values):
    """95% confidence interval half-width using t-distribution."""
    if len(values) < 2:
        return 0.0
    # two-sided t critical values for 95% CI
    t_crit = {10: 2.228, 20: 2.086, 30: 2.042, 50: 2.009, 100: 1.984, 200: 1.972}
    closest = min(t_crit.keys(), key=lambda k: abs(k - len(values)))
    t = t_crit[closest]
    return t * statistics.stdev(values) / math.sqrt(len(values))


def summarise(label, values):
    m = statistics.mean(values)
    h = ci95(values)
    return (f"{label:<25}  mean={m:>8.3f}  95% CI=[{m-h:>7.3f}, {m+h:>7.3f}]  "
            f"min={min(values):>7.3f}  max={max(values):>7.3f}  n={len(values)}")


# ---------------------------------------------------------------------------
# Main-model conditions (Tests 1–4)
# ---------------------------------------------------------------------------

def run_condition(model, pipeline, train_tokens, label, n=N_GENS, length=GEN_LENGTH, temperature=1.0):
    """Generate n samples with a trained model, return per-sample metric dicts."""
    corpus_fk = pipeline.flesch_kincaid_grade(" ".join(train_tokens))
    rows = []
    for i in range(n):
        text, gen_tokens = model.generate(length=length, temperature=temperature)
        try:
            gen_ppl = model.perplexity(gen_tokens) if len(gen_tokens) > model.order else float("nan")
        except ValueError:
            gen_ppl = float("nan")
        novel = model.novel_ngram_ratio(gen_tokens)
        fk = pipeline.flesch_kincaid_grade(text)
        gc = model.grammar_check(text)
        rows.append({
            "condition": label,
            "i": i + 1,
            "gen_ppl": round(gen_ppl, 4) if not math.isnan(gen_ppl) else "",
            "novel_5gram_ratio": round(novel, 4),
            "fk_grade": round(fk, 2),
            "fk_abs_error": round(abs(fk - corpus_fk), 2),
            "corpus_fk": round(corpus_fk, 2),
            "starts_capitalised": gc["starts_capitalised"],
            "ends_with_punctuation": gc["ends_with_punctuation"],
            "has_repeated_tokens": gc["has_repeated_tokens"],
            "token_count": gc["token_count"],
        })
    return rows, corpus_fk


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def test_1_order(corpus_path, out_dir):
    """Model order comparison at T=1.0."""
    print(f"\n=== Test 1: Model order (corpus={corpus_path.name}) ===")
    pipeline = TextPipeline()
    tokens = pipeline.process_file(str(corpus_path))
    train, test = pipeline.split_train_test(tokens, test_ratio=0.1)
    print(f"  tokens: total={len(tokens):,}  train={len(train):,}  test={len(test):,}")

    all_rows = []
    for order in [1, 2, 3]:
        model = MarkovChain(order=order, smoothing="laplace")
        model.train(train, show_progress=False)
        try:
            held = model.perplexity(test)
        except ValueError:
            held = float("nan")
        rows, corpus_fk = run_condition(model, pipeline, train, f"order={order}")
        mean_ppl = statistics.mean(r["gen_ppl"] for r in rows if r["gen_ppl"] != "")
        mean_novel = statistics.mean(r["novel_5gram_ratio"] for r in rows)
        print(f"  order={order}  held-out ppl={held:.2f}  "
              f"gen ppl={mean_ppl:.2f}  novel={mean_novel:.3f}")
        all_rows.extend(rows)

    write_csv(out_dir / "test1_order.csv", all_rows)
    return all_rows


def test_2_temperature(corpus_path, out_dir):
    """Temperature comparison at order=2."""
    print(f"\n=== Test 2: Temperature (corpus={corpus_path.name}) ===")
    pipeline = TextPipeline()
    tokens = pipeline.process_file(str(corpus_path))
    train, test = pipeline.split_train_test(tokens, test_ratio=0.1)

    model = MarkovChain(order=2, smoothing="laplace")
    model.train(train, show_progress=False)
    try:
        held = model.perplexity(test)
    except ValueError:
        held = float("nan")
    print(f"  held-out ppl={held:.2f}")

    all_rows = []
    for T in [0.1, 0.5, 1.0, 1.5, 2.0]:
        rows, _ = run_condition(model, pipeline, train, f"T={T}", temperature=T)
        mean_ppl = statistics.mean(r["gen_ppl"] for r in rows if r["gen_ppl"] != "")
        mean_novel = statistics.mean(r["novel_5gram_ratio"] for r in rows)
        mean_fk = statistics.mean(r["fk_grade"] for r in rows)
        print(f"  T={T}  gen ppl={mean_ppl:.2f}  novel={mean_novel:.3f}  FK={mean_fk:.2f}")
        all_rows.extend(rows)

    write_csv(out_dir / "test2_temperature.csv", all_rows)
    return all_rows


def test_3_corpus_size(corpora, out_dir):
    """Corpus size comparison at order=2, T=1.0."""
    print(f"\n=== Test 3: Corpus size ===")
    pipeline = TextPipeline()
    all_rows = []
    for path in corpora:
        path = Path(path)
        tokens = pipeline.process_file(str(path))
        train, test = pipeline.split_train_test(tokens, test_ratio=0.1)
        model = MarkovChain(order=2, smoothing="laplace")
        model.train(train, show_progress=False)
        try:
            held = model.perplexity(test)
        except ValueError:
            held = float("nan")
        rows, corpus_fk = run_condition(model, pipeline, train, path.stem)
        print(f"  {path.name}  n_tokens={len(tokens):,}  held-out ppl={held:.2f}  "
              f"corpus FK={corpus_fk:.2f}")
        all_rows.extend(rows)
    write_csv(out_dir / "test3_size.csv", all_rows)
    return all_rows


def test_4_style(corpora, out_dir):
    """Stylistic emulation across three corpora, order=2, T=1.0."""
    print(f"\n=== Test 4: Stylistic emulation ===")
    pipeline = TextPipeline()
    all_rows = []
    for path in corpora:
        path = Path(path)
        tokens = pipeline.process_file(str(path))
        train, test = pipeline.split_train_test(tokens, test_ratio=0.1)
        model = MarkovChain(order=2, smoothing="laplace")
        model.train(train, show_progress=False)
        rows, corpus_fk = run_condition(model, pipeline, train, path.stem)
        mean_fk = statistics.mean(r["fk_grade"] for r in rows)
        print(f"  {path.name}  corpus FK={corpus_fk:.2f}  gen mean FK={mean_fk:.2f}  "
              f"|error|={abs(mean_fk - corpus_fk):.2f}")
        all_rows.extend(rows)
    write_csv(out_dir / "test4_style.csv", all_rows)
    return all_rows


# ---------------------------------------------------------------------------
# Baselines for Table 5.5
# ---------------------------------------------------------------------------

class UnigramBaseline:
    """Context-free sampler: picks each token independently from the unigram distribution."""
    def __init__(self, tokens):
        self.tokens = tokens
        self.counts = Counter(tokens)
        self.vocab = list(self.counts.keys())
        self.weights = [self.counts[w] for w in self.vocab]
        self.order = 0  # for consistent API with MarkovChain
        self.training_ngrams = {tuple(tokens[i:i+5]) for i in range(len(tokens) - 4)}

    def generate(self, length=50, temperature=1.0, **kwargs):
        sampled = random.choices(self.vocab, weights=self.weights, k=length)
        # attach punctuation the same way MarkovChain._postprocess does
        if sampled and sampled[-1] not in {'.', '!', '?'}:
            sampled.append('.')
        NO_SPACE_BEFORE = set(",.'!?;:—–…\u201c\u201d\u2018\u2019()")
        parts = [sampled[0]]
        for tok in sampled[1:]:
            parts.append(tok if tok in NO_SPACE_BEFORE else " " + tok)
        return "".join(parts), sampled

    def novel_ngram_ratio(self, tokens):
        if len(tokens) < 5:
            return 0.0
        grams = [tuple(tokens[i:i+5]) for i in range(len(tokens) - 4)]
        novel = sum(1 for g in grams if g not in self.training_ngrams)
        return novel / len(grams)

    def grammar_check(self, text):
        toks = text.split()
        first = next((c for c in text if c.isalpha()), None)
        return {
            "starts_capitalised": first is not None and first.isupper(),
            "ends_with_punctuation": bool(text.rstrip()) and text.rstrip()[-1] in '.!?',
            "has_repeated_tokens": any(a.lower() == b.lower() for a, b in zip(toks, toks[1:])),
            "token_count": len(toks),
        }

    def perplexity(self, tokens):
        # unigram perplexity: add-one smoothed
        vocab_size = len(self.vocab)
        total = sum(self.weights)
        log_sum = 0.0
        for tok in tokens:
            p = (self.counts.get(tok, 0) + 1) / (total + vocab_size)
            log_sum += math.log(p)
        return math.exp(-log_sum / len(tokens))


class VerbatimBaseline:
    """Samples a random N-token window directly from the training corpus."""
    def __init__(self, tokens):
        self.tokens = tokens
        self.order = 0
        self.training_ngrams = {tuple(tokens[i:i+5]) for i in range(len(tokens) - 4)}

    def generate(self, length=50, **kwargs):
        start = random.randint(0, len(self.tokens) - length - 1)
        sampled = self.tokens[start:start + length]
        NO_SPACE_BEFORE = set(",.'!?;:—–…\u201c\u201d\u2018\u2019()")
        parts = [sampled[0]]
        for tok in sampled[1:]:
            parts.append(tok if tok in NO_SPACE_BEFORE else " " + tok)
        return "".join(parts), sampled

    def novel_ngram_ratio(self, tokens):
        # verbatim samples are, by construction, 0% novel (every 5-gram is in training)
        return 0.0

    def grammar_check(self, text):
        toks = text.split()
        first = next((c for c in text if c.isalpha()), None)
        return {
            "starts_capitalised": first is not None and first.isupper(),
            "ends_with_punctuation": bool(text.rstrip()) and text.rstrip()[-1] in '.!?',
            "has_repeated_tokens": any(a.lower() == b.lower() for a, b in zip(toks, toks[1:])),
            "token_count": len(toks),
        }

    def perplexity(self, tokens):
        # verbatim is ~1.0 perplexity on its own output (probability is 1 for the realised path)
        return 1.0


class RandomBaseline:
    """Uniform sample from the top-K most common tokens — a true 'no structure' floor."""
    def __init__(self, tokens, k=50):
        self.tokens = tokens
        top = Counter(tokens).most_common(k)
        self.pool = [tok for tok, _ in top]
        self.order = 0
        self.training_ngrams = {tuple(tokens[i:i+5]) for i in range(len(tokens) - 4)}

    def generate(self, length=50, **kwargs):
        sampled = [random.choice(self.pool) for _ in range(length)]
        NO_SPACE_BEFORE = set(",.'!?;:—–…\u201c\u201d\u2018\u2019()")
        parts = [sampled[0]]
        for tok in sampled[1:]:
            parts.append(tok if tok in NO_SPACE_BEFORE else " " + tok)
        return "".join(parts), sampled

    def novel_ngram_ratio(self, tokens):
        if len(tokens) < 5:
            return 0.0
        grams = [tuple(tokens[i:i+5]) for i in range(len(tokens) - 4)]
        novel = sum(1 for g in grams if g not in self.training_ngrams)
        return novel / len(grams)

    def grammar_check(self, text):
        toks = text.split()
        first = next((c for c in text if c.isalpha()), None)
        return {
            "starts_capitalised": first is not None and first.isupper(),
            "ends_with_punctuation": bool(text.rstrip()) and text.rstrip()[-1] in '.!?',
            "has_repeated_tokens": any(a.lower() == b.lower() for a, b in zip(toks, toks[1:])),
            "token_count": len(toks),
        }

    def perplexity(self, tokens):
        # uniform over k tokens → perplexity equals k
        return float(len(self.pool))


def run_baseline(baseline, pipeline, train_tokens, label, n=N_GENS, length=GEN_LENGTH):
    """Generic runner that accepts any of the baseline classes (same API as MarkovChain)."""
    corpus_fk = pipeline.flesch_kincaid_grade(" ".join(train_tokens))
    rows = []
    for i in range(n):
        text, gen_tokens = baseline.generate(length=length)
        try:
            gen_ppl = baseline.perplexity(gen_tokens)
        except Exception:
            gen_ppl = float("nan")
        novel = baseline.novel_ngram_ratio(gen_tokens)
        fk = pipeline.flesch_kincaid_grade(text)
        gc = baseline.grammar_check(text)
        rows.append({
            "condition": label,
            "i": i + 1,
            "gen_ppl": round(gen_ppl, 4),
            "novel_5gram_ratio": round(novel, 4),
            "fk_grade": round(fk, 2),
            "fk_abs_error": round(abs(fk - corpus_fk), 2),
            "corpus_fk": round(corpus_fk, 2),
            "starts_capitalised": gc["starts_capitalised"],
            "ends_with_punctuation": gc["ends_with_punctuation"],
            "has_repeated_tokens": gc["has_repeated_tokens"],
            "token_count": gc["token_count"],
        })
    return rows


def baselines(corpus_path, out_dir):
    """Produce the three baselines + bigram + trigram for Table 5.5."""
    print(f"\n=== Table 5.5: Baselines (corpus={corpus_path.name}) ===")
    pipeline = TextPipeline()
    tokens = pipeline.process_file(str(corpus_path))
    train, _ = pipeline.split_train_test(tokens, test_ratio=0.1)

    all_rows = []

    # --- unigram baseline ---
    uni = UnigramBaseline(train)
    rows = run_baseline(uni, pipeline, train, "unigram")
    m_fk = statistics.mean(r["fk_grade"] for r in rows)
    m_nov = statistics.mean(r["novel_5gram_ratio"] for r in rows)
    print(f"  unigram    FK={m_fk:.2f}  novel={m_nov:.3f}")
    all_rows.extend(rows)

    # --- verbatim baseline ---
    ver = VerbatimBaseline(train)
    rows = run_baseline(ver, pipeline, train, "verbatim")
    m_fk = statistics.mean(r["fk_grade"] for r in rows)
    m_nov = statistics.mean(r["novel_5gram_ratio"] for r in rows)
    print(f"  verbatim   FK={m_fk:.2f}  novel={m_nov:.3f}")
    all_rows.extend(rows)

    # --- random baseline ---
    rnd = RandomBaseline(train, k=50)
    rows = run_baseline(rnd, pipeline, train, "random")
    m_fk = statistics.mean(r["fk_grade"] for r in rows)
    m_nov = statistics.mean(r["novel_5gram_ratio"] for r in rows)
    print(f"  random     FK={m_fk:.2f}  novel={m_nov:.3f}")
    all_rows.extend(rows)

    # --- bigram and trigram for comparison (same model as Test 1) ---
    for order in [1, 2]:
        model = MarkovChain(order=order, smoothing="laplace")
        model.train(train, show_progress=False)
        rows, _ = run_condition(model, pipeline, train, f"order={order}")
        m_fk = statistics.mean(r["fk_grade"] for r in rows)
        m_nov = statistics.mean(r["novel_5gram_ratio"] for r in rows)
        print(f"  order={order}    FK={m_fk:.2f}  novel={m_nov:.3f}")
        all_rows.extend(rows)

    write_csv(out_dir / "table5_5_baselines.csv", all_rows)
    return all_rows


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def summary_stats(rows, metric, out_path):
    """Write per-condition summary with means and 95% CIs."""
    by_cond = {}
    for r in rows:
        v = r.get(metric)
        if v == "" or v is None:
            continue
        try:
            by_cond.setdefault(r["condition"], []).append(float(v))
        except ValueError:
            continue
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Metric: {metric}\n")
        f.write("=" * 80 + "\n")
        for cond, vals in by_cond.items():
            f.write(summarise(cond, vals) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, help="single corpus (Tests 1, 2, baselines)")
    p.add_argument("--corpora", type=Path, nargs="*",
                   help="multiple corpora (Tests 3, 4)")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--test", choices=["1", "2", "3", "4", "baselines", "all"],
                   default="all", help="run a single test only")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    run_all = args.test == "all"

    if (run_all or args.test == "1") and args.corpus:
        rows = test_1_order(args.corpus, args.out)
        summary_stats(rows, "gen_ppl", args.out / "test1_summary.txt")
    if (run_all or args.test == "2") and args.corpus:
        rows = test_2_temperature(args.corpus, args.out)
        summary_stats(rows, "novel_5gram_ratio", args.out / "test2_summary.txt")
    if (run_all or args.test == "3") and args.corpora:
        rows = test_3_corpus_size(args.corpora, args.out)
        summary_stats(rows, "gen_ppl", args.out / "test3_summary.txt")
    if (run_all or args.test == "4") and args.corpora:
        rows = test_4_style(args.corpora, args.out)
        summary_stats(rows, "fk_abs_error", args.out / "test4_summary.txt")
    if (run_all or args.test == "baselines") and args.corpus:
        rows = baselines(args.corpus, args.out)
        summary_stats(rows, "fk_grade", args.out / "table5_5_summary.txt")

    print(f"\nDone. Results in {args.out}")