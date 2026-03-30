"""
main.py
-------
CLI entry point for the Markov chain text generator.

Examples:
    python main.py --train data/raw/book.txt --save models/book.json
    python main.py --model models/book.json --length 50
    python main.py --model models/book.json --seed "it was"
    python main.py --model models/book.json --interactive
"""

import os
import sys
import re
import csv
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from src.markov import MarkovChain
from src.preprocessing import TextPipeline

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def train_from_file(args):
    """Train on 90% of the file, evaluate perplexity on the held-out 10%."""
    print(f"loading {args.train}...")
    pipeline = TextPipeline(lowercase=args.lowercase)
    text = pipeline.load_and_clean(args.train)
    tokens = pipeline.tokenize(text)
    print(f"loaded {len(tokens):,} tokens (vocab: {len(set(tokens)):,})")

    train_tokens, test_tokens = pipeline.split_train_test(tokens, test_ratio=0.1)

    model = MarkovChain(order=args.order, smoothing=args.smoothing)
    model.train(train_tokens)
    model._corpus_text = text
    model._corpus_tokens = tokens
    model._perplexity = model.perplexity(test_tokens)

    print(f"perplexity: {model._perplexity:.2f}")

    if args.save:
        model.save_model(args.save)
    return model, pipeline


def train_from_dir(args):
    """Train on all .txt/.html files in a directory, merged into one corpus."""
    directory = Path(args.train_dir)
    if not directory.is_dir():
        print(f"error: not a directory: {args.train_dir}")
        sys.exit(1)

    files = sorted(f for f in directory.iterdir()
                   if f.is_file() and f.suffix.lower() in (".txt", ".html", ".htm"))
    if not files:
        print(f"error: no .txt/.html files in {args.train_dir}")
        sys.exit(1)

    pipeline = TextPipeline(lowercase=args.lowercase)
    all_tokens, all_text = [], []

    for f in files:
        try:
            text = pipeline.load_and_clean(str(f))
            tokens = pipeline.tokenize(text)
            all_tokens.extend(tokens)
            all_text.append(text)
            print(f"  loaded {f.name}: {len(tokens):,} tokens")
        except Exception as e:
            print(f"  skipped {f.name}: {e}")

    if not all_tokens:
        print("error: no tokens produced")
        sys.exit(1)

    print(f"\ntotal: {len(all_tokens):,} tokens across {len(files)} files (vocab: {len(set(all_tokens)):,})")

    model = MarkovChain(order=args.order, smoothing=args.smoothing)
    model.train(all_tokens)
    model._corpus_text = " ".join(all_text)
    model._corpus_tokens = all_tokens
    model._perplexity = None

    if args.save:
        model.save_model(args.save)
    return model, pipeline


def load_model(args):
    """Load a saved model from disk."""
    if not os.path.exists(args.model):
        print(f"error: model not found: {args.model}")
        sys.exit(1)
    return MarkovChain.load_model(args.model)


def generate_text(model, args):
    """Generate and print one or more text samples."""
    print(f"\n{'=' * 60}")
    print(f"generating text (length={args.length}, temp={args.temperature})")
    print(f"{'=' * 60}\n")
    for i in range(args.num_samples):
        if args.num_samples > 1:
            print(f"sample {i + 1}/{args.num_samples}:")
        text = model.generate(
            length=args.length,
            start_seed=args.seed,
            temperature=args.temperature,
            use_backoff=not args.no_backoff,
        )
        print(text, "\n")

        if args.grammar_check:
            gc = model.grammar_check(text)
            print("  grammar check:")
            for k, v in gc.items():
                print(f"    {k}: {v}")
            print()


def compare_temperatures(model, args):
    """Show how different temperatures affect the output."""
    print(f"\n{'=' * 60}\ntemperature comparison\n{'=' * 60}\n")
    for temp in [0.5, 0.8, 1.0, 1.2, 1.5]:
        text = model.generate(length=args.length, start_seed=args.seed, temperature=temp)
        print(f"temp {temp}: {text}\n")
    print("note: temp < 1.0 = predictable, temp > 1.0 = creative/random")


def compare_orders(args):
    """Train models at orders 1, 2, 3 and compare outputs."""
    pipeline = TextPipeline(lowercase=args.lowercase)
    text = pipeline.load_and_clean(args.train)
    tokens = pipeline.tokenize(text)
    print(f"loaded {len(tokens):,} tokens\n{'=' * 60}\ncomparing orders\n{'=' * 60}\n")

    orders = args.compare_orders_range
    csv_rows = []

    for order in orders:
        model = MarkovChain(order=order, smoothing=args.smoothing)
        model.train(tokens, show_progress=False)

        seed = None
        if args.seed:
            words = args.seed.split()
            seed = " ".join(words[:order]) if len(words) >= order else None

        output = model.generate(length=args.length, start_seed=seed)
        stats = model.get_stats()
        novel = model.novel_ngram_ratio(output)
        grade = pipeline.flesch_kincaid_grade(output)

        print(f"order {order}:  states={stats['unique_states']:,}  "
              f"avg successors={stats['avg_successors_per_state']}  "
              f"novel ngrams={novel:.2%}  fk grade={grade}")
        print(f"  {output}\n")

        csv_rows.append({
            "order": order,
            "unique_states": stats['unique_states'],
            "avg_successors": stats['avg_successors_per_state'],
            "novel_ngram_ratio": round(novel, 4),
            "fk_grade": grade,
        })

    print("order 1 = random, order 2 = balanced, order 3 = coherent but repetitive")

    if args.results_file:
        out_path = RESULTS_DIR / args.results_file
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nresults written to {out_path}")


def show_stats(model):
    """Print model stats."""
    stats = model.get_stats()
    print(f"\n{'=' * 60}\nmodel statistics\n{'=' * 60}")
    for k, v in stats.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")


def run_evaluation(model, pipeline, args):
    """
    Automated evaluation:
      1. 90/10 train/test split
      2. Perplexity on held-out set
      3. Temperature sweep: perplexity, novel ngram ratio, FK grade
    Results can be saved to CSV with --results-file.
    """
    tokens = getattr(model, "_corpus_tokens", None)
    corpus_text = getattr(model, "_corpus_text", "")
    if tokens is None:
        print("error: --evaluate requires the model to be trained in this session (not loaded)")
        return

    train_tokens, test_tokens = pipeline.split_train_test(tokens, test_ratio=0.1)

    print(f"\n{'=' * 65}\nautomated evaluation\n{'=' * 65}\n")
    print(f"corpus: {len(tokens):,} tokens  |  train: {len(train_tokens):,}  |  test: {len(test_tokens):,}\n")

    eval_model = MarkovChain(order=model.order, smoothing=model.smoothing)
    eval_model.train(train_tokens, show_progress=False)

    corpus_grade = pipeline.flesch_kincaid_grade(corpus_text)
    ppl = eval_model.perplexity(test_tokens) if len(test_tokens) > model.order else None
    print(f"corpus fk grade     : {corpus_grade}")
    print(f"held-out perplexity : {f'{ppl:.2f}' if ppl else 'n/a'}\n")

    single_file = getattr(model, '_perplexity', None) is not None

    if single_file:
        print(f"model perplexity (held-out): {model._perplexity:.2f}\n")
        print(f"{'temp':<8} {'model ppl':<14} {'gen ppl':<14} {'novel ngrams':<18} {'fk grade':<10} sample")
        print("-" * 95)
    else:
        print(f"{'temp':<8} {'novel ngrams':<18} {'fk grade':<10} sample")
        print("-" * 60)

    csv_rows = []
    for temp in [0.5, 1.0, 1.5]:
        samples = [eval_model.generate(length=args.length, start_seed=args.seed, temperature=temp)
                   for _ in range(5)]

        avg_novel = sum(eval_model.novel_ngram_ratio(s) for s in samples) / 5
        avg_grade = sum(pipeline.flesch_kincaid_grade(s) for s in samples) / 5
        snippet   = samples[0][:60] + ("..." if len(samples[0]) > 60 else "")

        row = {
            "temperature": temp,
            "avg_novel_ngram_ratio": round(avg_novel, 4),
            "avg_fk_grade": round(avg_grade, 2),
            "corpus_fk_grade": corpus_grade,
        }

        if single_file:
            avg_gen_ppl = sum(eval_model.perplexity(s.split()) for s in samples) / 5
            row["model_perplexity"] = round(model._perplexity, 2)
            row["avg_gen_perplexity"] = round(avg_gen_ppl, 2)
            print(f"{temp:<8.1f} {model._perplexity:<14.2f} {avg_gen_ppl:<14.2f} {avg_novel:<18.2%} {avg_grade:<10.2f} {snippet}")
        else:
            print(f"{temp:<8.1f} {avg_novel:<18.2%} {avg_grade:<10.2f} {snippet}")

        csv_rows.append(row)

    print(f"\nnovel ngrams: % of output {model.order+1}-grams not seen during training")

    if args.results_file:
        out_path = RESULTS_DIR / args.results_file
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nresults written to {out_path}")


def interactive_mode(model, pipeline):
    """Simple REPL for exploring the model without retyping CLI args."""
    print(f"\n{'=' * 60}\ninteractive mode — type 'help' or 'quit'\n{'=' * 60}\n")

    seed, temp, length = None, 1.0, 50

    while True:
        try:
            cmd = input(">>> ").strip()
            if not cmd:
                continue

            if cmd in ("quit", "exit", "q"):
                print("bye!")
                break

            elif cmd == "help":
                print("""
commands:
  generate [n]      generate n words
  seed <words>      set seed words
  clear             clear seed
  temp <val>        set temperature (e.g. 0.7, 1.5)
  length <n>        set default length
  inspect <words>   show next-word probabilities for a state
  stats             show model stats
  eval              generate sample + show metrics
  settings          show current settings
  perplex <file>    compute perplexity on a file
  corpus_stats      show corpus readability stats
  quit              exit
""")

            elif cmd.startswith("generate"):
                parts = cmd.split(maxsplit=1)
                n = int(parts[1]) if len(parts) > 1 else length
                print("\n" + model.generate(length=n, start_seed=seed, temperature=temp) + "\n")

            elif cmd.startswith("seed "):
                seed = cmd[5:].strip()
                print(f"seed: '{seed}'")

            elif cmd == "clear":
                seed = None
                print("seed cleared")

            elif cmd.startswith("temp "):
                val = float(cmd[5:].strip())
                if val <= 0:
                    print("temperature must be > 0")
                else:
                    temp = val
                    print(f"temperature: {temp}")

            elif cmd.startswith("length "):
                length = max(1, int(cmd[7:].strip()))
                print(f"length: {length}")

            elif cmd.startswith("inspect "):
                model.inspect_state(cmd[8:].strip())

            elif cmd == "stats":
                for k, v in model.get_stats().items():
                    print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

            elif cmd == "eval":
                sample = model.generate(length=length, start_seed=seed, temperature=temp)
                print(f"\nsample: {sample}")
                try:
                    print(f"novel ngram ratio   : {model.novel_ngram_ratio(sample):.2%}")
                except RuntimeError as e:
                    print(f"novel ngram ratio   : unavailable ({e})")
                print(f"flesch-kincaid grade: {pipeline.flesch_kincaid_grade(sample)}\n")

            elif cmd.startswith("perplex "):
                filepath = cmd[8:].strip()
                if not os.path.exists(filepath):
                    print(f"file not found: {filepath}")
                else:
                    tokens = pipeline.tokenize(pipeline.load_and_clean(filepath))
                    print(f"perplexity: {model.perplexity(tokens):.2f}  (lower = better fit)\n")

            elif cmd == "corpus_stats":
                if not getattr(model, "_corpus_text", None):
                    print("corpus not available — train with --train to enable this")
                else:
                    words = re.findall(r"[a-zA-Z']+", model._corpus_text)
                    sentences = [s for s in re.split(r"[.!?]+", model._corpus_text) if s.strip()]
                    print(f"\ncorpus stats:")
                    print(f"  words      : {len(words):,}")
                    print(f"  sentences  : {len(sentences):,}")
                    print(f"  fk grade   : {pipeline.flesch_kincaid_grade(model._corpus_text)}")
                    print(f"  vocab size : {len(model.vocab):,}\n")

            elif cmd == "settings":
                print(f"\n  seed: {seed or '(random)'}\n  temp: {temp}\n  length: {length}\n")

            else:
                print(f"unknown command '{cmd}' — type 'help'")

        except KeyboardInterrupt:
            print("\n(type 'quit' to exit)")
        except Exception as e:
            print(f"error: {e}")


def main():
    parser = argparse.ArgumentParser(description="markov chain text generator")

    src = parser.add_argument_group("model source (pick one)")
    src.add_argument("--train", help="train from a single .txt/.html file")
    src.add_argument("--train-dir", help="train from all files in a directory")
    src.add_argument("--model", help="load a saved model")

    cfg = parser.add_argument_group("model config")
    cfg.add_argument("--order", type=int, default=2)
    cfg.add_argument("--smoothing", choices=["laplace", "none"], default="laplace")
    cfg.add_argument("--lowercase", action="store_true")
    cfg.add_argument("--save", help="save trained model to path")

    gen = parser.add_argument_group("generation")
    gen.add_argument("--seed", help="starting words for generation")
    gen.add_argument("--length", type=int, default=50)
    gen.add_argument("--temperature", type=float, default=1.0)
    gen.add_argument("--num-samples", type=int, default=1)
    gen.add_argument("--no-backoff", action="store_true")

    ana = parser.add_argument_group("analysis")
    ana.add_argument("--stats", action="store_true")
    ana.add_argument("--inspect", help='show probs for a state, e.g. "the man"')
    ana.add_argument("--compare-temps", action="store_true")
    ana.add_argument("--compare-orders", action="store_true")
    ana.add_argument("--compare-orders-range", type=int, nargs="+", default=[1, 2, 3], metavar="N")
    ana.add_argument("--perplexity", help="evaluate perplexity on a file")
    ana.add_argument("--evaluate", action="store_true")
    ana.add_argument("--results-file", help="save evaluation results to a CSV in results/")
    ana.add_argument("--grammar-check", action="store_true")
    ana.add_argument("-i", "--interactive", action="store_true")

    args = parser.parse_args()

    if args.compare_orders:
        if not args.train:
            print("error: --compare-orders needs --train")
            sys.exit(1)
        compare_orders(args)
        return

    pipeline = TextPipeline(lowercase=args.lowercase)
    if args.train:
        model, pipeline = train_from_file(args)
    elif args.train_dir:
        model, pipeline = train_from_dir(args)
    elif args.model:
        model = load_model(args)
    else:
        print("error: provide --train, --train-dir, or --model")
        parser.print_help()
        sys.exit(1)

    if args.stats:
        show_stats(model)

    if args.perplexity:
        tokens = pipeline.tokenize(pipeline.load_and_clean(args.perplexity))
        print(f"\nperplexity on '{args.perplexity}': {model.perplexity(tokens):.2f}")

    if args.evaluate:
        run_evaluation(model, pipeline, args)

    if args.inspect:
        model.inspect_state(args.inspect)

    if args.compare_temps:
        compare_temperatures(model, args)

    if args.interactive:
        interactive_mode(model, pipeline)
    elif not any([args.stats, args.inspect, args.compare_temps, args.perplexity, args.evaluate]):
        generate_text(model, args)


if __name__ == "__main__":
    main()