import os
import sys
import json
import re
import argparse
from pathlib import Path

# make sure we can import from src
sys.path.insert(0, str(Path(__file__).parent))

from src.markov import MarkovChain
from src.preprocessing import TextPipeline

# paths
BASE_DIR = Path(__file__).parent
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
MODELS_DIR = BASE_DIR / 'models'
RESULTS_DIR = BASE_DIR / 'results'

# make sure directories exist
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def train_model(args):
    """Train a new model from a text file"""
    print(f"loading {args.train}...")

    pipeline = TextPipeline(lowercase=args.lowercase)
    text = pipeline.load_and_clean(args.train)
    tokens = pipeline.tokenize(text)

    print(f"loaded {len(tokens):,} tokens (vocab: {len(set(tokens)):,})")

    model = MarkovChain(order=args.order, smoothing=args.smoothing)
    model.train(tokens)
    model._corpus_text = text
    model._corpus_tokens = tokens

    if args.save:
        model.save_model(args.save)

    return model, pipeline


def train_model_from_dir(args):
    """Train a single model from all txt/html files in a directory"""
    directory = Path(args.train_dir)
    if not directory.is_dir():
        print(f"error: not a directory: {args.train_dir}")
        sys.exit(1)

    files = sorted([
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in ('.txt', '.html', '.htm')
    ])

    if not files:
        print(f"error: no .txt or .html files found in {args.train_dir}")
        sys.exit(1)

    pipeline = TextPipeline(lowercase=args.lowercase)
    all_tokens = []
    all_text_parts = []

    for f in files:
        try:
            text = pipeline.load_and_clean(str(f))
            tokens = pipeline.tokenize(text)
            all_tokens.extend(tokens)
            all_text_parts.append(text)
            print(f"  loaded {f.name}: {len(tokens):,} tokens")
        except Exception as e:
            print(f"  skipped {f.name}: {e}")

    if not all_tokens:
        print("error: no tokens produced from any file")
        sys.exit(1)

    print(f"\ntotal: {len(all_tokens):,} tokens across {len(files)} files (vocab: {len(set(all_tokens)):,})")

    model = MarkovChain(order=args.order, smoothing=args.smoothing)
    model.train(all_tokens)
    model._corpus_text = " ".join(all_text_parts)
    model._corpus_tokens = all_tokens

    if args.save:
        model.save_model(args.save)

    return model, pipeline


def load_existing_model(args):
    """Load a saved model"""
    if not os.path.exists(args.model):
        print(f"error: model file not found: {args.model}")
        sys.exit(1)
    
    print(f"loading model from {args.model}...")
    model = MarkovChain.load_model(args.model)
    return model


def generate_text(model, args):
    """Generate and print text"""
    print(f"\n{'='*60}")
    print(f"generating text (length={args.length}, temp={args.temperature})")
    print(f"{'='*60}\n")
    
    for i in range(args.num_samples):
        if args.num_samples > 1:
            print(f"sample {i+1}/{args.num_samples}:")
        
        text = model.generate(
            length=args.length,
            start_seed=args.seed,
            temperature=args.temperature,
            use_backoff=not args.no_backoff
        )
        print(text)
        print()


def compare_temperatures(model, args):
    """Compare output at different temperatures"""
    temps = [0.5, 0.8, 1.0, 1.2, 1.5]
    
    print(f"\n{'='*60}")
    print("temperature comparison")
    print(f"{'='*60}\n")
    
    for temp in temps:
        print(f"temperature {temp}:")
        text = model.generate(
            length=args.length,
            start_seed=args.seed,
            temperature=temp
        )
        print(f"  {text}\n")
    
    print("note:")
    print("  temp < 1.0 = more predictable/coherent")
    print("  temp = 1.0 = normal sampling")
    print("  temp > 1.0 = more creative/random")


def compare_orders(args):
    """Train and compare different model orders"""
    print(f"loading {args.train}...")
    
    pipeline = TextPipeline(lowercase=args.lowercase)
    text = pipeline.load_and_clean(args.train)
    tokens = pipeline.tokenize(text)
    
    print(f"loaded {len(tokens):,} tokens\n")
    print(f"{'='*60}")
    print("comparing different orders")
    print(f"{'='*60}\n")
    
    for order in [1, 2, 3]:
        print(f"order {order} (looks at {order} previous word{'s' if order > 1 else ''}):")
        
        model = MarkovChain(order=order, smoothing=args.smoothing)
        model.train(tokens, show_progress=False)
        
        # adjust seed for different orders
        if args.seed:
            words = args.seed.split()
            seed = " ".join(words[:order]) if len(words) >= order else None
        else:
            seed = None
        
        text = model.generate(length=args.length, start_seed=seed)
        stats = model.get_stats()
        novel = model.novel_trigram_ratio(text)
        grade = pipeline.flesch_kincaid_grade(text)

        print(f"  states: {stats['unique_states']:,}, avg successors: {stats['avg_successors_per_state']}")
        print(f"  novel trigram ratio: {novel:.2%}  |  fk grade: {grade}")
        print(f"  output: {text}\n")
    
    print("interpretation:")
    print("  order 1: less context -> more random")
    print("  order 2: balanced (recommended)")
    print("  order 3: more context -> more repetitive/coherent")


def show_stats(model):
    """Display model statistics"""
    stats = model.get_stats()
    
    print(f"\n{'='*60}")
    print("model statistics")
    print(f"{'='*60}\n")
    
    print(f"order: {stats['order']}")
    print(f"smoothing: {stats['smoothing']}")
    print(f"unique states: {stats['unique_states']:,}")
    print(f"vocabulary size: {stats['vocab_size']:,}")
    print(f"avg successors per state: {stats['avg_successors_per_state']}")
    print(f"total transitions: {stats['total_transitions']:,}")


def inspect_state_probs(model, args):
    """Show probability distribution for a specific state"""
    if not args.inspect:
        return
    
    print()
    model.inspect_state(args.inspect)


def interactive_mode(model, pipeline_ref=None):
    """Interactive command shell for easier interaction"""
    import re as _re
    if pipeline_ref is None:
        pipeline_ref = TextPipeline()
    print(f"\n{'='*60}")
    print("interactive mode")
    print("type 'help' for commands, 'quit' to exit")
    print(f"{'='*60}\n")
    
    # default settings
    current_seed = None
    current_temp = 1.0
    current_length = 50
    
    while True:
        try:
            cmd = input(">>> ").strip()
            
            if not cmd:
                continue
            
            if cmd in ['quit', 'exit', 'q']:
                print("goodbye!")
                break
            
            elif cmd == 'help':
                print("\navailable commands:")
                print("  generate [length] - generate text with current settings")
                print("  seed <words>      - set seed words for generation")
                print("  temp <value>      - set temperature (0.1-2.0)")
                print("  length <num>      - set default length")
                print("  inspect <words>   - inspect probability distribution")
                print("  stats             - show model statistics")
                print("  settings          - show current settings")
                print("  clear             - clear seed")
                print("  eval              - generate sample + show novelty ratio & grade level")
                print("  perplex <file>    - measure model perplexity on an external file")
                print("  corpus_stats      - show readability metrics of training corpus")
                print("  quit              - exit interactive mode\n")
            
            elif cmd.startswith('generate'):
                parts = cmd.split(maxsplit=1)
                length = int(parts[1]) if len(parts) > 1 else current_length
                print()
                text = model.generate(
                    length=length,
                    start_seed=current_seed,
                    temperature=current_temp
                )
                print(text)
                print()
            
            elif cmd.startswith('seed '):
                current_seed = cmd[5:].strip()
                print(f"seed set to: '{current_seed}'")
            
            elif cmd == 'clear':
                current_seed = None
                print("seed cleared")
            
            elif cmd.startswith('temp '):
                try:
                    current_temp = float(cmd[5:].strip())
                    if current_temp <= 0:
                        print("error: temperature must be > 0")
                        current_temp = 1.0
                    else:
                        print(f"temperature set to: {current_temp}")
                except ValueError:
                    print("error: invalid temperature value")
            
            elif cmd.startswith('length '):
                try:
                    current_length = int(cmd[7:].strip())
                    if current_length <= 0:
                        print("error: length must be > 0")
                        current_length = 50
                    else:
                        print(f"default length set to: {current_length}")
                except ValueError:
                    print("error: invalid length value")
            
            elif cmd.startswith('inspect '):
                words = cmd[8:].strip()
                print()
                model.inspect_state(words)
            
            elif cmd == 'stats':
                stats = model.get_stats()
                print()
                for k, v in stats.items():
                    if isinstance(v, float):
                        print(f"{k}: {v:.2f}")
                    else:
                        print(f"{k}: {v}")
                print()

            elif cmd == 'eval':
                sample = model.generate(
                    length=current_length,
                    start_seed=current_seed,
                    temperature=current_temp
                )
                print(f"\nsample: {sample}")
                try:
                    ratio = model.novel_trigram_ratio(sample)
                    print(f"novel trigram ratio : {ratio:.2%}  (higher = more generative)")
                except RuntimeError as e:
                    print(f"novel trigram ratio : unavailable ({e})")
                grade = pipeline_ref.flesch_kincaid_grade(sample)
                print(f"flesch-kincaid grade: {grade}  (US school grade level)\n")

            elif cmd.startswith('perplex '):
                filepath = cmd[8:].strip()
                if not os.path.exists(filepath):
                    print(f"error: file not found: {filepath}")
                else:
                    try:
                        test_text  = pipeline_ref.load_and_clean(filepath)
                        test_tokens = pipeline_ref.tokenize(test_text)
                        score = model.perplexity(test_tokens)
                        print(f"\nperplexity on '{filepath}': {score:.2f}")
                        print("(lower = model fits this text better)\n")
                    except Exception as e:
                        print(f"error: {e}")

            elif cmd == 'corpus_stats':
                if not hasattr(model, '_corpus_text') or not model._corpus_text:
                    print("corpus text not available — train via --train to enable this")
                else:
                    grade = pipeline_ref.flesch_kincaid_grade(model._corpus_text)
                    words = re.findall(r"[a-zA-Z']+", model._corpus_text)
                    sentences = re.split(r'[.!?]+', model._corpus_text)
                    sentences = [s for s in sentences if s.strip()]
                    print(f"\ncorpus statistics:")
                    print(f"  word count       : {len(words):,}")
                    print(f"  sentence count   : {len(sentences):,}")
                    print(f"  flesch-kincaid   : {grade}  (US school grade level)")
                    print(f"  vocab size       : {len(model.vocab):,}\n")
            
            elif cmd == 'settings':
                print()
                print("current settings:")
                print(f"  seed: {current_seed if current_seed else '(random)'}")
                print(f"  temperature: {current_temp}")
                print(f"  length: {current_length}")
                print()
            
            else:
                print(f"unknown command: '{cmd}' (type 'help' for commands)")
        
        except KeyboardInterrupt:
            print("\nuse 'quit' to exit")
        except Exception as e:
            print(f"error: {e}")


def run_evaluation(model, pipeline, args):
    """
    Automated evaluation suite.

    Splits the training corpus 90/10, retrains on the 90% split,
    then reports perplexity, novel trigram ratio, and FK grade level
    across a range of temperatures. Also compares FK grade of corpus
    vs generated samples to measure stylistic emulation.
    """
    print(f"\n{'='*65}")
    print("automated evaluation")
    print(f"{'='*65}\n")

    # ------------------------------------------------------------------ #
    # 1. hold-out split (90 / 10)
    # ------------------------------------------------------------------ #
    tokens = getattr(model, '_corpus_tokens', None)
    corpus_text = getattr(model, '_corpus_text', '')

    if tokens is None:
        print("error: --evaluate requires the model to be trained via --train in this session")
        return

    split = int(len(tokens) * 0.9)
    train_tokens = tokens[:split]
    test_tokens  = tokens[split:]

    print(f"corpus  : {len(tokens):,} tokens total")
    print(f"training: {len(train_tokens):,} tokens (90%)")
    print(f"test    : {len(test_tokens):,} tokens (10%)\n")

    # retrain on 90%
    eval_model = MarkovChain(order=model.order, smoothing=model.smoothing)
    eval_model.train(train_tokens, show_progress=False)

    # corpus FK grade
    corpus_grade = pipeline.flesch_kincaid_grade(corpus_text)
    print(f"corpus flesch-kincaid grade: {corpus_grade}")

    # ------------------------------------------------------------------ #
    # 2. perplexity on held-out set
    # ------------------------------------------------------------------ #
    ppl = eval_model.perplexity(test_tokens) if len(test_tokens) > model.order else None
    ppl_str = f"{ppl:.2f}" if ppl is not None else "n/a (hold-out too small)"
    print(f"held-out perplexity        : {ppl_str}\n")

    # ------------------------------------------------------------------ #
    # 3. temperature sweep
    # ------------------------------------------------------------------ #
    temperatures = [0.5, 1.0, 1.5]
    samples_per_temp = 5

    print(f"{'temp':<8} {'perplexity':<14} {'novel trigrams':<18} {'fk grade':<12} {'sample'}")
    print("-" * 90)

    for temp in temperatures:
        ppl_scores, novel_scores, grade_scores = [], [], []
        sample_text = ""

        for _ in range(samples_per_temp):
            sample = eval_model.generate(
                length=args.length,
                start_seed=args.seed,
                temperature=temp
            )
            sample_tokens = sample.split()

            # perplexity of generated sample under the model
            try:
                s_ppl = eval_model.perplexity(sample_tokens)
            except Exception:
                s_ppl = float('inf')

            novel = eval_model.novel_trigram_ratio(sample)
            grade = pipeline.flesch_kincaid_grade(sample)

            ppl_scores.append(s_ppl)
            novel_scores.append(novel)
            grade_scores.append(grade)
            if not sample_text:
                sample_text = sample[:60] + ("..." if len(sample) > 60 else "")

        avg_ppl   = sum(ppl_scores)   / len(ppl_scores)
        avg_novel = sum(novel_scores) / len(novel_scores)
        avg_grade = sum(grade_scores) / len(grade_scores)

        print(f"{temp:<8.1f} {avg_ppl:<14.2f} {avg_novel:<18.2%} {avg_grade:<12.2f} {sample_text}")

    print()
    print(f"corpus fk grade: {corpus_grade}  |  compare against generated fk grades above")
    print("novel trigram ratio: % of output trigrams not seen in training corpus")
    print("perplexity: model confidence in its own output (lower = more coherent)\n")


def main():
    parser = argparse.ArgumentParser(
        description='markov chain text generator - final year project',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # train a new model
  python main.py --train data/raw/book.txt --save models/book.json
  
  # load and generate
  python main.py --model models/book.json --length 50
  
  # generate with seed words
  python main.py --model models/book.json --seed "it was" --length 60
  
  # try different temperatures
  python main.py --model models/book.json --compare-temps
  
  # inspect what model learned for specific words
  python main.py --model models/book.json --inspect "the man"
  
  # compare different orders
  python main.py --train data/raw/book.txt --compare-orders
        """
    )
    
    # model source
    source = parser.add_argument_group('model source (pick one)')
    source.add_argument('--train', help='train from a single text/html file')
    source.add_argument('--train-dir', help='train from all txt/html files in a directory (e.g. data/raw)')
    source.add_argument('--model', help='load saved model')
    
    # model config
    config = parser.add_argument_group('model configuration')
    config.add_argument('--order', type=int, default=2, 
                       help='markov order (default: 2)')
    config.add_argument('--smoothing', choices=['laplace', 'none'], 
                       default='laplace', help='smoothing method (default: laplace)')
    config.add_argument('--lowercase', action='store_true',
                       help='convert all text to lowercase')
    config.add_argument('--save', help='save trained model to file')
    
    # generation
    gen = parser.add_argument_group('text generation')
    gen.add_argument('--seed', help='starting words for generation')
    gen.add_argument('--length', type=int, default=50,
                    help='number of words to generate (default: 50)')
    gen.add_argument('--temperature', type=float, default=1.0,
                    help='sampling temperature (default: 1.0)')
    gen.add_argument('--num-samples', type=int, default=1,
                    help='number of samples to generate (default: 1)')
    gen.add_argument('--no-backoff', action='store_true',
                    help='disable backoff (may stop early)')
    
    # analysis
    analysis = parser.add_argument_group('analysis')
    analysis.add_argument('--stats', action='store_true',
                         help='show model statistics')
    analysis.add_argument('--inspect', 
                         help='show probabilities for a state (e.g., "the man")')
    analysis.add_argument('--compare-temps', action='store_true',
                         help='compare different temperatures')
    analysis.add_argument('--compare-orders', action='store_true',
                         help='compare orders 1, 2, 3')
    analysis.add_argument('--perplexity',
                         help='evaluate perplexity on a text file (held-out test set)')
    analysis.add_argument('--evaluate', action='store_true',
                         help='run automated evaluation: hold-out perplexity, novel trigram ratio, and FK grade across temperatures')
    analysis.add_argument('-i', '--interactive', action='store_true',
                         help='enter interactive mode for easy command input')
    
    args = parser.parse_args()
    
    # handle different modes
    if args.compare_orders:
        if not args.train and not args.train_dir:
            print("error: --compare-orders requires --train or --train-dir")
            sys.exit(1)
        compare_orders(args)
        return
    
    # get or create model
    pipeline = TextPipeline(lowercase=args.lowercase)
    if args.train:
        model, pipeline = train_model(args)
    elif args.train_dir:
        model, pipeline = train_model_from_dir(args)
    elif args.model:
        model = load_existing_model(args)
    else:
        print("error: provide --train, --train-dir, or --model")
        parser.print_help()
        sys.exit(1)

    # analysis modes
    if args.stats:
        show_stats(model)

    if args.perplexity:
        text = pipeline.load_and_clean(args.perplexity)
        test_tokens = pipeline.tokenize(text)
        score = model.perplexity(test_tokens)
        print(f"\nperplexity on '{args.perplexity}': {score:.2f}")
        print("(lower = more coherent / model fits the text better)")

    if args.evaluate:
        run_evaluation(model, pipeline, args)

    if args.inspect:
        inspect_state_probs(model, args)

    if args.compare_temps:
        compare_temperatures(model, args)

    # interactive or generate
    if args.interactive:
        interactive_mode(model, pipeline)
    elif not (args.stats or args.inspect or args.compare_temps or args.perplexity or args.evaluate):
        generate_text(model, args)


if __name__ == "__main__":
    main()