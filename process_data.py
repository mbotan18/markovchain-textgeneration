"""
process_data.py
---------------
Preprocesses all raw text/HTML files in data/raw/ and saves tokenized JSON
files to data/processed/. Run this once before training.

    python process_data.py
"""

import os
import sys
import json
from multiprocessing.dummy import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.preprocessing import TextPipeline


def process_single_file(args):
    filename, raw_dir, processed_dir = args
    pipeline = TextPipeline()
    try:
        tokens = pipeline.process_file(
            input_path=os.path.join(raw_dir, filename),
            output_path=os.path.join(processed_dir, f"{filename}.json"),
        )
        return filename, True, len(tokens), None
    except Exception as e:
        return filename, False, 0, str(e)


def run_pipeline():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(base_dir, "data", "raw")
    processed_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    print(f"scanning {raw_dir}...")

    files = [
        e.name for e in os.scandir(raw_dir)
        if e.is_file() and e.name.endswith((".html", ".txt", ".htm"))
    ]

    if not files:
        print("no .txt/.html files found in data/raw/ — add some files and rerun")
        return

    print(f"found {len(files)} file(s), processing in parallel...\n")

    work = [(f, raw_dir, processed_dir) for f in files]
    results = []
    completed = 0

    # imap_unordered lets us print progress as each file finishes
    # rather than waiting for all of them to complete first
    with Pool() as pool:
        for filename, ok, count, error in pool.imap_unordered(process_single_file, work):
            completed += 1
            if ok:
                print(f"[{completed}/{len(files)}] ✓ {filename}: {count:,} tokens")
            else:
                print(f"[{completed}/{len(files)}] ✗ {filename}: {error}")
            results.append((filename, ok, count, error))

    successful = [(name, count) for name, ok, count, _ in results if ok]
    failed     = [(name, err)   for name, ok, _, err   in results if not ok]

    total_tokens = sum(c for _, c in successful)
    avg_tokens   = total_tokens // len(successful) if successful else 0

    # count unique tokens across all processed files
    all_vocab = set()
    for filename, _ in successful:
        json_path = os.path.join(processed_dir, f"{filename}.json")
        try:
            with open(json_path, encoding="utf-8") as f:
                all_vocab.update(json.load(f))
        except Exception:
            pass

    print(f"\nprocessed:       {len(successful)}/{len(files)} files")
    if failed:
        for name, err in failed:
            print(f"  failed: {name} — {err}")
    print(f"total tokens:    {total_tokens:,}")
    print(f"avg tokens/file: {avg_tokens:,}")
    print(f"combined vocab:  {len(all_vocab):,} unique tokens")


if __name__ == "__main__":
    run_pipeline()