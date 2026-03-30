import os
import sys
import json
from multiprocessing.dummy import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import TextPipeline


def process_single_file(args):
    """process one file and return results"""
    filename, raw_dir, processed_dir = args
    input_path = os.path.join(raw_dir, filename)
    output_path = os.path.join(processed_dir, f"{filename}.json")
    
    pipeline = TextPipeline()
    try:
        # load, clean, and tokenize
        text = pipeline.load_and_clean(input_path)
        tokens = pipeline.tokenize(text)
        
        # save
        pipeline.save_tokens(tokens, output_path)
        
        return filename, True, len(tokens), None
    except Exception as e:
        return filename, False, 0, str(e)


def run_pipeline():
    """process all text files in parallel"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(base_dir, 'data', 'raw')
    processed_dir = os.path.join(base_dir, 'data', 'processed')

    # make sure processed dir exists
    os.makedirs(processed_dir, exist_ok=True)
    
    print(f"scanning {raw_dir}...")

    # find all text/html files
    files_to_process = [
        entry.name for entry in os.scandir(raw_dir)
        if entry.is_file() and entry.name.endswith(('.html', '.txt', '.htm'))
    ]

    if not files_to_process:
        print("no txt/html files in data/raw!")
        print("add some files there first")
        return

    print(f"found {len(files_to_process)} files, processing in parallel...\n")
    
    successful = 0
    total_tokens = 0

    # process in parallel using thread pool
    with Pool() as pool:
        results = pool.map(
            process_single_file,
            [(f, raw_dir, processed_dir) for f in files_to_process]
        )

    # print results
    for filename, success, count, error in results:
        if success:
            print(f"✓ {filename}: {count:,} tokens")
            successful += 1
            total_tokens += count
        else:
            print(f"✗ {filename}: {error}")

    print(f"\nfinished {successful}/{len(files_to_process)} files")
    print(f"total tokens: {total_tokens:,}")


if __name__ == "__main__":
    run_pipeline()
