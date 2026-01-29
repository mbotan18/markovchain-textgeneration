import os
from src.preprocessing import TextPipeline

def run_pipeline():
    # 1. Setup Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(base_dir, 'data', 'raw')
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    
    # Ensure processed directory exists
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)
        print(f"Created directory: {processed_dir}")

    # 2. Initialize Pipeline
    pipeline = TextPipeline()
    
    print(f"Scanning {raw_dir} for raw text files...")
    
    # 3. Process each file
    files_found = 0
    for filename in os.listdir(raw_dir):
        # We only care about text and html files
        if filename.endswith('.html') or filename.endswith('.txt') or filename.endswith('.htm'):
            files_found += 1
            print(f"\nProcessing: {filename}")
            
            # Full paths
            input_path = os.path.join(raw_dir, filename)
            # Create a matching JSON filename for the output
            output_filename = f"{filename}.json"
            output_path = os.path.join(processed_dir, output_filename)
            
            try:
                # A. Clean (strip HTML tags if needed)
                raw_text = pipeline.load_and_clean(input_path)
                
                # B. Tokenize (Create State Space)
                tokens = pipeline.tokenize(raw_text)
                
                # C. Save (Write to JSON)
                pipeline.save_tokens(tokens, output_path)
                
                print(f" -> Success! Generated {len(tokens)} tokens.")
                
            except Exception as e:
                print(f" -> Error processing {filename}: {e}")

    if files_found == 0:
        print("\nNo .txt or .html files found in data/raw!")
    else:
        print(f"\nPipeline finished. Processed {files_found} files.")

if __name__ == "__main__":
    run_pipeline()