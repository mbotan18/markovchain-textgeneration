import os
from src.preprocessing import TextPipeline

def run_pipeline():
    # setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(base_dir, 'data', 'raw')
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    
    # make processed dir if it doesn't exist
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)
        print(f"created {processed_dir}")

    pipeline = TextPipeline()
    
    print(f"scanning {raw_dir}...")
    
    # process each file we find
    files_found = 0
    for filename in os.listdir(raw_dir):
        # only process txt and html
        if filename.endswith('.html') or filename.endswith('.txt') or filename.endswith('.htm'):
            files_found += 1
            print(f"\nprocessing {filename}")
            
            input_path = os.path.join(raw_dir, filename)
            # output will be same name but with .json
            output_filename = f"{filename}.json"
            output_path = os.path.join(processed_dir, output_filename)
            
            try:
                # clean the html if needed
                raw_text = pipeline.load_and_clean(input_path)
                
                # tokenize it
                tokens = pipeline.tokenize(raw_text)
                
                # save as json
                pipeline.save_tokens(tokens, output_path)
                
                print(f"done! {len(tokens)} tokens")
                
            except Exception as e:
                print(f"error: {e}")

    if files_found == 0:
        print("\nno txt/html files in data/raw!")
    else:
        print(f"\nfinished processing {files_found} files")

if __name__ == "__main__":
    run_pipeline()
