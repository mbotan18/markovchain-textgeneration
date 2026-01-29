import re
import os
import json
from bs4 import BeautifulSoup # Import the HTML cleaner

class TextPipeline:
    def __init__(self):
        # Regex for tokenization (Words + Punctuation)
        self.token_pattern = re.compile(r"[\w']+|[.,!?;]")

    def clean_html(self, raw_html):
        """
        Parses HTML and extracts only the visible text.
        separator=' ' ensures words don't merge (e.g. <p>Hello</p><p>World</p> -> "Hello World")
        """
        soup = BeautifulSoup(raw_html, 'html.parser')
        
        # Remove script and style elements so code doesn't leak into text
        for script in soup(["script", "style"]):
            script.decompose()
            
        text = soup.get_text(separator=' ')
        return text

    def load_and_clean(self, file_path):
        """
        Reads a file. If it's HTML, strips tags. If TXT, reads as is.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                content = f.read()

        # Check if file is HTML based on extension
        if file_path.lower().endswith('.html') or file_path.lower().endswith('.htm'):
            print(f"Detected HTML file: {os.path.basename(file_path)}. Cleaning tags...")
            return self.clean_html(content)
        
        return content

    def tokenize(self, text):
        """
        Converts clean text string into a list of tokens.
        """
        # Collapse multiple spaces into one (common issue after stripping HTML)
        text = re.sub(r'\s+', ' ', text).strip()
        
        tokens = self.token_pattern.findall(text)
        return tokens

    def save_tokens(self, tokens, save_path):
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(tokens, f)
        print(f"Tokens saved to {save_path}")

# Test block
if __name__ == "__main__":
    pipeline = TextPipeline()
    
    # Simulate an HTML file upload
    fake_html_content = "<html><body><h1>Chapter 1</h1><p>It was a <b>dark</b> night.</p></body></html>"
    
    # Test the cleaning function directly
    clean_text = pipeline.clean_html(fake_html_content)
    print(f"Cleaned Text: {clean_text}")
    
    # Test tokenization
    print(f"Tokens: {pipeline.tokenize(clean_text)}")