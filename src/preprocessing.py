import re
import os
import json
from bs4 import BeautifulSoup

class TextPipeline:
    def __init__(self):
        # regex for splitting text into words and punctuation
        self.token_pattern = re.compile(r"[\w']+|[.,!?;]")

    def clean_html(self, raw_html):
        # strips html tags and gets just the text
        soup = BeautifulSoup(raw_html, 'html.parser')
        
        # remove script/style tags so we don't get code mixed in
        for script in soup(["script", "style"]):
            script.decompose()
            
        text = soup.get_text(separator=' ')
        return text

    def load_and_clean(self, file_path):
        # reads file and cleans it if html
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"can't find: {file_path}")

        # try utf-8 first, fallback to latin-1 if that fails
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                content = f.read()

        # check if html based on extension
        if file_path.lower().endswith('.html') or file_path.lower().endswith('.htm'):
            print(f"html detected: {os.path.basename(file_path)}, cleaning...")
            return self.clean_html(content)
        
        return content

    def tokenize(self, text):
        # splits text into tokens (words + punctuation)
        # get rid of extra whitespace first
        text = re.sub(r'\s+', ' ', text).strip()
        
        tokens = self.token_pattern.findall(text)
        return tokens

    def save_tokens(self, tokens, save_path):
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(tokens, f)
        print(f"saved to {save_path}")

# quick test
if __name__ == "__main__":
    pipeline = TextPipeline()
    
    # test with some fake html
    fake_html = "<html><body><h1>Chapter 1</h1><p>It was a <b>dark</b> night.</p></body></html>"
    
    clean_text = pipeline.clean_html(fake_html)
    print(f"cleaned: {clean_text}")
    
    print(f"tokens: {pipeline.tokenize(clean_text)}")
