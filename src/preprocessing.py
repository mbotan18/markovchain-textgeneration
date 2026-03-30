import re
import os
import json
from bs4 import BeautifulSoup

class TextPipeline:
    """
    Handles loading, cleaning, and tokenizing text files.
    Supports both plain text and HTML files.
    """
    
    def __init__(self, lowercase=False):
        self.lowercase = lowercase
        
        # regex pattern for tokenization
        # matches words (including apostrophes) and punctuation
        self.token_pattern = re.compile(r"[\w']+|[.,!?;:]")
    
    def clean_html(self, html_text):
        """Remove HTML tags and extract clean text"""
        soup = BeautifulSoup(html_text, 'html.parser')
        
        # remove script and style elements
        for element in soup(["script", "style", "meta", "link"]):
            element.decompose()
        
        # get text with spaces between elements
        text = soup.get_text(separator=' ')
        
        # clean up whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def load_and_clean(self, filepath):
        """
        Load a text or HTML file and return clean text.
        Tries multiple encodings to handle different file types.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"file not found: {filepath}")
        
        # try reading with different encodings
        content = None
        for encoding in ['utf-8', 'latin-1', 'cp1252']:
            try:
                with open(filepath, 'r', encoding=encoding, errors='ignore') as f:
                    content = f.read()
                break
            except:
                continue
        
        if content is None:
            raise ValueError(f"couldn't read file: {filepath}")
        
        # check if it's HTML
        if filepath.lower().endswith(('.html', '.htm')):
            content = self.clean_html(content)
        
        return content
    
    def tokenize(self, text):
        """
        Split text into tokens (words and punctuation).
        Returns a list of tokens.
        """
        # apply lowercase if requested
        if self.lowercase:
            text = text.lower()
        
        # normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # extract tokens
        tokens = self.token_pattern.findall(text)
        
        return tokens
    
    def save_tokens(self, tokens, filepath):
        """Save tokens to a JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(tokens, f)
    
    def process_file(self, input_path, output_path=None):
        """
        Complete pipeline: load -> clean -> tokenize -> save
        Returns the tokens.
        """
        # load and clean
        text = self.load_and_clean(input_path)
        
        # tokenize
        tokens = self.tokenize(text)
        
        # save if output path provided
        if output_path:
            self.save_tokens(tokens, output_path)
        
        return tokens
    
    def flesch_kincaid_grade(self, text):
        """
        Calculate the Flesch-Kincaid Grade Level of a text.

        FK Grade = 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59

        Higher grade = more complex prose. Comparing the training corpus score
        against generated output reveals how well the model emulates the
        stylistic complexity of its source material.

        Returns a float representing approximate US school grade level.
        """
        # sentence count — split on terminal punctuation
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        sentence_count = max(len(sentences), 1)

        # word count via tokeniser
        words = re.findall(r"[a-zA-Z']+", text)
        word_count = max(len(words), 1)

        # syllable count — simple vowel-cluster heuristic
        def count_syllables(word):
            word = word.lower().strip("'")
            if len(word) <= 3:
                return 1
            # remove silent trailing e
            word = re.sub(r'e$', '', word)
            vowel_groups = re.findall(r'[aeiouy]+', word)
            return max(len(vowel_groups), 1)

        syllable_count = sum(count_syllables(w) for w in words)

        words_per_sentence = word_count / sentence_count
        syllables_per_word  = syllable_count / word_count

        grade = 0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59
        return round(grade, 2)

    def get_vocab_size(self, tokens=None, filepath=None):
        """Get unique word count from tokens or file"""
        if tokens is None and filepath is not None:
            text = self.load_and_clean(filepath)
            tokens = self.tokenize(text)
        
        return len(set(tokens)) if tokens else 0


# quick test
if __name__ == "__main__":
    pipeline = TextPipeline()
    
    # test HTML cleaning
    html = "<html><body><h1>Test</h1><p>This is a <b>test</b>.</p></body></html>"
    clean = pipeline.clean_html(html)
    print(f"cleaned html: {clean}")
    
    # test tokenization
    tokens = pipeline.tokenize(clean)
    print(f"tokens: {tokens}")
    print(f"vocab size: {len(set(tokens))}")