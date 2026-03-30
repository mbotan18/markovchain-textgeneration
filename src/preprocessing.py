import re
import os
import json
from bs4 import BeautifulSoup


class TextPipeline:
    """
    Handles loading + cleaning + tokenizing text files.
    Supports both plain text and HTML input.
    """

    def __init__(self, lowercase=False):
        self.lowercase = lowercase

        # expanded regex to handle real-world text properly:
        # - contractions like don't and it's stay as one token
        # - plain words only (letters) — filters out numeric IDs like pg21765
        # - picks up dashes, ellipsis, curly quotes, and standard punctuation
        self.token_pattern = re.compile(
            r"[a-zA-Z]+'[a-zA-Z]+"       # contractions: don't, it's
            r"|[a-zA-Z]+"                 # plain words (no digits or underscores)
            r"|\u2014|\u2013"             # em dash, en dash
            r"|\.{2,}|\u2026"             # ellipsis: ... or …
            r"|[\u201c\u201d\u2018\u2019]"# curly quotes
            r"|[.,!?;:()\[\]]"            # standard punctuation
        )

    def clean_html(self, html_text):
        """Strip HTML tags and return plain text."""
        soup = BeautifulSoup(html_text, "html.parser")
        for tag in soup(["script", "style", "meta", "link"]):
            tag.decompose()
        return re.sub(r"\s+", " ", soup.get_text(separator=" ")).strip()

    def load_and_clean(self, filepath):
        """
        Read a file and return its text. Tries a few encodings because
        Project Gutenberg files are sometimes latin-1 instead of utf-8.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"file not found: {filepath}")

        if os.path.getsize(filepath) == 0:
            raise ValueError(f"file is empty: {filepath}")

        content = None
        for encoding in ["utf-8", "latin-1", "cp1252"]:
            try:
                with open(filepath, "r", encoding=encoding, errors="ignore") as f:
                    content = f.read()
                break
            except Exception:
                continue

        if content is None:
            raise ValueError(f"couldn't read file: {filepath}")

        if filepath.lower().endswith((".html", ".htm")):
            content = self.clean_html(content)

        return content

    def tokenize(self, text):
        """Split text into a list of word/punctuation tokens."""
        if not text or not text.strip():
            raise ValueError("tokenize() received empty text")

        if self.lowercase:
            text = text.lower()
        text = re.sub(r"\s+", " ", text).strip()
        tokens = self.token_pattern.findall(text)

        if not tokens:
            raise ValueError("tokenization produced 0 tokens — check input text")

        return tokens

    def save_tokens(self, tokens, filepath):
        """Save a token list to JSON."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(tokens, f)

    def split_train_test(self, tokens, test_ratio=0.1):
        """
        Split tokens into training and test sets.
        Default is 90/10 which is pretty standard for language model evaluation.
        """
        if not 0 < test_ratio < 1:
            raise ValueError(f"test_ratio must be between 0 and 1, got {test_ratio}")
        split_idx = int(len(tokens) * (1 - test_ratio))
        return tokens[:split_idx], tokens[split_idx:]

    def process_file(self, input_path, output_path=None):
        """
        Full pipeline: load -> clean -> tokenize -> (optionally save).
        Returns the token list.
        """
        text = self.load_and_clean(input_path)
        tokens = self.tokenize(text)
        if output_path:
            self.save_tokens(tokens, output_path)
        return tokens

    def flesch_kincaid_grade(self, text):
        """
        Flesch-Kincaid Grade Level:
          FK = 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59

        Higher grade = more complex. I'm using this to compare how closely
        the model's output matches the complexity of the training corpus.
        """
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        sentence_count = max(len(sentences), 1)

        words = re.findall(r"[a-zA-Z']+", text)
        word_count = max(len(words), 1)

        def count_syllables(word):
            word = re.sub(r"e$", "", word.lower().strip("'"))
            if len(word) <= 3:
                return 1
            return max(len(re.findall(r"[aeiouy]+", word)), 1)

        syllable_count = sum(count_syllables(w) for w in words)
        grade = 0.39 * (word_count / sentence_count) + 11.8 * (syllable_count / word_count) - 15.59
        return round(grade, 2)

    def get_vocab_size(self, tokens=None, filepath=None):
        """Count unique tokens, either from a list or a file."""
        if tokens is None and filepath:
            tokens = self.tokenize(self.load_and_clean(filepath))
        return len(set(tokens)) if tokens else 0