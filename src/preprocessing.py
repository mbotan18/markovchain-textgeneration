import re
import os
import json
from bs4 import BeautifulSoup


class TextPipeline:
    # handles loading, cleaning and tokenizing text files
    # works with plain .txt and .html files

    def __init__(self, lowercase=False):
        self.lowercase = lowercase

        # regex to match tokens in the text
        # covers: contractions (don't), words, dashes, ellipsis, quotes, punctuation
        self.token_pattern = re.compile(
            r"[a-zA-Z]+'[a-zA-Z]+"         # contractions like don't
            r"|[a-zA-Z]+"                   # normal words
            r"|\u2014|\u2013"               # em/en dashes
            r"|\.{2,}|\u2026"               # ellipsis
            r"|[\u201c\u201d\u2018\u2019]"  # curly quotes
            r"|[.,!?;:()\[\]]"              # regular punctuation
        )

    def clean_html(self, html_text):
        # strip HTML tags, return plain text
        soup = BeautifulSoup(html_text, "html.parser")
        for tag in soup(["script", "style", "meta", "link"]):
            tag.decompose()
        text = soup.get_text(separator=" ")
        return re.sub(r"\s+", " ", text).strip()

    def load_and_clean(self, filepath):
        # read file and return its text
        # try utf-8 first, then latin-1 / cp1252 because some books aren't utf-8
        if not os.path.exists(filepath):
            raise FileNotFoundError("file not found: " + filepath)

        if os.path.getsize(filepath) == 0:
            raise ValueError("file is empty: " + filepath)

        content = None
        for encoding in ["utf-8", "latin-1", "cp1252"]:
            try:
                with open(filepath, "r", encoding=encoding, errors="ignore") as f:
                    content = f.read()
                break
            except Exception:
                continue

        if content is None:
            raise ValueError("couldn't read file: " + filepath)

        # if it's HTML, strip the tags
        if filepath.lower().endswith((".html", ".htm")):
            content = self.clean_html(content)

        return content

    def tokenize(self, text):
        # split text into tokens using the regex
        if not text or not text.strip():
            raise ValueError("tokenize got empty text")

        if self.lowercase:
            text = text.lower()

        # normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()
        tokens = self.token_pattern.findall(text)

        if not tokens:
            raise ValueError("no tokens found, check the input")

        return tokens

    def save_tokens(self, tokens, filepath):
        # save tokens list to JSON
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(tokens, f)

    def split_train_test(self, tokens, test_ratio=0.1):
        # split tokens into train and test (90/10 by default)
        if not 0 < test_ratio < 1:
            raise ValueError("test_ratio must be between 0 and 1")
        split_idx = int(len(tokens) * (1 - test_ratio))
        return tokens[:split_idx], tokens[split_idx:]

    def process_file(self, input_path, output_path=None):
        # full pipeline: load -> clean -> tokenize -> optionally save
        text = self.load_and_clean(input_path)
        tokens = self.tokenize(text)
        if output_path:
            self.save_tokens(tokens, output_path)
        return tokens

    def flesch_kincaid_grade(self, text):
        # Flesch-Kincaid grade level
        # formula: 0.39*(words/sentences) + 11.8*(syllables/words) - 15.59
        # higher number = harder to read

        # split into sentences
        sentences = []
        for s in re.split(r"[.!?]+", text):
            if s.strip():
                sentences.append(s.strip())
        sentence_count = max(len(sentences), 1)

        # grab all words (letters + apostrophes)
        words = re.findall(r"[a-zA-Z']+", text)
        word_count = max(len(words), 1)

        # count syllables (rough estimate - count vowel groups)
        def count_syllables(word):
            # strip a trailing silent 'e' and apostrophes
            word = word.lower().strip("'")
            if word.endswith("e"):
                word = word[:-1]
            if len(word) <= 3:
                return 1
            vowel_groups = re.findall(r"[aeiouy]+", word)
            return max(len(vowel_groups), 1)

        syllable_count = 0
        for w in words:
            syllable_count += count_syllables(w)

        grade = 0.39 * (word_count / sentence_count) + 11.8 * (syllable_count / word_count) - 15.59
        return round(grade, 2)

    def get_vocab_size(self, tokens=None, filepath=None):
        # count unique tokens in a file or a list
        if tokens is None and filepath:
            tokens = self.tokenize(self.load_and_clean(filepath))
        if not tokens:
            return 0
        return len(set(tokens))