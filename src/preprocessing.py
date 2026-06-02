#!/usr/bin/env python3
"""
Text Preprocessing Module
For cleaning and normalizing text data
"""

import re
import string
import unicodedata
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk.stem.snowball import SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize, ToktokTokenizer
import pandas as pd

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)


class TextPreprocessor:
    """Comprehensive text preprocessing pipeline"""
    
    def __init__(self):
        """Initialize preprocessing tools"""
        self.stopwords = set(stopwords.words('english'))
        self.porter_stemmer = PorterStemmer()
        self.snowball_stemmer = SnowballStemmer('english')
        self.lemmatizer = WordNetLemmatizer()
        self.tokenizer = ToktokTokenizer()
    
    def remove_urls(self, text):
        """Remove URLs and website links"""
        return re.sub(r'https?://\S+|www\.\S+', '', text)
    
    def remove_extra_spaces(self, text):
        """Remove multiple consecutive spaces"""
        return re.sub(r'\s+', ' ', text, flags=re.I).strip()
    
    def clean_text(self, text):
        """Comprehensive text cleaning"""
        text = str(text)
        text = self.remove_urls(text)
        text = re.sub(r'\n', '', text)
        text = re.sub(r'<.*?>+', '', text)
        text = re.sub(r'\[.*?\]', '', text)
        text = re.sub(r'\w*\d\w*', '', text)
        text = self.remove_extra_spaces(text)
        text = text.lower()
        text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
        return text
    
    def tokenize(self, text):
        """Tokenize text into words"""
        return re.split(r'\W+', text.lower())
    
    def remove_stopwords(self, tokens):
        """Remove stopwords from tokens"""
        return [word for word in tokens if word and word not in self.stopwords]
    
    def lemmatize(self, tokens):
        """Apply lemmatization"""
        return [self.lemmatizer.lemmatize(word) for word in tokens]
    
    def preprocess_pipeline(self, text, use_lemmatization=True):
        """Complete preprocessing pipeline"""
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        
        if use_lemmatization:
            tokens = self.lemmatize(tokens)
        
        return tokens


if __name__ == "__main__":
    # Example usage
    sample_texts = [
        "This dress is ABSOLUTELY wonderful! Check it out at www.example.com #amazing",
        "Really disappointed with this purchase. 100% waste of money!",
        "It's okay... nothing special, but not bad either."
    ]
    
    preprocessor = TextPreprocessor()
    
    print("Text Preprocessing Examples:")
    print("=" * 80)
    
    for text in sample_texts:
        print(f"\nOriginal: {text}")
        cleaned = preprocessor.clean_text(text)
        print(f"Cleaned: {cleaned}")
        processed = preprocessor.preprocess_pipeline(text)
        print(f"Processed: {' '.join(processed)}")
    
    print("\n" + "=" * 80)
