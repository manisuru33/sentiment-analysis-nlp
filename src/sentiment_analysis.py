#!/usr/bin/env python3
"""
Sentiment Analysis Module
Women's Clothing E-Commerce Reviews Analysis
"""

import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Download required NLTK data
nltk.download('vader_lexicon', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)


class SentimentAnalyzer:
    """VADER-based Sentiment Analyzer for text reviews"""
    
    def __init__(self, positive_threshold=0.05, negative_threshold=-0.05):
        """
        Initialize sentiment analyzer
        
        Args:
            positive_threshold: Score threshold for positive sentiment (default: 0.05)
            negative_threshold: Score threshold for negative sentiment (default: -0.05)
        """
        self.sia = SentimentIntensityAnalyzer()
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
    
    def get_sentiment_scores(self, text):
        """
        Get VADER sentiment scores for text
        
        Args:
            text: Input text string
            
        Returns:
            dict: Dictionary with positive, negative, neutral, and compound scores
        """
        text = str(text)
        scores = self.sia.polarity_scores(text)
        return scores
    
    def get_compound_score(self, text):
        """
        Get compound sentiment score
        
        Args:
            text: Input text string
            
        Returns:
            float: Compound score (-1 to +1)
        """
        scores = self.get_sentiment_scores(text)
        return scores['compound']
    
    def get_sentiment_label(self, score):
        """
        Convert sentiment score to label
        
        Args:
            score: Compound sentiment score
            
        Returns:
            str: Sentiment label ('Positive', 'Negative', or 'Neutral')
        """
        if score >= self.positive_threshold:
            return 'Positive'
        elif score <= self.negative_threshold:
            return 'Negative'
        else:
            return 'Neutral'
    
    def analyze_batch(self, texts):
        """
        Analyze sentiment for multiple texts
        
        Args:
            texts: List or Series of text strings
            
        Returns:
            DataFrame: DataFrame with sentiment scores and labels
        """
        sentiment_data = []
        
        for text in texts:
            scores = self.get_sentiment_scores(text)
            compound = scores['compound']
            label = self.get_sentiment_label(compound)
            
            sentiment_data.append({
                'compound_score': compound,
                'positive_score': scores['pos'],
                'negative_score': scores['neg'],
                'neutral_score': scores['neu'],
                'sentiment_label': label
            })
        
        return pd.DataFrame(sentiment_data)


if __name__ == "__main__":
    # Example usage
    test_reviews = [
        "This dress is absolutely wonderful! I love it.",
        "Terrible quality. Very disappointed with this purchase.",
        "It's okay, nothing special really."
    ]
    
    analyzer = SentimentAnalyzer()
    
    print("Sentiment Analysis Examples:")
    print("=" * 60)
    
    for review in test_reviews:
        score = analyzer.get_compound_score(review)
        label = analyzer.get_sentiment_label(score)
        
        print(f"\nReview: {review}")
        print(f"Score: {score:.4f}")
        print(f"Sentiment: {label}")
    
    print("\n" + "=" * 60)
