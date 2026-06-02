#!/usr/bin/env python3
"""
Visualization Module
For creating sentiment analysis visualizations
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)


class SentimentVisualizer:
    """Create visualizations for sentiment analysis"""
    
    @staticmethod
    def plot_sentiment_distribution(data, sentiment_column='sentiment', title='Sentiment Distribution'):
        """Create pie chart of sentiment distribution"""
        sentiment_counts = data[sentiment_column].value_counts()
        
        plt.figure(figsize=(10, 8))
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return plt
    
    @staticmethod
    def plot_sentiment_by_rating(data, rating_column='Rating', sentiment_column='sentiment'):
        """Create stacked bar chart of sentiment by rating"""
        plt.figure(figsize=(12, 6))
        
        sentiment_by_rating = data.groupby([rating_column, sentiment_column]).size().unstack(fill_value=0)
        sentiment_by_rating.plot(kind='bar', stacked=True, ax=plt.gca(),
                                color=['#e74c3c', '#95a5a6', '#2ecc71'])
        
        plt.title('Sentiment Distribution by Rating', fontsize=14, fontweight='bold')
        plt.xlabel('Rating', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.legend(title='Sentiment')
        plt.xticks(rotation=0)
        plt.tight_layout()
        return plt
    
    @staticmethod
    def plot_sentiment_statistics(data, sentiment_column='sentiment'):
        """Create bar chart of sentiment counts"""
        plt.figure(figsize=(10, 6))
        
        sentiment_counts = data[sentiment_column].value_counts()
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        
        bars = plt.bar(sentiment_counts.index, sentiment_counts.values, color=colors, edgecolor='black')
        
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}\n({height/len(data)*100:.1f}%)',
                    ha='center', va='bottom', fontweight='bold')
        
        plt.xlabel('Sentiment', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Sentiment Distribution Statistics', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        return plt
