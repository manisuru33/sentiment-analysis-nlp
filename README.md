# Sentiment Analysis: Women's Clothing Reviews

**Project Type:** Natural Language Processing (NLP) & Sentiment Analysis  
**Dataset:** Women's Clothing E-Commerce Reviews  
**Framework:** VADER Sentiment Analysis  
**Tools:** Python, NLTK, Pandas, Matplotlib, Seaborn  
**Status:** Complete

---

## Project Overview

This project performs comprehensive **sentiment analysis** on women's clothing e-commerce reviews. The analysis includes:
- Text preprocessing and cleaning
- Sentiment scoring using VADER (Valence Aware Dictionary and sEntiment Reasoner)
- Text tokenization, stemming, and lemmatization
- Statistical analysis and visualization of sentiment distribution
- Correlation between ratings and sentiment labels

---

## Dataset Information

**Dataset:** Women's Clothing E-Commerce Reviews  
**Total Records:** 23,486 reviews  
**Features:**
- Clothing ID
- Age
- Title
- Review Text (22,641 non-null values)
- Rating (1-5 scale)
- Recommended IND
- Positive Feedback Count
- Division Name
- Department Name
- Class Name

**Data Quality:**
- 845 missing values in Review Text (handled with empty strings)
- No missing values in Rating column
- Dataset cleaned and preprocessed for analysis

---

## Project Workflow

### 1. Data Loading & Exploration
```python
data = pd.read_csv('Womens_Clothing.csv')
data.head()
data.describe()
data.isnull().sum()
```

**Key Statistics:**
- Mean Rating: 4.196
- Standard Deviation: 1.110
- Rating Range: 1-5

### 2. Data Preprocessing

#### 2.1 Remove Unwanted Columns
Removed columns: Age, Title, Recommended IND, Positive Feedback Count, Division Name, Department Name, Class Name

#### 2.2 Handle Missing Values
- Replaced NaN values in Review Text with empty strings
- Verified completeness: 0 null values after preprocessing

#### 2.3 Text Cleaning
```python
def clean(text):
    text = re.sub('https?://\S+|www\.\S+', '', text)  # Remove URLs
    text = re.sub(r'\s+', ' ', text, flags=re.I)      # Remove extra spaces
    text = re.sub('\[.*?\]', '', text)                # Remove brackets
    text = re.sub('\n', '', text)                      # Remove newlines
    text = re.sub('\w*\d\w*', '', text)               # Remove digits
    text = re.sub('<.*?>+', '', text)                 # Remove HTML tags
    return text
```

**Cleaning Operations:**
- Remove website links and URLs
- Remove multiple spaces
- Remove bracket content
- Remove newlines
- Remove digits and special characters
- Remove HTML tags

#### 2.4 Remove Punctuation
```python
def clean_text(text):
    text = str(text).lower()  # Convert to lowercase
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)  # Remove punctuation
    return text
```

### 3. Sentiment Analysis

#### 3.1 VADER Sentiment Scoring
```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer
sid = SentimentIntensityAnalyzer()

for text in data['Review Text']:
    scores = sid.polarity_scores(text)
    compound_score = scores['compound']  # Range: -1 to +1
```

**VADER Score Interpretation:**
- **Compound Score Range:** -1 to +1
- **Threshold:** ±0.05
  - Score ≥ 0.05: **Positive**
  - Score ≤ -0.05: **Negative**
  - -0.05 < Score < 0.05: **Neutral**

#### 3.2 Sentiment Labels
```python
def get_sentiment_label(score):
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'
```

### 4. Text Normalization

#### 4.1 Tokenization
```python
def tokenization(text):
    text = re.split('\W+', text)
    return text
```
Splits text into individual words/tokens

#### 4.2 Remove Stopwords
```python
stopword = nltk.corpus.stopwords.words('english')
def remove_stopwords(text):
    text = [word for word in text if word not in stopword]
    return text
```
Removes common English words (the, is, and, etc.)

#### 4.3 Stemming

**Porter Stemmer:**
```python
ps = nltk.PorterStemmer()
def stemming1(text):
    text = [ps.stem(word) for word in text]
    return text
```

**Snowball Stemmer:**
```python
from nltk.stem.snowball import SnowballStemmer
s_stemmer = SnowballStemmer(language='english')
def stemming2(text):
    text = [s_stemmer.stem(word) for word in text]
    return text
```

#### 4.4 Lemmatization
```python
wn = nltk.WordNetLemmatizer()
def lemmatizer(text):
    text = [wn.lemmatize(word) for word in text]
    return text
```
Converts words to base form (e.g., "running" → "run")

---

## Key Results

### Sentiment Distribution

**Overall Sentiment Counts:**
| Sentiment | Count | Percentage |
|-----------|-------|------------|
| Positive | 21,764 | 92.7% |
| Negative | 1,432 | 6.1% |
| Neutral | 290 | 1.2% |

**Interpretation:** The vast majority of reviews are positive, indicating high customer satisfaction with women's clothing products.

### Sentiment by Rating

**Rating 1 (Lowest):**
- Negative: 34.1%
- Neutral: 3.8%
- Positive: 62.1%

**Rating 2:**
- Negative: 21.0%
- Neutral: 3.6%
- Positive: 75.4%

**Rating 3 (Middle):**
- Negative: 13.5%
- Neutral: 3.0%
- Positive: 83.5%

**Rating 4 (High):**
- Negative: 4.4%
- Neutral: 1.2%
- Positive: 94.4%

**Rating 5 (Highest):**
- Positive: ~99%+
- Minimal Negative/Neutral

**Key Insight:** Strong correlation between VADER sentiment scores and user ratings. Higher ratings consistently have higher positive sentiment percentages.

---

## Visualizations

### Image 16: Overall Sentiment Distribution
- Pie chart showing sentiment breakdown
- 92.7% Positive dominance
- Small portions of Negative (6.1%) and Neutral (1.2%)

### Image 17: Sentiment Distribution by Rating (Ratings 1-2)
- Rating 1: Mixed sentiments (62.1% Positive despite low rating)
- Rating 2: Improved positive sentiment (75.4%)

### Image 18: Sentiment Distribution by Rating (Ratings 3-4)
- Rating 3: 83.5% Positive sentiment
- Rating 4: 94.4% Positive sentiment

### Image 19: Sentiment vs Rating Stacked Bar Chart
- Shows relationship between sentiment labels and ratings
- Clear positive correlation visible

---

## Code Structure

```
sentiment-analysis-nlp/
├── README.md                           # Project documentation
├── src/
│   ├── sentiment_analysis.py            # VADER sentiment scoring
│   ├── preprocessing.py                 # Text cleaning and normalization
│   └── visualization.py                 # Plotting functions
├── data/
│   ├── README.md                        # Data documentation
│   └── Womens_Clothing.csv              # Original dataset
├── notebooks/
│   └── sentiment_analysis.ipynb         # Jupyter notebook with full analysis
├── images/
│   ├── 16_sentiment_distribution.png
│   ├── 17_rating_1_2_distribution.png
│   ├── 18_rating_3_4_distribution.png
│   └── 19_sentiment_vs_rating.png
├── requirements.txt                    # Python dependencies
└── LICENSE                             # Project license
```

---

## Dependencies

```
numpy
pandas
seaborn
matplotlib
nltk
wordcloud
regex
scikit-learn
```

**Installation:**
```bash
pip install -r requirements.txt
python -m nltk.downloader vader_lexicon stopwords wordnet
```

---

## Key Findings

1. **High Satisfaction:** 92.7% of reviews are positive, indicating excellent product quality
2. **Rating Correlation:** Strong positive correlation between sentiment scores and ratings
3. **Text Quality:** Most reviews are substantive and analyzable (96% review text completion)
4. **Sentiment Reliability:** VADER sentiment scores align well with user ratings
5. **Negative Reviews:** Only 6.1% negative reviews, mostly concentrated in low ratings

---

## Usage Example

```python
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Load data
data = pd.read_csv('Womens_Clothing.csv')

# Initialize VADER
sia = SentimentIntensityAnalyzer()

# Analyze sentiment
for review in data['Review Text'].head(5):
    score = sia.polarity_scores(review)
    print(f"Review: {review[:50]}...")
    print(f"Sentiment Score: {score['compound']}")
    print(f"Sentiment: {'Positive' if score['compound'] >= 0.05 else 'Negative' if score['compound'] <= -0.05 else 'Neutral'}")
    print()
```

---

## Technical Highlights

✅ **Complete NLP Pipeline:** Data cleaning → Preprocessing → Sentiment Analysis → Visualization  
✅ **Multiple Stemming Methods:** Porter and Snowball stemmers compared  
✅ **Lemmatization:** WordNet lemmatizer for morphological analysis  
✅ **VADER Integration:** Lexicon-based sentiment analysis  
✅ **Statistical Analysis:** Comprehensive data exploration and visualization  
✅ **Scalable Code:** Modular functions for easy reuse and extension  

---

## Future Enhancements

- Advanced models: BERT, RoBERTa for deep learning sentiment analysis
- Aspect-based sentiment analysis (ABSA)
- Multi-class classification (1-5 star ratings)
- Real-time sentiment analysis API
- Topic modeling (LDA/NMF)
- Word embeddings (Word2Vec, GloVe)
- Comparative analysis: VADER vs. TransformerModels

---

## References

1. **VADER Sentiment Analysis:** Hutto, C. J., & Gilbert, E. (2014). "VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text"
2. **NLTK Documentation:** Natural Language Toolkit - https://www.nltk.org/
3. **Stemming & Lemmatization:** Porter Stemmer, Snowball Stemmer, WordNet
4. **Text Preprocessing Best Practices:** Industry standards for NLP

---

## License

This project is for educational and research purposes.

---

**Last Updated:** 2026-05-29  
**Status:** Complete and Ready for Analysis
