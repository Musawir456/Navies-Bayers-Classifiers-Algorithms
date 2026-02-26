# Naive Bayes Classifiers Algorithm

A practical implementation and tutorial guide for Naive Bayes algorithms, one of the most popular probabilistic classifiers used for text classification, spam detection, sentiment analysis, and many other applications.

## 📋 Overview

This repository contains detailed implementations, tutorials, and real-world examples of **Naive Bayes Classifiers**, a family of simple yet powerful probabilistic machine learning algorithms based on Bayes' theorem with the assumption of feature independence. Despite its simplicity, Naive Bayes is highly effective for classification tasks and serves as a strong baseline for many NLP applications.

## 🎯 What is Naive Bayes Classifier?

Naive Bayes is a probabilistic classifier that:
- Uses Bayes' theorem to calculate class probabilities
- Assumes independence between features (naive assumption)
- Calculates posterior probability P(Class|Features)
- Works with both continuous and categorical data
- Provides interpretable probability-based predictions

### Mathematical Foundation
```
P(Class|Features) = P(Features|Class) × P(Class) / P(Features)
```

Where:
- **P(Class|Features)**: Posterior probability (what we want to find)
- **P(Features|Class)**: Likelihood (probability of features given class)
- **P(Class)**: Prior probability (class frequency)
- **P(Features)**: Evidence (probability of features)

### Why Use Naive Bayes?
✅ Fast and efficient training  
✅ Works well with high-dimensional data  
✅ Excellent for text classification  
✅ Probabilistic predictions with confidence scores  
✅ Low computational requirements  
✅ Handles both numerical and categorical data  
✅ Effective spam and sentiment analysis  

## 📁 Repository Structure

```
Navies-Bayers-Classifiers-Algorithms/
├── 14_naive_bayes_1_titanic_survival_prediction.ipynb
├── 14_naive_bayes_2_email_spam_filter.ipynb
├── 14_naive_bayes_examlee.ipynb
├── spam.csv                          # Email spam dataset
├── titanic.csv                       # Titanic survival dataset
└── README.md                         # This file
```

## 📚 Files Description

### `14_naive_bayes_1_titanic_survival_prediction.ipynb`
Comprehensive tutorial featuring:
- Titanic dataset analysis
- Data preprocessing and feature engineering
- Naive Bayes for survival prediction
- Model evaluation and metrics
- Cross-validation analysis
- Confusion matrix and ROC curves
- Probability interpretation

### `14_naive_bayes_2_email_spam_filter.ipynb`
Practical spam detection example including:
- Email spam classification
- Text preprocessing and tokenization
- Multinomial Naive Bayes for text
- TF-IDF vectorization
- Feature importance analysis
- Model performance optimization
- Real-world spam detection patterns

### `14_naive_bayes_examlee.ipynb`
Additional examples demonstrating:
- Gaussian Naive Bayes for continuous data
- Categorical Naive Bayes
- Multiple classification scenarios
- Performance comparison
- Best practices and tips

### `titanic.csv`
Titanic passenger dataset containing:
- 891 passenger records
- Features: Age, Sex, Pclass, Fare, Embarked, etc.
- Target: Survival (Yes/No)
- Real survival data for prediction practice

### `spam.csv`
Email spam classification dataset with:
- 5,571 email messages
- Text content and spam labels
- Real-world spam patterns
- Feature-rich for NLP applications

## 🚀 Getting Started

### Prerequisites
```
Python 3.7+
numpy
pandas
scikit-learn
matplotlib
seaborn
nltk
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Musawir456/Navies-Bayers-Classifiers-Algorithms.git
cd Navies-Bayers-Classifiers-Algorithms
```

2. Install required packages:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn nltk
```

3. Open Jupyter Notebook:
```bash
jupyter notebook
```

4. Explore the notebooks to learn and practice

## 💡 Key Concepts Covered

### Naive Bayes Variants
- **Gaussian Naive Bayes**: For continuous/numerical data
- **Multinomial Naive Bayes**: For discrete count data (text classification)
- **Bernoulli Naive Bayes**: For binary/boolean features
- **Complement Naive Bayes**: For imbalanced text data

### Core Concepts
- Bayes' theorem fundamentals
- Prior, likelihood, and posterior probabilities
- Feature independence assumption
- Conditional probability calculation
- Laplace smoothing for zero probabilities

### Text Processing
- Tokenization
- Vectorization (TF-IDF, Count Vectorizer)
- Stop word removal
- Text normalization
- Feature extraction from text

### Model Evaluation
- Accuracy, Precision, Recall
- F1-Score and ROC-AUC
- Confusion matrix
- Cross-validation
- Hyperparameter tuning

## 📊 Example Usage

### Basic Naive Bayes for Classification

```python
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load data
iris = load_iris()
X, y = iris.data, iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize and train Gaussian Naive Bayes
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# Make predictions
y_pred = gnb.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
```

### Spam Detection with Text Data

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import pandas as pd

# Load data
df = pd.read_csv('spam.csv')
X = df['text']
y = df['label']

# Create pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('mnb', MultinomialNB())
])

# Train
pipeline.fit(X_train, y_train)

# Predict
predictions = pipeline.predict(X_test)
confidence = pipeline.predict_proba(X_test)

print(f"Prediction: {predictions[0]}")
print(f"Confidence: {confidence[0]}")
```

### Titanic Survival Prediction

```python
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# Load data
df = pd.read_csv('titanic.csv')

# Prepare features
features = ['Pclass', 'Age', 'Fare']
X = df[features].fillna(df[features].mean())
y = df['Survived']

# Train model
model = GaussianNB()
model.fit(X, y)

# Make prediction
sample = [[3, 25, 10]]  # 3rd class, age 25, fare 10
prediction = model.predict(sample)
probability = model.predict_proba(sample)

print(f"Survival Prediction: {prediction[0]}")
print(f"Probability: {probability[0]}")
```

### Cross-Validation and Model Evaluation

```python
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()

# Cross-validation scores
cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Detailed metrics
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, average='weighted'):.4f}")
print(f"Recall: {recall_score(y_test, y_pred, average='weighted'):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred, average='weighted'):.4f}")
```

## 🔧 Naive Bayes Variants and Configuration

### Gaussian Naive Bayes
Best for: Continuous numerical features
```python
from sklearn.naive_bayes import GaussianNB

gnb = GaussianNB()
gnb.fit(X_train, y_train)
```

### Multinomial Naive Bayes
Best for: Discrete count data and text classification
```python
from sklearn.naive_bayes import MultinomialNB

mnb = MultinomialNB(alpha=1.0)  # alpha for smoothing
mnb.fit(X_train, y_train)
```

### Bernoulli Naive Bayes
Best for: Binary features
```python
from sklearn.naive_bayes import BernoulliNB

bnb = BernoulliNB(alpha=1.0)
bnb.fit(X_train, y_train)
```

### Categorical Naive Bayes
Best for: Categorical features
```python
from sklearn.naive_bayes import CategoricalNB

cnb = CategoricalNB(alpha=1.0)
cnb.fit(X_train, y_train)
```

## 📈 Common Use Cases

1. **Email Spam Detection**: Classify emails as spam or not spam
2. **Sentiment Analysis**: Determine positive/negative sentiment in text
3. **Document Classification**: Categorize documents into topics
4. **Medical Diagnosis**: Predict diseases based on symptoms
5. **Survival Prediction**: Estimate survival chances (Titanic example)
6. **Sentiment in Reviews**: Analyze product or movie reviews
7. **Multi-class Classification**: Classify text into multiple categories
8. **Fake News Detection**: Identify misleading or false information

## ⚠️ Important Considerations

### Advantages
✅ Fast training and prediction  
✅ Works well with high-dimensional data  
✅ Effective for text classification  
✅ Probabilistic predictions  
✅ Handles both numerical and categorical data  
✅ Low memory requirements  
✅ Good baseline classifier  

### Limitations
❌ Assumes feature independence (naive assumption)  
❌ May perform poorly with correlated features  
❌ Zero probability problem (needs smoothing)  
❌ Sensitive to irrelevant features  
❌ May be outperformed by complex models  

### Best Practices
- Use Laplace smoothing (alpha parameter) to handle zero probabilities
- Scale features appropriately
- Remove highly correlated features
- Use appropriate Naive Bayes variant for your data type
- Validate with cross-validation
- Compare with baseline models
- Analyze misclassified examples

## 🎓 When to Use Naive Bayes

✅ **Use Naive Bayes when:**
- You need fast, interpretable results
- Working with text data
- Features are roughly independent
- You need probabilistic predictions
- You have limited training data
- You need low computational overhead
- You want to establish a baseline

❌ **Avoid Naive Bayes when:**
- Features are highly correlated
- You need maximum accuracy
- You have complex non-linear patterns
- Data violates independence assumption significantly

## 📊 Performance Comparison

Typical accuracy ranges across datasets:
- **Spam Detection**: 95-98% accuracy
- **Sentiment Analysis**: 80-85% accuracy
- **Document Classification**: 75-90% accuracy
- **Medical Diagnosis**: 85-95% accuracy
- **Titanic Survival**: 75-80% accuracy

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report issues and bugs
- Suggest improvements
- Add more examples
- Optimize code
- Add new datasets
- Submit pull requests

## 📝 License

This project is open-source and available under the MIT License.

## 📧 Contact

For questions or suggestions, please reach out to the repository maintainer.

## 🔗 References

- [Scikit-learn Naive Bayes Documentation](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Bayes' Theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem)
- [Naive Bayes Classifier](https://en.wikipedia.org/wiki/Naive_Bayes_classifier)
- [Text Classification with Naive Bayes](https://www.kaggle.com/learn/text-classification)
- [NLP with Naive Bayes](https://nltk.org/)
- [Spam Detection Tutorial](https://www.kaggle.com/learn/machine-learning)

## 🚀 Next Steps

1. Start with Titanic survival prediction notebook
2. Move to email spam detection example
3. Explore additional examples notebook
4. Experiment with different Naive Bayes variants
5. Apply to your own datasets
6. Combine with other techniques (ensemble methods)
7. Compare with other classifiers

## 💾 Dataset Information

### Titanic Dataset
- **Source**: Kaggle
- **Records**: 891 passengers
- **Features**: 12 (Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, etc.)
- **Target**: Survived (0/1)
- **Use Case**: Survival prediction

### Spam Dataset
- **Source**: UCI Machine Learning Repository
- **Records**: 5,571 emails
- **Features**: Text content
- **Target**: Label (ham/spam)
- **Use Case**: Email spam classification

---

**Happy Learning!** 🎓 Naive Bayes is a fundamental algorithm - master it and explore its power across various applications!
