# MoodLens - Sentiment Analysis with Linear Classifiers

## Project Overview
This project implements linear classifiers (Perceptron and Logistic Regression) to perform binary sentiment classification on movie reviews. Using the Rotten Tomatoes dataset, the system classifies reviews as either **positive** or **negative**.

The project explores various feature extraction techniques—including Unigrams, Bigrams, and a custom "Better" feature extractor—to optimize model performance.

## Dataset
* **Source:** Movie review snippets from Rotten Tomatoes (Socher et al., 2013).
* **Task:** Binary classification (0 for negative, 1 for positive).
* **Structure:** The dataset is split into training, development (dev), and blind test sets.

## Methodology

### Models Implemented
1.  **Perceptron:** A linear classifier that updates weights based on prediction errors.
    * **Optimization:** Implemented with a decaying learning rate schedule (`0.01 / (epoch + 1)`) to ensure convergence.
    * **Training:** Trained for 120 epochs.
2.  **Logistic Regression:** A probabilistic linear classifier trained using Stochastic Gradient Descent (SGD) to maximize the log-likelihood of the training data.
    * **Optimization:** Uses a decaying learning rate (`initial / (1 + 0.01 * epoch)`).
    * **Training:** Trained for 40 epochs.

### Feature Engineering
* **Unigram Features:** Bag-of-words representation using single words.
* **Bigram Features:** Indicators for adjacent pairs of words to capture context (e.g., "not good").
* **"Better" Feature Extractor:** A hybrid approach that yielded the highest accuracy. It involves:
    * **Stopword Removal:** Explicitly filters out a set of frequent, low-information words (e.g., "the", "is", "at") to reduce noise.
    * **Hybridization:** Aggregates both Unigrams and Bigrams from the cleaned text to capture both keyword sentiment and contextual phrases.

## Results
The models were evaluated on the Development Set. The **Logistic Regression model with the "Better" feature extractor** achieved the highest performance.

| Model | Feature Set | Dev Accuracy | Key Observation |
| :--- | :--- | :--- | :--- |
| **Perceptron** | Unigram | 75.92% | Baseline performance. |
| **Logistic Regression** | Unigram | 77.64% | Outperformed Perceptron; robust baseline. |
| **Perceptron** | Bigram | 71.22% | Suffered from overfitting due to sparse features. |
| **Logistic Regression** | Bigram | 73.17% | Slightly better than Perceptron but still overfit. |
| **Perceptron** | **Better (Hybrid)** | **76.49%** | Improved stability over standard bigrams. |
| **Logistic Regression** | **Better (Hybrid)** | **79.47%** | **Best Performance.** Effectively balanced noise reduction and context. |

## Key Findings
* **Overfitting:** Using Bigrams alone led to high training accuracy (near 100%) but poor dev accuracy, indicating the model memorized specific pairs that didn't generalize.
* **Context Matters:** Combining Unigrams and Bigrams while removing stopwords allowed the model to focus on sentiment-rich words and phrases, resulting in the best generalization.
* **Interpretable Weights:** Analysis of model weights showed strong alignment with human intuition (e.g., Positive: "appealing", "solid"; Negative: "stupid", "mess").

## Project Structure
* `models.py`: Contains the core implementation of the classifiers (Perceptron, Logistic Regression) and feature extractors.
* `sentiment_classifier.py`: The main driver script for training and evaluation.
* `sentiment_data.py`: Handles data loading and preprocessing.
* `utils.py`: Utility classes for indexing and data structures.

## How to Run
To run the models, use the command line interface provided by `sentiment_classifier.py`.

**Run Perceptron with Unigram Features:**

python sentiment_classifier.py --model PERCEPTRON --feats UNIGRAM

**Run Logistic Regression with "Better" Features:**

python sentiment_classifier.py --model LR --feats BETTER

## Requirements
Python 3.5+

Numpy