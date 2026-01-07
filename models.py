# models.py
import numpy as np
from sentiment_data import *
from utils import *
import random
from collections import Counter
from math import exp 

class FeatureExtractor(object):
    """
    Feature extraction base type. Takes a sentence and returns an indexed list of features.
    """
    def get_indexer(self):
        raise Exception("Don't call me, call my subclasses")

    def extract_features(self, sentence: List[str], add_to_indexer: bool=False) -> Counter:
        """
        Extract features from a sentence represented as a list of words. Includes a flag add_to_indexer to
        :param sentence: words in the example to featurize
        :param add_to_indexer: True if we should grow the dimensionality of the featurizer if new features are encountered.
        At test time, any unseen features should be discarded, but at train time, we probably want to keep growing it.
        :return: A feature vector. We suggest using a Counter[int], which can encode a sparse feature vector (only
        a few indices have nonzero value) in essentially the same way as a map. However, you can use whatever data
        structure you prefer, since this does not interact with the framework code.
        """
        raise Exception("Don't call me, call my subclasses")


class UnigramFeatureExtractor(FeatureExtractor):
    """
    Extracts unigram bag-of-words features from a sentence. It's up to you to decide how you want to handle counts
    and any additional preprocessing you want to do.
    """
    def __init__(self, indexer: Indexer):
        self.indexer = indexer
    def get_indexer(self) -> Indexer:
        return self.indexer

    def extract_features(self, sentence: List[str], add_to_indexer: bool=False) -> Counter:
        features = Counter()
        for word in sentence:
            word_feature = word.lower()
            if not word_feature.isalpha():
                continue
            idx = self.indexer.add_and_get_index(word_feature, add=add_to_indexer)
            if idx != -1:
                features[idx] += 1
        return features
        


class BigramFeatureExtractor(FeatureExtractor):
    """
    Bigram feature extractor analogous to the unigram one.
    """
    def __init__(self, indexer: Indexer):
        self.indexer = indexer

    def get_indexer(self) -> Indexer:
        return self.indexer

    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        features = Counter()
        for i in range(len(sentence) - 1):
            word1 = sentence[i].lower()
            word2 = sentence[i+1].lower()
            bigram_feature = f"BIGRAM={word1}|{word2}"
            idx = self.indexer.add_and_get_index(bigram_feature, add=add_to_indexer)
            if idx != -1:
                features[idx] += 1
        return features
        

class BetterFeatureExtractor(FeatureExtractor):
    """
    Better feature extractor...try whatever you can think of!
    """
    def __init__(self, indexer: Indexer):
        self.indexer = indexer
        self.stopwords = {"a", "an", "and", "the", "in", "on", "at", "to", "of", "for", "is", "was", "it", "i", "you", "he", "she", "they", "them", "with"}

    def get_indexer(self) -> Indexer:
        return self.indexer

    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        features = Counter()
        
        filtered_sentence = [word.lower() for word in sentence if word.lower() not in self.stopwords]

        for word in filtered_sentence:
            idx = self.indexer.add_and_get_index(word, add=add_to_indexer)
            if idx != -1:
                features[idx] += 1
        
        for i in range(len(filtered_sentence) - 1):
            word1 = filtered_sentence[i]
            word2 = filtered_sentence[i+1]
            bigram_feature = f"BIGRAM={word1}|{word2}"
            idx = self.indexer.add_and_get_index(bigram_feature, add=add_to_indexer)
            if idx != -1:
                features[idx] += 1

        return features


class SentimentClassifier(object):
    """
    Sentiment classifier base type
    """
    def predict(self, sentence: List[str]) -> int:
        """
        :param sentence: words (List[str]) in the sentence to classify
        :return: Either 0 for negative class or 1 for positive class
        """
        raise Exception("Don't call me, call my subclasses")


class TrivialSentimentClassifier(SentimentClassifier):
    """
    Sentiment classifier that always predicts the positive class.
    """
    def predict(self, sentence: List[str]) -> int:
        return 1


class PerceptronClassifier(SentimentClassifier):
    """
    Implement this class -- you should at least have init() and implement the predict method from the SentimentClassifier
    superclass. Hint: you'll probably need this class to wrap both the weight vector and featurizer -- feel free to
    modify the constructor to pass these in.
    """
    def __init__(self, weights, feat_extractor):
        self.weights = weights
        self.feat_extractor = feat_extractor

    def predict(self, sentence: List[str]) -> int:
        features = self.feat_extractor.extract_features(sentence, add_to_indexer=False)
        score = 0.0

        for idx, count in features.items():
            if idx < len(self.weights):
                score += self.weights[idx] * count
        
        return 1 if score > 0 else 0


class LogisticRegressionClassifier(SentimentClassifier):
    """
    Implement this class -- you should at least have init() and implement the predict method from the SentimentClassifier
    superclass. Hint: you'll probably need this class to wrap both the weight vector and featurizer -- feel free to
    modify the constructor to pass these in.
    """
    def __init__(self,  weights, feat_extractor):
        self.weights = weights
        self.feat_extractor = feat_extractor

    def predict(self, sentence: List[str]) -> int:
        features = self.feat_extractor.extract_features(sentence, add_to_indexer=False)
        score = 0.0
    
        for idx, count in features.items():
            if idx < len(self.weights):
                score += self.weights[idx] * count
        
        prob = 1.0 / (1.0 + exp(-score))
        
        return 1 if prob > 0.5 else 0 


def train_perceptron(train_exs: List[SentimentExample], feat_extractor: FeatureExtractor) -> PerceptronClassifier:
    """
    Train a classifier with the perceptron.
    :param train_exs: training set, List of SentimentExample objects
    :param feat_extractor: feature extractor to use
    :return: trained PerceptronClassifier model
    """
    for ex in train_exs:
        feat_extractor.extract_features(ex.words, add_to_indexer=True)
    
    num_features = len(feat_extractor.get_indexer())
    weights = np.zeros(num_features)
    epochs = 120
    #learning_rate = 0.01

    for epoch in range(epochs):
        learning_rate = 0.01/ (epoch + 1) 
        random.shuffle(train_exs)
        for ex in train_exs:
            features = feat_extractor.extract_features(ex.words, add_to_indexer=False)
            
            score = 0.0
            for idx, count in features.items():
                score += weights[idx] * count
            prediction = 1 if score > 0 else 0

            if prediction != ex.label:
                if ex.label == 1: 
                    for idx, count in features.items():
                        weights[idx] += learning_rate * count
                else: 
                    for idx, count in features.items():
                        weights[idx] -= learning_rate * count
    return PerceptronClassifier(weights, feat_extractor)


def train_logistic_regression(train_exs: List[SentimentExample], feat_extractor: FeatureExtractor) -> LogisticRegressionClassifier:
    """
    Train a logistic regression model.
    :param train_exs: training set, List of SentimentExample objects
    :param feat_extractor: feature extractor to use
    :return: trained LogisticRegressionClassifier model
    """
    for ex in train_exs:
        feat_extractor.extract_features(ex.words, add_to_indexer=True)
    num_features = len(feat_extractor.get_indexer())
    weights = np.zeros(num_features)

    epochs = 40
    initial_learning_rate = 0.01 

    # Lists that is storing the data for plotting part
    epoch_numbers = list(range(1, epochs + 1))
    log_likelihoods = []
    dev_accuracies = []

    dev_exs = read_sentiment_examples("data/dev.txt")

    for epoch in range(epochs):
        learning_rate = initial_learning_rate / (1 + 0.01 * epoch)
        random.shuffle(train_exs)
        for ex in train_exs:
            features = feat_extractor.extract_features(ex.words, add_to_indexer=False)
            score = sum(weights[idx] * count for idx, count in features.items())
            y_hat = 1.0 / (1.0 + exp(-score))
            error = ex.label - y_hat
            for idx, count in features.items():
                weights[idx] += learning_rate * error * count
        
        current_log_likelihood = 0
        for ex in train_exs:
            score = sum(weights[idx] * count for idx, count in feat_extractor.extract_features(ex.words).items())
            prob = 1.0 / (1.0 + exp(-score))
            epsilon = 1e-9 
            current_log_likelihood += ex.label * np.log(prob + epsilon) + (1 - ex.label) * np.log(1 - prob + epsilon)
        log_likelihoods.append(current_log_likelihood)

        num_correct = 0
        temp_classifier = LogisticRegressionClassifier(weights, feat_extractor)
        for dev_ex in dev_exs:
            prediction = temp_classifier.predict(dev_ex.words)
            if prediction == dev_ex.label:
                num_correct += 1
        dev_accuracies.append(num_correct / len(dev_exs))
        
        print(f"Epoch {epoch + 1}: Log-Likelihood={current_log_likelihood:.2f}, Dev Accuracy={dev_accuracies[-1]:.4f}")
    
    # plotting result code
    """
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots()

    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Training Log-Likelihood', color='tab:blue')
    ax1.plot(epoch_numbers, log_likelihoods, color='tab:blue', marker='o')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax2 = ax1.twinx()
    ax2.set_ylabel('Development Accuracy', color='tab:red')
    ax2.plot(epoch_numbers, dev_accuracies, color='tab:red', marker='x')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    fig.tight_layout()
    plt.title(f'Performance vs. Epochs (LR={learning_rate})')
    plt.show()
    """
                
    return LogisticRegressionClassifier(weights, feat_extractor)


def train_model(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample]) -> SentimentClassifier:
    """
    Main entry point for your modifications. Trains and returns one of several models depending on the args
    passed in from the main method. You may modify this function, but probably will not need to.
    :param args: args bundle from sentiment_classifier.py
    :param train_exs: training set, List of SentimentExample objects
    :param dev_exs: dev set, List of SentimentExample objects. You can use this for validation throughout the training
    process, but you should *not* directly train on this data.
    :return: trained SentimentClassifier model, of whichever type is specified
    """
    # Initialize feature extractor
    if args.model == "TRIVIAL":
        feat_extractor = None
    elif args.feats == "UNIGRAM":
        # Add additional preprocessing code here
        feat_extractor = UnigramFeatureExtractor(Indexer())
    elif args.feats == "BIGRAM":
        # Add additional preprocessing code here
        feat_extractor = BigramFeatureExtractor(Indexer())
    elif args.feats == "BETTER":
        # Add additional preprocessing code here
        feat_extractor = BetterFeatureExtractor(Indexer())
    else:
        raise Exception("Pass in UNIGRAM, BIGRAM, or BETTER to run the appropriate system")

    # Train the model
    if args.model == "TRIVIAL":
        model = TrivialSentimentClassifier()
    elif args.model == "PERCEPTRON":
        model = train_perceptron(train_exs, feat_extractor)
    elif args.model == "LR":
        model = train_logistic_regression(train_exs, feat_extractor)
    else:
        raise Exception("Pass in TRIVIAL, PERCEPTRON, or LR to run the appropriate system")
    return model





#Below code isof top 10 +ve & -ve words
def inspect_weights(epochs_to_run):
    print(f"--- Training a model for {epochs_to_run} epochs to inspect weights ---")
    from sentiment_data import read_sentiment_examples

    train_exs = read_sentiment_examples("data/train.txt")
    
    feat_extractor = UnigramFeatureExtractor(Indexer())
    model = train_perceptron(train_exs, feat_extractor)
    weights = model.weights
    indexer = model.feat_extractor.get_indexer()
    
    sorted_indices = np.argsort(weights)
    
    print("\nTOP 10 POSITIVE WORDS:")
    for i in range(1, 11):
        idx = sorted_indices[-i]
        feature_name = indexer.get_object(idx)
        print(f"- {feature_name}: {weights[idx]:.4f}")
        
    print("\nTOP 10 NEGATIVE WORDS:")
    for i in range(10):
        idx = sorted_indices[i]
        feature_name = indexer.get_object(idx)
        print(f"- {feature_name}: {weights[idx]:.4f}")


if __name__ == '__main__':
    num_epochs_for_best_model = 120

    inspect_weights(num_epochs_for_best_model)