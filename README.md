Fake News Detection using BERT (Transformer-Based NLP)

This project applies a pretrained BERT transformer model to the fake news classification task and compares its behavior with classical NLP models under different data distributions.

# Features

Fine-tuned pretrained BERT for binary news classification

Compared performance with TF-IDF + Linear SVM

Analyzed behavior under dataset shift

# Approach

Tokenization, attention masks, and padding for transformer inputs

Fine-tuned BERT on labeled news articles

Evaluated both classical and transformer models

# Results

Achieved ~99% validation accuracy with stable convergence in 1–2 epochs

Matched or exceeded classical models on in-distribution data

Observed increased uncertainty on real-world, stylistically diverse articles, highlighting semantic generalization

# Tech Stack

Python, BERT, Transformers, PyTorch, Scikit-learn, Numpy
