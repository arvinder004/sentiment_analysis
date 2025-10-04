# Twitter Sentiment Analysis

This project is a deep learning-based sentiment analysis tool for classifying tweets as either positive or negative. It utilizes a Bidirectional LSTM (Long Short-Term Memory) model built with TensorFlow and Keras. The entire workflow, from data preprocessing to model training and evaluation, is detailed in the `main.ipynb` Jupyter Notebook.

## Features
- **Dataset**: Trained on the Sentiment140 dataset, which contains 1.6 million labeled tweets.
- **Preprocessing**: Includes comprehensive text cleaning steps:
  - Lowercasing text
  - Removing URLs, mentions, and punctuation
  - Lemmatization
  - Stopword removal
- **Model**: A Bidirectional LSTM network to capture contextual information from tweet text.
- **Frameworks**: Built with `TensorFlow`, `Keras`, `scikit-learn`, `NLTK`, and `pandas`.
- **Web Interface**: A simple Flask application (`app.py`) is provided to interact with the trained model.

Download the dataset from Kaggle. - https://www.kaggle.com/datasets/kazanova/sentiment140