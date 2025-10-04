from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

print("Checking/downloading NLTK data...")
required_nltk_data = ['stopwords', 'wordnet', 'omw-1.4']
for data_name in required_nltk_data:
    try:
        nltk.data.find(f'corpora/{data_name}')
        print(f"NLTK '{data_name}' already present.")
    except LookupError: # This is often the error when data isn't found locally
        print(f"NLTK '{data_name}' not found, attempting download...")
        nltk.download(data_name)
    except Exception as e:
        print(f"An unexpected error occurred trying to check/download NLTK '{data_name}': {e}")

app = Flask(__name__)

MODEL_PATH = './models/sentiment_analysis_model.h5'
TOKENIZER_PATH = './models/tokenizer.pickle'
MAX_SEQUENCE_LENGTH = 30

print("Loading model and tokenizer...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, 'rb') as handle:
        tokenizer = pickle.load(handle)
    print("Model and tokenizer loaded successfully!")
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    model = None
    tokenizer = None


lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    processed_tokens = []
    for word in tokens:
        if word not in stop_words:
            processed_tokens.append(lemmatizer.lemmatize(word))
    return ' '.join(processed_tokens)


@app.route('/', methods=['GET','POST'])
def index():
    sentiment = None
    probability = None
    tweet_text = ""

    if request.method == 'POST':
        tweet_text = request.form['tweet_text']
        if model and tokenizer:
            cleaned_text = preprocess_text(tweet_text)
            sequences = tokenizer.texts_to_sequences([cleaned_text])
            padded_sequences = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LENGTH, padding ='post', truncating='post')

            prediction_proba = model.predict(padded_sequences)[0][0]
            sentiment = 'Positive' if prediction_proba > 0.5 else 'Negative'
            probability = f"{prediction_proba:.2f}"
        else:
            sentiment = "Model or tokenizer not loaded"
            probability = "N/A"
    
    return render_template('index.html', sentiment=sentiment, probability=probability, tweet_text=tweet_text)


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5001)