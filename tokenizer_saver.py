import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

RANDOM_STATE = 42
MAX_WORDS = 10000
MAX_SEQUENCE_LENGTH = 30
DATASET_PATH = 'preprocessed_data.csv'

print("Loading preprocessed data to recreate and save tokenizer...")
try:
    df = pd.read_csv(DATASET_PATH, encoding="ISO-8859-1")
    df.dropna(subset=['clean_text'], inplace=True)
except FileNotFoundError:
    print(f"Error: {DATASET_PATH} not found. Please ensure it exists.")
    exit()

x = df['clean_text']
y = df['target']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<unk>')
tokenizer.fit_on_texts(x_train)

with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("Tokenizer saved successfully.")