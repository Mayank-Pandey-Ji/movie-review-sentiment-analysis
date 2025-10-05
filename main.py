## Step 1: Import libraries and load the model

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.datasets import imdb
# Load the imdb dataset
word_index = imdb.get_word_index()
reverse_word_index = {value: key for (key, value) in word_index.items()}
# Load the model
model = load_model('simple_rnn_imdb.keras')
model.summary()
# Preprocess the review
def preprocess_review(review, maxlen=500):
    # Tokenize the review
    tokens = review.lower().split()
    # Convert words to indices based on the imdb word index
    indices = [word_index.get(word, 2) for word in tokens]  # 2 is for unknown words
    # Pad the sequence to ensure uniform input size
    padded_sequence = sequence.pad_sequences([indices], maxlen=maxlen)
    return padded_sequence  

# step 2: Define the prediction function
def predict_review(review):
    # Preprocess the review
    processed_review = preprocess_review(review)
    # Make the prediction
    prediction = model.predict(processed_review)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, prediction[0][0]

## sep 3 :streamlit app
import streamlit as st
st.title("Movie Review Sentiment Analysis")
st.write("Enter a movie review and get the sentiment prediction (Positive/Negative).")
user_review = st.text_area("Enter your movie review here:")
if st.button("Predict Sentiment"):
    if user_review:
        sentiment, confidence = predict_review(user_review)
        st.write(f"Predicted Sentiment: {sentiment} (Confidence: {confidence:.2f})")
    else:
        st.write("Please enter a review to analyze.")