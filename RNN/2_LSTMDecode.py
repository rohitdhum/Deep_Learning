#################################################
# Step 1 : Import required liabraries
#################################################

from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences

#################################################
# Step 2 : Configuration of values
#################################################

VOCAB_SIZE = 10000   # Consider most frequent 10000 unique words
MAX_LENGTH = 200     # Consider maximum 200 words in review\

#################################################
# Step 3 : Load the IMDB (Internet Movie DataBase) dataset
#################################################

print("-"*40)
print("Movie Review Sentiment Analysis using LSTM")
print("-"*40)

print("Loading the Dataset...")

(X_train, Y_train), (X_test, Y_test) = imdb.load_data(num_words = VOCAB_SIZE)

print("IMDB Dataset loaded successfully")

print("Number of training reviews :", len(X_train))
print("Number of testing reviews :", len(X_test))

#################################################
# X_train   Reviews used for training
# Y_train   Actual sentiments of training
# X_test    Reviews used for training
# Y_test    Actual sentiments of testing

# Sentiments :
# 0 -> Negative sentiment
# 1 -> Positive sentiment
#################################################

#################################################
# Step 4 : Load The Word Dictionary
#################################################

word_index = imdb.get_word_index()

# Dictionary contains mapping of word and its corresponding numbers
# Drisham is good movie -> (20 56 78 43)
# 20 -> Drisham
# 56 -> is
# 78 -> good
# 43 -> movie

#################################################
# Step 5 : Create Reverse Dictionary
#################################################

reverse_word_index = {}

for word, index in word_index.items():
    reverse_word_index[index+3] = word

#################################################
# Step 6 : Function to decode the review (number to word)
#################################################

def DecodeReview(encoded_review):
    words = []

    for number in encoded_review:
        if number >= 3: # ignore first 3
            word = reverse_word_index.get(number, "?")
            words.append(word)

    return " ".join(words)  # join the list of word

#################################################
# Step 7 : Display sample review
#################################################

print("-"*40)
print("---------- Sample Reviews ----------")
print("-"*40)

for i in range(3,7):
    review = DecodeReview(X_train[i])

    print("-"*40)

    print("Review number :", i+1)
    print("Review :")
    print(review)

    print("-"*40)

    if Y_train[i] == 1:
        print("Sentiment : POSITIVE")
    else:
        print("Sentiment : NEGATIVE")