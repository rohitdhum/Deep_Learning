from transformers import AutoTokenizer

# Load Pretrained Tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Input Sentence
sentence = "Python is programming language I love it"

# Convert the sentence into tokens
tokens = tokenizer.tokenize(sentence)

token_ids = tokenizer.encode(
    sentence,
    add_special_tokens = False
)

# Convert token ids back to text
decoded = tokenizer.decode(token_ids)

print("Original Sentence :", sentence)

print("Tokens :", tokens)

print("Token IDs :", token_ids)

print("Decoded Sentence :", decoded)