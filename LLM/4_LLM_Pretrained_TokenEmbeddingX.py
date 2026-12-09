import torch 

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

# Pretrained model name
model_name = "distilgpt2"

# load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load pretrained language model
model = AutoModelForCausalLM.from_pretrained(model_name)

# Input Sentence
sentence = "India is my country"

# Convert text into PyTorch tensors
inputs = tokenizer(
    sentence,
    return_tensors = "pt"
)

# Extract token ID
token_ids = inputs["input_ids"]

# Access the pretrained input embedding layer
embedding_layer = model.get_input_embeddings()

# Retrive the embedding vectors
embedding = embedding_layer(token_ids)

print("Input sentence :") 
print(sentence)

print("Token IDs :")
print(token_ids)

print("Embedding shape :")
print(embedding.shape)

print("First token Embedding :")
print(embedding[0,0, :10])