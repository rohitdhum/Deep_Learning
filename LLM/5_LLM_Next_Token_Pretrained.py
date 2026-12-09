import torch 

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

# Pretrained model name
model_name = "distilgpt2"

# load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load pretrained language model
model = AutoModelForCausalLM.from_pretrained(model_name)

# Input prompt
prompt = "Python is a very popular"

# Convert input into token ids
inputs = tokenizer(
    prompt,
    return_tensors = "pt"
)

# Enable Evaluation mode
model.eval()

# Perform inference without gradient calculations
with torch.no_grad():
    outputs = model(**inputs)

# Extact logits for final input position
logits = outputs.logits[0,-1,:]

# Convert logits into probabilities
probabilities = torch.softmax(
    logits,
    dim = -1
)

# Select files highest probability tokens
values, indices = torch.topk(
    probabilities,
    5
)

print("Input :", prompt)

for value, index in zip(values, indices):
    token = tokenizer.decode([index.item()])
    print(repr(token), round(value.item(), 4))