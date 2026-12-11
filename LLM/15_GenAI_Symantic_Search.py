from sentence_transformers import SentenceTransformer
from sentence_transformers import util

# Load Pretrained Embedding Model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Knowledge Base
documents = [
    "Python is used for machine learning",
    "Java is used for enterprise application",
    "SOL is used to manage databases",
    "HTML is used to create web pages",
    "TensorFlow is used for deep learning"
]

# Generate Document Embedding 
document_embedding = model.encode(documents, convert_to_tensor=True)

# Accept question 
query = input("Enter your question")

# Generate Query Embedding
query_embedding = model.encode(query, convert_to_tensor=True)

# Calculate similarity
scores = util.cos_sim(query_embedding, document_embedding)[0]

# Display Scores
for index, score in enumerate(scores):
    print(documents[index], ":", score.item())

# Find the best Document
best_index = scores.argmax().item()

print("Most relevant document :")
print(documents[best_index])

