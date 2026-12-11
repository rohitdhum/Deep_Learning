import chromadb 
from sentence_transformers import SentenceTransformer, util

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

# Create Chromadb client
client = chromadb.PersistentClient(path="./MarvellousDB")

# Create Collection 
collection = client.get_or_create_collection(
    name = "marvellous_knowledge",
    configuration = {"hnsw":{"space":"cosine"}}
) # Hirarchical Nevigable Small World (hnsw)

# Store Documents and Embeddings
collection.upsert(
    ids = ["doc1","doc2","doc3","doc4","doc5"],
    documents = documents,
    embeddings = document_embedding.tolist()
)

print("Total Documents :", collection.count())

# Accept question 
query = input("Enter your question")

# Generate Query Embedding
query_embedding = model.encode(query, convert_to_tensor=True)

# Calculate similarity
scores = util.cos_sim(query_embedding, document_embedding)[0]

# Find top 2 matching documents
top_result = scores.topk(2)

print("Top 2 relevent documents")

for index in top_result.indices:
    print(documents[index.item()])
