# --- 1. Importing Modules and Initializing Variables ---

from dotenv import load_dotenv
import os
import json
import pandas as pd
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from uuid import uuid4
import shutil
import time


load_dotenv()

# --- Initialize Embeddings Model ---

embeddings = OllamaEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
)

# --- Initialize Qdrant Client ---

qdrant_url = os.getenv("QDRANT_URL")
database_location = os.getenv("DATABASE_LOCATION")
collection_name = os.getenv("COLLECTION_NAME")

if qdrant_url:
    print(f"Connecting to Qdrant server at: {qdrant_url}")
    client = QdrantClient(url=qdrant_url)
else:
    print(f"Connecting to local Qdrant database file at: {database_location}")
    if database_location and os.path.exists(database_location):
        shutil.rmtree(database_location)
    client = QdrantClient(path=database_location)

# Get embedding dimensions dynamically
sample_embedding = embeddings.embed_query("Hello world")
dimension = len(sample_embedding)

# Recreate collection to ensure a clean start (equivalent to deleting db folder in local mode)
if client.collection_exists(collection_name):
    print(f"Collection '{collection_name}' already exists. Deleting it to start fresh...")
    client.delete_collection(collection_name)

print(f"Creating collection '{collection_name}'...")
client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
)

vector_store = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings,
)

# --- Initialize Text Splitter ---

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

# --- 2. Processing the JSON Response Line by Line ---

# --- Function to Extract Response Line by Line ---



def process_json_lines(file_path):
    """Process each JSON line and extract relevant information."""
    extracted = []

    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            extracted.append(obj)

    return extracted

dataset_folder = os.getenv("DATASET_STORAGE_FOLDER") or "datasets/"
dataset_file = os.path.join(dataset_folder, "data.json")

if not os.path.exists(dataset_file):
    print(f"\n❌ Error: Dataset file not found at '{dataset_file}'")
    print("💡 Tip: Please run '1_scraping_amazon.py' first to scrape the product reviews and save them.")
    exit(1)

file_content = process_json_lines(dataset_file)
# --- 3. Chunking, Embedding and Ingestion ---

for line in file_content:

    # Skip reviews with no review text
    review_text = line.get('review_text', '')
    if not review_text:
        continue

    product_name = line.get('product_name', 'Unknown Product')
    author_name = line.get('author_name', 'Anonymous')
    review_header = line.get('review_header', '')
    rating = line.get('rating', 'N/A')

    # Compose a structured text block for embedding
    composed_text = f"Product: {product_name}\nReview Title: {review_header}\nRating: {rating}/5\nReviewer: {author_name}\n\n{review_text}"

    print(f"Processing review by {author_name} for {product_name[:50]}...")

    texts = []
    texts = text_splitter.create_documents(
        [composed_text],
        metadatas=[{
            "source": line.get('url', ''),
            "product_name": product_name,
            "author_name": author_name,
            "review_header": review_header,
            "rating": str(rating),
        }]
    )

    uuids = [str(uuid4()) for _ in range(len(texts))]

    vector_store.add_documents(documents=texts, ids=uuids)

# Explicitly close the Qdrant client to prevent warnings during interpreter shutdown
client.close()
print("\n✅ Ingestion complete! Database connection closed successfully.")