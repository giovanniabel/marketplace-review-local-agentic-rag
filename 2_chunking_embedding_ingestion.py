#################################################################################################################################################################
###############################   1.  IMPORTING MODULES AND INITIALIZING VARIABLES   ############################################################################
#################################################################################################################################################################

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

###############################   INITIALIZE EMBEDDINGS MODEL  #################################################################################################

embeddings = OllamaEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
)

###############################   DELETE QDRANT DB IF EXISTS AND INITIALIZE   ##################################################################################

if os.path.exists(os.getenv("DATABASE_LOCATION")):
    shutil.rmtree(os.getenv("DATABASE_LOCATION"))

client = QdrantClient(path=os.getenv("DATABASE_LOCATION"))
collection_name = os.getenv("COLLECTION_NAME")

# Get embedding dimensions dynamically
sample_embedding = embeddings.embed_query("Hello world")
dimension = len(sample_embedding)

if not client.collection_exists(collection_name):
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )

vector_store = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings,
)

###############################   INITIALIZE TEXT SPLITTER   ###################################################################################################

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

#################################################################################################################################################################
###############################   2.  PROCESSING THE JSON RESPONSE LINE BY LINE   ###############################################################################
#################################################################################################################################################################

###############################   FUNCTION TO EXTRACT RESPONSE LINE BY LINE   ###################################################################################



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

file_content = process_json_lines(os.getenv("DATASET_STORAGE_FOLDER")+"data.json")


#################################################################################################################################################################
###############################   3.  CHUNKING, EMBEDDING AND INGESTION   #######################################################################################
##################################################################################################################################################################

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