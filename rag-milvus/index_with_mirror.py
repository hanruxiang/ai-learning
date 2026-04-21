#!/usr/bin/env python3
"""
RAG Document Indexing Program with HF-Mirror support
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import sys
from pathlib import Path
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# Configuration
MILVUS_HOST = "127.0.0.1"
MILVUS_PORT = 19530
COLLECTION_NAME = "rag_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSION = 384
DATA_DIR = Path(__file__).parent / "data"

def connect_milvus():
    """Connect to Milvus server"""
    print(f"Connecting to Milvus at {MILVUS_HOST}:{MILVUS_PORT}...")
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)
    print("✓ Connected to Milvus")

def create_collection():
    """Create or reset collection"""
    # Drop existing collection if it exists
    if utility.has_collection(COLLECTION_NAME):
        print(f"Dropping existing collection '{COLLECTION_NAME}'...")
        utility.drop_collection(COLLECTION_NAME)

    # Define schema
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=DIMENSION),
    ]
    schema = CollectionSchema(fields=fields, description="RAG document collection")
    collection = Collection(name=COLLECTION_NAME, schema=schema)

    # Create index
    index_params = {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 256}
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    print(f"✓ Created collection '{COLLECTION_NAME}' with HNSW index")

    return collection

def load_embedding_model():
    """Load sentence transformer model"""
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    print(f"✓ Model loaded (dimension: {embedder.get_sentence_embedding_dimension()})")
    return embedder

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file"""
    print(f"  Extracting text from {pdf_path.name}...")
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def split_text(text, chunk_size=512, overlap=50):
    """Split text into chunks"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks

def index_documents(collection, embedder):
    """Index documents from data directory"""
    if not DATA_DIR.exists():
        print(f"Error: Data directory not found: {DATA_DIR}")
        return

    documents = []
    sources = []

    # Find all documents
    for file_path in DATA_DIR.glob("*"):
        if file_path.is_file() and not file_path.name.startswith('.'):
            print(f"\nProcessing: {file_path.name}")

            if file_path.suffix.lower() == '.pdf':
                text = extract_text_from_pdf(file_path)
            elif file_path.suffix.lower() in ['.md', '.txt']:
                print(f"  Reading text file...")
                text = file_path.read_text(encoding='utf-8')
            else:
                print(f"  Skipping (unsupported format)")
                continue

            # Split into chunks
            chunks = split_text(text)
            print(f"  Split into {len(chunks)} chunks")

            for chunk in chunks:
                documents.append(chunk)
                sources.append(file_path.name)

    if not documents:
        print("No documents to index!")
        return

    print(f"\nTotal chunks to index: {len(documents)}")

    # Generate embeddings
    print("Generating embeddings (this may take a while)...")
    embeddings = embedder.encode(documents, show_progress_bar=True)

    # Insert into Milvus
    print("Inserting into Milvus...")
    data = [documents, sources, embeddings]
    collection.insert(data)
    collection.flush()
    print(f"✓ Inserted {len(documents)} chunks")

    # Load collection for search
    collection.load()
    print("✓ Collection loaded for search")

def main():
    print("=" * 50)
    print("RAG Document Indexing")
    print("=" * 50)

    try:
        # Connect to Milvus
        connect_milvus()

        # Load embedding model
        embedder = load_embedding_model()

        # Create collection
        collection = create_collection()

        # Index documents
        index_documents(collection, embedder)

        print("\n" + "=" * 50)
        print("Indexing completed successfully!")
        print("=" * 50)

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
