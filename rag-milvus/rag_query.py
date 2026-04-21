#!/usr/bin/env python3
"""
RAG Query Program - Interactive document retrieval
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import sys
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer

# Configuration
MILVUS_HOST = "127.0.0.1"
MILVUS_PORT = 19530
COLLECTION_NAME = "rag_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5  # Number of results to retrieve

class RAGRetriever:
    """RAG Document Retriever"""

    def __init__(self):
        """Initialize the retriever"""
        print(f"Connecting to Milvus at {MILVUS_HOST}:{MILVUS_PORT}...")
        connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)

        print(f"Loading collection '{COLLECTION_NAME}'...")
        self.collection = Collection(COLLECTION_NAME)
        self.collection.load()

        print(f"Loading embedding model: {EMBEDDING_MODEL}...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)

        print("✓ RAG Retriever initialized!\n")

    def query(self, question: str, top_k: int = TOP_K):
        """
        Query the RAG system

        Args:
            question: User's question
            top_k: Number of results to return

        Returns:
            List of retrieval results
        """
        # Generate query embedding
        query_embedding = self.embedder.encode([question])[0]

        # Search parameters
        search_params = {
            "metric_type": "COSINE",
            "params": {"ef": 64}  # HNSW search parameter
        }

        # Execute search
        results = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["text", "source"]
        )

        return results[0]

    def print_results(self, question: str, results):
        """Pretty print the retrieval results"""
        print("=" * 60)
        print(f"Question: {question}")
        print("=" * 60)

        if not results:
            print("No results found!")
            return

        for i, result in enumerate(results, 1):
            print(f"\n[Result {i}] Score: {result.score:.4f}")
            print(f"Source: {result.entity.get('source')}")
            print(f"Content: {result.entity.get('text')[:200]}...")
            print("-" * 60)

def main():
    """Main interactive loop"""
    print("=" * 60)
    print("RAG Document Retrieval System")
    print("=" * 60)
    print()

    # Initialize retriever
    try:
        retriever = RAGRetriever()
    except Exception as e:
        print(f"Error initializing retriever: {e}")
        sys.exit(1)

    # Interactive query loop
    print("\nEnter your questions (or 'quit' to exit):")
    print("-" * 60)

    while True:
        try:
            question = input("\nYour question: ").strip()

            if not question:
                continue

            if question.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break

            # Query the RAG system
            results = retriever.query(question)

            # Print results
            retriever.print_results(question, results)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
