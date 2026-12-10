
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Settings
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "insurance_policies"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Connect to Qdrant
client = QdrantClient(url=QDRANT_URL)

# Load the same embedding model used during ingestion
model = SentenceTransformer(MODEL_NAME)


def search_policies(question, top_k=5):
    """Find the most relevant policy chunks for a question."""

    print(f"\nQuestion: {question}")
    print("\nSearching insurance policies...\n")

    # Convert question into a vector
    question_vector = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    # Search Qdrant
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_vector,
        limit=top_k,
        with_payload=True
    ).points

    if not results:
        print("No matching policy information found.")
        return

    # Display results
    for rank, result in enumerate(results, start=1):
        payload = result.payload

        print(f"RESULT {rank}")
        print(f"Source: {payload['source']}")
        print(f"Chunk: {payload['chunk_number']}")
        print(f"Similarity score: {result.score:.4f}")
        print(f"Text: {payload['text'][:700]}")
        print("-" * 60)


if __name__ == "__main__":
    question = input("Enter your insurance question: ")
    search_policies(question)
