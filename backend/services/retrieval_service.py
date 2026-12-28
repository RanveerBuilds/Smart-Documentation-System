import numpy as np

from backend.services.embedding_service import generate_embeddings
from backend.services.vector_store import load_vector_store, load_chunks


def search_similar_chunks(query: str, top_k: int = 3):
    """
    Search the FAISS vector store and return
    the most relevant document chunks.
    """

    # Load existing FAISS index
    index = load_vector_store()

    if index is None:
        return []

    # Load original document chunks
    chunks = load_chunks()

    if not chunks:
        return []

    # Convert user query into embedding
    query_embedding = generate_embeddings([query])

    # Convert embedding to numpy array
    query_embedding = np.array(query_embedding).astype("float32")

    # Search FAISS
    distances, indices = index.search(query_embedding, top_k)

    results = []

    for distance, index_id in zip(distances[0], indices[0]):

        # Ignore invalid FAISS index
        if index_id < 0 or index_id >= len(chunks):
            continue

        chunk = chunks[int(index_id)]

        results.append({
            "index": int(index_id),
            "distance": float(distance),
            "page_number": chunk.get("page_number"),
            "text": chunk.get("text", "")
        })

    return results