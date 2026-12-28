from fastapi import APIRouter
from pydantic import BaseModel

from backend.services.retrieval_service import search_similar_chunks
from backend.services.llm_service import generate_answer

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3


@router.post("/query")
async def query_document(request: QueryRequest):

    # Step 1: Search relevant chunks from FAISS
    results = search_similar_chunks(
        request.query,
        request.top_k
    )

    # If no relevant chunks are found
    if not results:
        return {
            "query": request.query,
            "answer": "No relevant information found in the uploaded document.",
            "sources": []
        }

    # Step 2: Prepare document context
    context_parts = []

    for result in results:
        context_parts.append(
            f"Page {result.get('page_number', 'Unknown')}:\n"
            f"{result.get('text', '')}"
        )

    context = "\n\n".join(context_parts)

    # Step 3: Generate AI answer
    answer = generate_answer(
        request.query,
        context
    )

    # Step 4: Return final response
    return {
        "query": request.query,
        "answer": answer,
        "sources": results
    }