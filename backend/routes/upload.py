from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
import shutil

from backend.services.document_processor import extract_text_from_pdf
from backend.services.text_chunker import create_chunks
from backend.services.embedding_service import generate_embeddings
from backend.services.vector_store import create_vector_store

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    # Check PDF file
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Save uploaded PDF
    file_path = UPLOAD_DIR / file.filename

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract text from PDF
    document_data = extract_text_from_pdf(file_path)

    # Create text chunks
    chunks = create_chunks(document_data["pages"])

    # Generate embeddings
    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(texts)

    # Create vector store
    create_vector_store(embeddings, chunks)

    # Return response
    return {
        "message": "Document uploaded and processed successfully",
        "filename": file.filename,
        "total_pages": document_data["total_pages"],
        "total_chunks": len(chunks),
        "chunks": chunks
    }