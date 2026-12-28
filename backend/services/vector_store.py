from pathlib import Path
import json
import faiss
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]

VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"
INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
CHUNKS_PATH = VECTOR_STORE_DIR / "chunks.json"

VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)


def create_vector_store(embeddings, chunks):

    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))

    with CHUNKS_PATH.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print("Vector store created successfully")

    return index


def load_vector_store():

    if not INDEX_PATH.exists():
        return None

    return faiss.read_index(str(INDEX_PATH))


def load_chunks():

    if not CHUNKS_PATH.exists():
        return []

    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)