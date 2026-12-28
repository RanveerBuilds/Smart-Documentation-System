from fastapi import FastAPI
from backend.routes.upload import router as upload_router
from backend.routes.query import router as query_router

app = FastAPI()

app.include_router(upload_router)
app.include_router(query_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to AI Documentation System",
        "status": "Project Started Successfully 🚀"
    }