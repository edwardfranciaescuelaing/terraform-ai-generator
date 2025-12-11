from fastapi import FastAPI
from langserve import add_routes
from app.rag_pipeline import load_rag_chain

app = FastAPI(
    title="Terraform AI Generator",
    description="API para generación de código Terraform con RAG + LLM",
    version="1.0.0"
)

chain = load_rag_chain()
add_routes(app, chain, path="/terraform")

# Ejecutar:
# python -m uvicorn api.server:app --reload --port 8000
