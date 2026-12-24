"""FastAPI application entrypoint.

Run from the repository root:
    uvicorn app.main:app --reload

Serves the REST API: chat (agents + tools), documents (RAG) and health.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.observability import setup_logging
from app.routes import chat, documents, health, purchase_orders

setup_logging()

app = FastAPI(
    title="AI Warehouse Inventory Assistant",
    description="Backend API for warehouse inventory management.",
    version="0.1.0",
)

# Lets the React app (another origin, e.g. localhost:5173) call the API.
# No cookies are used, so credentials stay off.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(documents.router)
app.include_router(purchase_orders.router)


@app.get("/")
def root() -> dict:
    """Basic index so hitting the server root is not a 404."""
    return {
        "service": "warehouse-assistant-api",
        "version": "0.1.0",
        "health": "/health",
        "chat": "POST /chat",
        "documents": "POST /documents",
        "docs": "/docs",
    }
