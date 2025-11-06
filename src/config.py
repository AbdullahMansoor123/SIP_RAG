"""
Configuration settings for the AI Document Classification and RAG System.
"""

import os
from pathlib import Path

# Base paths - point to project root (parent of src/)
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_JSON = OUTPUT_DIR / "output.json"

# Ensure output directory exists
OUTPUT_DIR.mkdir(exist_ok=True)

# Model configurations
CLASSIFICATION_MODEL = "typeform/distilbert-base-uncased-mnli"  # Lightweight zero-shot classifier
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # SentenceTransformers model for embeddings
OLLAMA_MODEL = "llama3.2:1b"  # Local LLM for Q&A and extraction

# Classification settings
CLASSIFICATION_LABELS = ["Invoice", "Resume", "Utility Bill", "Other", "Unclassifiable"]
CLASSIFICATION_THRESHOLD = 0.5  # Minimum confidence to classify (otherwise "Unclassifiable")

# Semantic search settings
CHUNK_SIZE = 512  # Token chunk size for document splitting
CHUNK_OVERLAP = 50  # Overlap between chunks
TOP_K_RESULTS = 5  # Number of results to return from semantic search

# Q&A settings
QA_TOP_K = 3  # Number of chunks to retrieve for Q&A context
OLLAMA_BASE_URL = "http://localhost:11434"  # Default Ollama API URL

# Data extraction patterns
DATE_PATTERNS = [
    r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
    r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
    r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
]

EMAIL_PATTERN = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
PHONE_PATTERN = r'(\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}'
AMOUNT_PATTERN = r'\$?\d{1,3}(?:,\d{3})*(?:\.\d{2})?'

