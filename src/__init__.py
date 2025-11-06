"""
Source code package for AI Document Classification and RAG System.
"""

__version__ = "1.0.0"

# Export main classes for convenience
from src.rag_system import DocumentRAGSystem
from src.document_processor import DocumentProcessor
from src.classifier import DocumentClassifier
from src.extractor import DataExtractor
from src.semantic_search import SemanticSearch
from src.qa_system import QASystem

__all__ = [
    "DocumentRAGSystem",
    "DocumentProcessor",
    "DocumentClassifier",
    "DataExtractor",
    "SemanticSearch",
    "QASystem",
]

