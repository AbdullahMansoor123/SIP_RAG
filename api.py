"""
FastAPI application for AI Document Classification and RAG System.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn
from src import config
from src.rag_system import DocumentRAGSystem

# Initialize FastAPI app
app = FastAPI(
    title="Document RAG System API",
    description="AI-powered document classification, extraction, and Q&A system",
    version="1.0.0"
)

# Global system instance
rag_system = None


# Request/Response Models
class ProcessResponse(BaseModel):
    """Response model for process endpoint."""
    status: str = Field(..., example="success", description="Processing status")
    message: str = Field(..., example="Documents processed successfully", description="Status message")
    documents_processed: int = Field(..., example=5, description="Number of documents processed")
    output_file: str = Field(..., example="output/output.json", description="Path to output JSON file")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "message": "Documents processed successfully",
                "documents_processed": 5,
                "output_file": "output/output.json"
            }
        }


class SearchRequest(BaseModel):
    """Request model for search endpoint."""
    query: str = Field(..., description="Search query text", example="invoice total amount")
    top_k: Optional[int] = Field(None, description="Number of results to return", example=5)
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "invoice total amount",
                "top_k": 5
            }
        }


class SearchResult(BaseModel):
    """Single search result."""
    filename: str = Field(..., example="invoice_001.pdf", description="Document filename")
    similarity_score: float = Field(..., example=0.85, description="Similarity score (0-1)")
    chunk_text: str = Field(..., example="Invoice #12345\nTotal Amount: $1,234.56\n...", description="Relevant text chunk")
    
    class Config:
        json_schema_extra = {
            "example": {
                "filename": "invoice_001.pdf",
                "similarity_score": 0.85,
                "chunk_text": "Invoice #12345\nTotal Amount: $1,234.56\nDate: 2024-01-15"
            }
        }


class SearchResponse(BaseModel):
    """Response model for search endpoint."""
    query: str = Field(..., example="invoice total amount", description="Original search query")
    results: List[SearchResult] = Field(..., description="List of search results")
    total_results: int = Field(..., example=3, description="Total number of results")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "invoice total amount",
                "results": [
                    {
                        "filename": "invoice_001.pdf",
                        "similarity_score": 0.85,
                        "chunk_text": "Invoice #12345\nTotal Amount: $1,234.56"
                    },
                    {
                        "filename": "invoice_002.pdf",
                        "similarity_score": 0.72,
                        "chunk_text": "Invoice #67890\nTotal: $987.65"
                    }
                ],
                "total_results": 2
            }
        }


class QARequest(BaseModel):
    """Request model for Q&A endpoint."""
    question: str = Field(..., description="Question to ask about the documents", example="What is the total amount on the invoice?")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is the total amount on the invoice?"
            }
        }


class QAResponse(BaseModel):
    """Response model for Q&A endpoint."""
    question: str = Field(..., example="What is the total amount on the invoice?", description="Original question")
    answer: str = Field(..., example="The total amount on the invoice is $1,234.56.", description="Answer from the RAG system")
    sources: Optional[List[str]] = Field(None, example=["invoice_001.pdf"], description="Source documents used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is the total amount on the invoice?",
                "answer": "The total amount on the invoice is $1,234.56.",
                "sources": ["invoice_001.pdf", "invoice_002.pdf"]
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., example="healthy", description="System health status")
    system_initialized: bool = Field(..., example=True, description="Whether the system is initialized")
    documents_loaded: int = Field(..., example=5, description="Number of documents loaded")
    index_built: bool = Field(..., example=True, description="Whether the search index is built")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "system_initialized": True,
                "documents_loaded": 5,
                "index_built": True
            }
        }


def get_rag_system():
    """Get or initialize the RAG system."""
    global rag_system
    if rag_system is None:
        rag_system = DocumentRAGSystem()
    return rag_system


# API Endpoints
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Document RAG System API",
        "version": "1.0.0",
        "endpoints": {
            "process": "/api/process",
            "search": "/api/search",
            "qa": "/api/qa",
            "health": "/api/health",
            "docs": "/docs"
        }
    }


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check system health and status."""
    system = get_rag_system()
    return HealthResponse(
        status="healthy",
        system_initialized=rag_system is not None,
        documents_loaded=len(system.documents) if system else 0,
        index_built=system.semantic_search.vectorstore is not None if system else False
    )


@app.post("/api/process", response_model=ProcessResponse, tags=["Documents"])
async def process_documents(background_tasks: BackgroundTasks):
    """
    Process all documents in the data directory.
    
    This endpoint:
    - Extracts text from PDFs
    - Classifies documents
    - Extracts structured data
    - Builds semantic search index
    - Initializes Q&A system
    
    **Example Response:**
    ```json
    {
        "status": "success",
        "message": "Documents processed successfully",
        "documents_processed": 5,
        "output_file": "output/output.json"
    }
    ```
    """
    try:
        system = get_rag_system()
        
        # Process documents
        system.process_documents()
        
        # Return response
        return ProcessResponse(
            status="success",
            message="Documents processed successfully",
            documents_processed=len(system.documents),
            output_file=str(config.OUTPUT_JSON)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing documents: {str(e)}")


@app.post("/api/search", response_model=SearchResponse, tags=["Search"])
async def search_documents(request: SearchRequest):
    """
    Perform semantic search on documents.
    
    **Example Request:**
    ```json
    {
        "query": "invoice total amount",
        "top_k": 5
    }
    ```
    
    **Example Response:**
    ```json
    {
        "query": "invoice total amount",
        "results": [
            {
                "filename": "invoice_001.pdf",
                "similarity_score": 0.85,
                "chunk_text": "Invoice #12345\\nTotal Amount: $1,234.56"
            }
        ],
        "total_results": 1
    }
    ```
    
    Args:
        request: Search request with query and optional top_k
        
    Returns:
        Search results with similarity scores
    """
    try:
        system = get_rag_system()
        
        # Check if index is built
        if not system.semantic_search.vectorstore:
            raise HTTPException(
                status_code=400,
                detail="Index not built. Please call /api/process first."
            )
        
        # Perform search
        top_k = request.top_k or config.TOP_K_RESULTS
        results = system.semantic_search.search(request.query, top_k=top_k)
        
        # Format results
        search_results = [
            SearchResult(
                filename=filename,
                similarity_score=score,
                chunk_text=chunk[:500]  # Limit chunk text length
            )
            for filename, score, chunk in results
        ]
        
        return SearchResponse(
            query=request.query,
            results=search_results,
            total_results=len(search_results)
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error performing search: {str(e)}")


@app.post("/api/qa", response_model=QAResponse, tags=["Q&A"])
async def answer_question(request: QARequest):
    """
    Answer a question using RAG (Retrieval-Augmented Generation).
    
    **Example Request:**
    ```json
    {
        "question": "What is the total amount on the invoice?"
    }
    ```
    
    **Example Response:**
    ```json
    {
        "question": "What is the total amount on the invoice?",
        "answer": "The total amount on the invoice is $1,234.56.",
        "sources": ["invoice_001.pdf"]
    }
    ```
    
    Args:
        request: Q&A request with question
        
    Returns:
        Answer with optional source citations
    """
    try:
        system = get_rag_system()
        
        # Check if Q&A system is initialized
        if not system.qa_system:
            raise HTTPException(
                status_code=400,
                detail="Q&A system not initialized. Please call /api/process first."
            )
        
        # Get answer
        answer = system.qa_system.answer(request.question)
        
        # Extract sources if available (from LangChain response)
        sources = None
        if hasattr(system.qa_system, 'qa_chain') and system.qa_system.qa_chain:
            try:
                result = system.qa_system.qa_chain({"query": request.question})
                source_docs = result.get("source_documents", [])
                if source_docs:
                    sources = [
                        doc.metadata.get("filename", doc.metadata.get("source", "unknown"))
                        for doc in source_docs[:3]
                    ]
            except Exception:
                pass
        
        return QAResponse(
            question=request.question,
            answer=answer,
            sources=sources
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error answering question: {str(e)}")


@app.get("/api/documents", tags=["Documents"])
async def list_documents():
    """
    List all processed documents with their classifications.
    
    **Example Response:**
    ```json
    {
        "total_documents": 3,
        "documents": [
            {
                "filename": "invoice_001.pdf",
                "class": "Invoice",
                "text_length": 1234,
                "has_extracted_data": true
            },
            {
                "filename": "resume_001.pdf",
                "class": "Resume",
                "text_length": 5678,
                "has_extracted_data": true
            }
        ]
    }
    ```
    """
    try:
        system = get_rag_system()
        
        if not system.documents:
            return {
                "message": "No documents processed yet. Call /api/process first.",
                "documents": []
            }
        
        documents_info = []
        for filename, text in system.documents.items():
            doc_class = system.classifications.get(filename, "Unknown")
            doc_info = {
                "filename": filename,
                "class": doc_class,
                "text_length": len(text),
                "has_extracted_data": filename in system.extracted_data
            }
            documents_info.append(doc_info)
        
        return {
            "total_documents": len(documents_info),
            "documents": documents_info
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing documents: {str(e)}")


@app.get("/api/documents/{filename}", tags=["Documents"])
async def get_document(filename: str):
    """
    Get details of a specific document.
    
    **Example Response:**
    ```json
    {
        "filename": "invoice_001.pdf",
        "class": "Invoice",
        "extracted_data": {
            "class": "Invoice",
            "invoice_number": "INV-001",
            "date": "2024-01-15",
            "company": "Acme Corp",
            "total_amount": 1234.56
        },
        "text_preview": "Invoice #INV-001\\nDate: 2024-01-15\\nCompany: Acme Corp\\n..."
    }
    ```
    
    Args:
        filename: Name of the document file
    """
    try:
        system = get_rag_system()
        
        if filename not in system.documents:
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found")
        
        return {
            "filename": filename,
            "class": system.classifications.get(filename, "Unknown"),
            "extracted_data": system.extracted_data.get(filename, {}),
            "text_preview": system.documents[filename][:500] + "..." if len(system.documents[filename]) > 500 else system.documents[filename]
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving document: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

