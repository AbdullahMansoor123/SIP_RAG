"""
Semantic search using LangChain FAISS vector store.
"""

from pathlib import Path
from typing import List, Tuple, Optional
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from src import config


class SemanticSearch:
    """Semantic search system using LangChain FAISS vector store."""
    
    def __init__(self):
        """Initialize the semantic search system."""
        print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL
        )
        self.vectorstore: Optional[FAISS] = None
        
    def build_index_from_documents(self, documents: List[Document]):
        """
        Build FAISS index from LangChain Document objects.
        
        Args:
            documents: List of Document objects with text and metadata
        """
        print("Building semantic search index with LangChain...")
        
        if not documents:
            print("No documents provided")
            return
        
        try:
            # Create vector store from documents
            self.vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            
            print(f"Index built with {self.vectorstore.index.ntotal} vectors")
        
        except Exception as e:
            print(f"Error building index: {e}")
            self.vectorstore = None
    
    def build_index(self, documents: dict[str, str]):
        """
        Build FAISS index from dictionary of documents (backward compatibility).
        
        Args:
            documents: Dictionary mapping filename to text content
        """
        # Convert dict to Document objects
        doc_list = []
        for filename, text in documents.items():
            doc = Document(
                page_content=text,
                metadata={"source": filename, "filename": filename}
            )
            doc_list.append(doc)
        
        self.build_index_from_documents(doc_list)
    
    def search(self, query: str, top_k: int = None) -> List[Tuple[str, float, str]]:
        """
        Search for similar document chunks.
        
        Args:
            query: Search query text
            top_k: Number of results to return (defaults to config.TOP_K_RESULTS)
            
        Returns:
            List of tuples: (filename, similarity_score, chunk_text)
        """
        if self.vectorstore is None:
            print("Index not built. Call build_index() first.")
            return []
        
        if top_k is None:
            top_k = config.TOP_K_RESULTS
        
        try:
            # Use LangChain's similarity search with score
            results = self.vectorstore.similarity_search_with_score(
                query=query,
                k=top_k
            )
            
            formatted_results = []
            for doc, score in results:
                # Extract filename from metadata
                filename = doc.metadata.get("filename") or doc.metadata.get("source", "unknown")
                if isinstance(filename, Path):
                    filename = filename.name
                
                # Convert distance to similarity (lower distance = higher similarity)
                # FAISS returns L2 distance, convert to similarity score
                similarity = 1 / (1 + score)  # Simple conversion
                
                formatted_results.append((
                    filename,
                    float(similarity),
                    doc.page_content
                ))
            
            return formatted_results
        
        except Exception as e:
            print(f"Error during search: {e}")
            return []
    
    def save_index(self, index_path: Path):
        """Save FAISS index to disk."""
        if self.vectorstore:
            try:
                self.vectorstore.save_local(str(index_path))
                print(f"Index saved to {index_path}")
            except Exception as e:
                print(f"Error saving index: {e}")
    
    def load_index(self, index_path: Path):
        """Load FAISS index from disk."""
        try:
            if index_path.exists():
                self.vectorstore = FAISS.load_local(
                    str(index_path),
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print(f"Index loaded from {index_path}")
            else:
                print(f"Index file not found: {index_path}")
        except Exception as e:
            print(f"Error loading index: {e}")
    
    def as_retriever(self, **kwargs):
        """
        Get LangChain retriever interface.
        
        Args:
            **kwargs: Additional arguments for retriever (e.g., search_kwargs)
            
        Returns:
            LangChain retriever object
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call build_index() first.")
        
        default_kwargs = {
            "search_kwargs": {"k": config.TOP_K_RESULTS}
        }
        default_kwargs.update(kwargs)
        
        return self.vectorstore.as_retriever(**default_kwargs)
