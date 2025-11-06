"""
Question-Answering system using LangChain RAG chains.
"""

from typing import List, Tuple, Optional
from langchain_classic.chains import RetrievalQA # type: ignore[import-untyped]
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from src import config
from src.semantic_search import SemanticSearch


class QASystem:
    """RAG-based Q&A system using LangChain RetrievalQA chain."""
    
    def __init__(self, semantic_search: SemanticSearch):
        """
        Initialize the Q&A system.
        
        Args:
            semantic_search: Initialized SemanticSearch instance
        """
        self.semantic_search = semantic_search
        
        # Initialize Ollama LLM
        self.llm = Ollama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0.3
        )
        
        # Create custom prompt template
        self.prompt_template = PromptTemplate(
            template="""You are a helpful assistant that answers questions based on the provided document context.

Context from documents:
{context}

Question: {question}

Answer the question based only on the context provided above. If the answer cannot be found in the context, say "I don't have enough information to answer this question."

Answer:""",
            input_variables=["context", "question"]
        )
        
        # Initialize RetrievalQA chain
        self.qa_chain = None
        self._initialize_chain()
    
    def _initialize_chain(self):
        """Initialize the RetrievalQA chain."""
        try:
            retriever = self.semantic_search.as_retriever(
                search_kwargs={"k": config.QA_TOP_K}
            )
            
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",  # Use "stuff" for simple Q&A
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": self.prompt_template}
            )
        except Exception as e:
            print(f"Warning: Could not initialize Q&A chain: {e}")
            print("Falling back to manual Q&A implementation")
            self.qa_chain = None
    
    def answer(self, question: str) -> str:
        """
        Answer a question using RAG pipeline.
        
        Args:
            question: User's question
            
        Returns:
            Answer string
        """
        # Try using LangChain chain first
        if self.qa_chain:
            try:
                result = self.qa_chain({"query": question})
                answer = result.get("result", "")
                
                # Optionally include source information
                source_docs = result.get("source_documents", [])
                if source_docs:
                    sources = [doc.metadata.get("filename", doc.metadata.get("source", "unknown")) 
                              for doc in source_docs[:2]]
                    if sources:
                        answer += f"\n\n(Sources: {', '.join(set(sources))})"
                
                return answer
            except Exception as e:
                print(f"Error using LangChain chain: {e}")
                # Fallback to manual implementation
                return self._manual_answer(question)
        else:
            # Fallback to manual implementation
            return self._manual_answer(question)
    
    def _manual_answer(self, question: str) -> str:
        """
        Manual Q&A implementation (fallback).
        
        Args:
            question: User's question
            
        Returns:
            Answer string
        """
        # Retrieve relevant chunks
        results = self.semantic_search.search(question, top_k=config.QA_TOP_K)
        
        if not results:
            return "I couldn't find any relevant information to answer your question."
        
        # Build context from retrieved chunks
        context_parts = []
        for filename, score, chunk_text in results:
            context_parts.append(f"[From {filename}]: {chunk_text[:200]}...")
        
        context = "\n\n".join(context_parts)
        
        # Build prompt for LLM
        prompt = f"""You are a helpful assistant that answers questions based on the provided document context.

Context from documents:
{context}

Question: {question}

Answer the question based only on the context provided above. If the answer cannot be found in the context, say "I don't have enough information to answer this question."

Answer:"""
        
        try:
            response = self.llm(prompt)
            return response.strip()
        except Exception as e:
            return f"Error generating answer: {e}"
