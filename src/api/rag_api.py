"""
RESTful API for the Contextual RAG Pipeline.
Provides endpoints for querying documents with multiple retrieval methods.
"""

import logging
import time
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..core.chunker import ChunkerFactory, ChunkingConfig
from ..core.qa_extractor import GroundTruthManager, QAPair
from ..embeddings.contextual_embeddings import EmbedderFactory, EmbeddingConfig, EmbeddingManager
from ..llm.llm_client import LLMConfig, LLMManager
from ..retrievers.baseline_retrievers import RetrieverFactory
from ..retrievers.vector_store import VectorStoreFactory, VectorStoreConfig, VectorStoreManager
from ..utils.pdf_processor import pdf_factory, ProcessedDocument, DocumentChunk

logger = logging.getLogger(__name__)


# Pydantic models for API
class QueryRequest(BaseModel):
    q: str = Field(..., description="Query string")
    k: int = Field(default=10, description="Number of results to retrieve")
    retrieval_methods: List[str] = Field(
        default=["contextual", "bm25", "tfidf"],
        description="Retrieval methods to use"
    )
    use_reranking: bool = Field(default=True, description="Whether to use reranking")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Generated answer")
    sources: List[Dict] = Field(..., description="Retrieved sources with scores")
    latency: Dict[str, float] = Field(..., description="Latency information")
    retrieval_method: str = Field(..., description="Primary retrieval method used")


class DocumentInfo(BaseModel):
    title: str
    total_pages: int
    chunk_count: int
    processing_time: float


class IndexResponse(BaseModel):
    message: str
    document_info: DocumentInfo
    chunks_created: int
    embeddings_computed: int


class HealthResponse(BaseModel):
    status: str
    available_retrievers: List[str]
    llm_status: str


class RAGPipeline:
    """Main RAG pipeline implementation."""
    
    def __init__(self):
        self.processed_document: Optional[ProcessedDocument] = None
        self.chunks: List[DocumentChunk] = []
        self.embedding_manager: Optional[EmbeddingManager] = None
        self.vector_store_manager: Optional[VectorStoreManager] = None
        self.retrievers = {}
        self.llm_manager: Optional[LLMManager] = None
        self.is_initialized = False
    
    def initialize(self, llm_configs: List[LLMConfig]):
        """Initialize the RAG pipeline."""
        try:
            # Initialize LLM manager
            self.llm_manager = LLMManager(llm_configs)
            
            # Initialize embedding manager
            embedding_config = EmbeddingConfig()
            embedder = EmbedderFactory.create_embedder("contextual", embedding_config)
            self.embedding_manager = EmbeddingManager(embedder)
            
            # Initialize vector store
            vector_config = VectorStoreConfig()
            vector_store = VectorStoreFactory.create_vector_store(vector_config)
            self.vector_store_manager = VectorStoreManager(vector_store)
            
            self.is_initialized = True
            logger.info("RAG Pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {e}")
            raise
    
    def process_document(self, pdf_path: str, chunker_type: str = "semantic") -> Dict:
        """Process a PDF document and create chunks."""
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        start_time = time.time()
        
        # Process PDF
        self.processed_document = pdf_factory.process_with_fallback(pdf_path)
        
        # Create chunks
        chunking_config = ChunkingConfig()
        chunker = ChunkerFactory.create_chunker(chunker_type, chunking_config)
        self.chunks = chunker.chunk(self.processed_document)
        
        # Compute embeddings
        embeddings = self.embedding_manager.embedder.embed_chunks(self.chunks, self.processed_document)
        
        # Index in vector store
        self.vector_store_manager.index_chunks(self.chunks, embeddings)
        
        # Initialize baseline retrievers
        self._initialize_baseline_retrievers()
        
        processing_time = time.time() - start_time
        
        return {
            "title": self.processed_document.title,
            "total_pages": len(self.processed_document.pages),
            "chunk_count": len(self.chunks),
            "processing_time": processing_time
        }
    
    def _initialize_baseline_retrievers(self):
        """Initialize baseline retrievers."""
        # BM25 retriever
        bm25_retriever = RetrieverFactory.create_retriever("bm25")
        bm25_retriever.index(self.chunks)
        self.retrievers["bm25"] = bm25_retriever
        
        # TF-IDF retriever
        tfidf_retriever = RetrieverFactory.create_retriever("tfidf")
        tfidf_retriever.index(self.chunks)
        self.retrievers["tfidf"] = tfidf_retriever
        
        logger.info("Baseline retrievers initialized")
    
    def query(self, query: str, k: int = 10, retrieval_methods: List[str] = None) -> Dict:
        """Process a query and return results."""
        if not self.is_initialized or not self.chunks:
            raise RuntimeError("Pipeline not ready. Process a document first.")
        
        if retrieval_methods is None:
            retrieval_methods = ["contextual", "bm25", "tfidf"]
        
        start_time = time.time()
        latencies = {}
        all_results = {}
        
        # Contextual embedding retrieval
        if "contextual" in retrieval_methods:
            context_start = time.time()
            query_embedding = self.embedding_manager.embedder.embed_single(query)
            contextual_results = self.vector_store_manager.search_similar(query_embedding, k)
            latencies["contextual"] = time.time() - context_start
            
            all_results["contextual"] = [
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "page": chunk.page_number,
                    "score": score,
                    "method": "contextual"
                }
                for chunk, score in contextual_results
            ]
        
        # BM25 retrieval
        if "bm25" in retrieval_methods:
            bm25_start = time.time()
            bm25_results = self.retrievers["bm25"].retrieve(query, k)
            latencies["bm25"] = time.time() - bm25_start
            
            all_results["bm25"] = [
                {
                    "chunk_id": result.chunk_id,
                    "text": result.chunk.text,
                    "page": result.chunk.page_number,
                    "score": result.score,
                    "method": "bm25"
                }
                for result in bm25_results
            ]
        
        # TF-IDF retrieval
        if "tfidf" in retrieval_methods:
            tfidf_start = time.time()
            tfidf_results = self.retrievers["tfidf"].retrieve(query, k)
            latencies["tfidf"] = time.time() - tfidf_start
            
            all_results["tfidf"] = [
                {
                    "chunk_id": result.chunk_id,
                    "text": result.chunk.text,
                    "page": result.chunk.page_number,
                    "score": result.score,
                    "method": "tfidf"
                }
                for result in tfidf_results
            ]
        
        # Select best results (simple strategy: use contextual if available, otherwise first available)
        primary_method = "contextual" if "contextual" in all_results else list(all_results.keys())[0]
        best_results = all_results[primary_method]
        
        # Generate answer using LLM
        answer_start = time.time()
        context = "\n\n".join([result["text"] for result in best_results[:5]])
        answer = self._generate_answer(query, context)
        latencies["answer_generation"] = time.time() - answer_start
        
        total_latency = time.time() - start_time
        latencies["total"] = total_latency
        
        return {
            "answer": answer,
            "sources": best_results,
            "latency": latencies,
            "retrieval_method": primary_method,
            "all_results": all_results
        }
    
    def _generate_answer(self, query: str, context: str) -> str:
        """Generate answer using LLM."""
        system_prompt = """
        You are a helpful AI assistant that answers questions based on the provided context.
        Use only the information from the context to answer the question.
        If the context doesn't contain enough information to answer the question, say so.
        Provide clear, concise answers with citations to the source material when possible.
        """
        
        prompt = f"""
        Context:
        {context}
        
        Question: {query}
        
        Answer:
        """
        
        return self.llm_manager.generate_response(prompt, system_prompt)
    
    def get_health_status(self) -> Dict:
        """Get health status of the pipeline."""
        retrievers = []
        if hasattr(self, 'retrievers'):
            retrievers = list(self.retrievers.keys())
        
        llm_status = "not_initialized"
        if self.llm_manager:
            llm_status = "available" if self.llm_manager.get_available_clients() else "unavailable"
        
        return {
            "status": "ready" if self.is_initialized and self.chunks else "not_ready",
            "available_retrievers": retrievers,
            "llm_status": llm_status,
            "chunks_loaded": len(self.chunks) if self.chunks else 0
        }


# Global pipeline instance
rag_pipeline = RAGPipeline()

# FastAPI app
app = FastAPI(
    title="Contextual RAG Pipeline API",
    description="A Contextual Retrieval-Augmented Generation pipeline for research papers",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Initialize the RAG pipeline on startup."""
    # Default LLM configurations - should be loaded from environment/config
    llm_configs = [
        LLMConfig(
            provider="openai",
            model_name="gpt-3.5-turbo",
            api_key=None  # Should be set from environment
        )
    ]
    
    try:
        rag_pipeline.initialize(llm_configs)
        logger.info("RAG Pipeline API started successfully")
    except Exception as e:
        logger.error(f"Failed to start RAG Pipeline: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    status = rag_pipeline.get_health_status()
    return HealthResponse(**status)


@app.post("/index", response_model=IndexResponse)
async def index_document(pdf_path: str, chunker_type: str = "semantic"):
    """Index a PDF document."""
    try:
        result = rag_pipeline.process_document(pdf_path, chunker_type)
        
        return IndexResponse(
            message="Document indexed successfully",
            document_info=DocumentInfo(
                title=result["title"],
                total_pages=result["total_pages"],
                chunk_count=result["chunk_count"],
                processing_time=result["processing_time"]
            ),
            chunks_created=result["chunk_count"],
            embeddings_computed=result["chunk_count"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """Query the indexed document."""
    try:
        result = rag_pipeline.query(
            query=request.q,
            k=request.k,
            retrieval_methods=request.retrieval_methods
        )
        
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get pipeline statistics."""
    if not rag_pipeline.processed_document:
        return {"message": "No document processed"}
    
    return {
        "document_title": rag_pipeline.processed_document.title,
        "total_chunks": len(rag_pipeline.chunks),
        "available_retrievers": list(rag_pipeline.retrievers.keys()),
        "llm_clients": rag_pipeline.llm_manager.get_available_clients() if rag_pipeline.llm_manager else []
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
