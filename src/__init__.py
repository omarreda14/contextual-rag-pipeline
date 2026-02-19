"""
Contextual RAG Pipeline - A comprehensive retrieval-augmented generation system
implementing Anthropic's Contextual Retrieval approach for research papers.
"""

__version__ = "1.0.0"
__author__ = "Contextual RAG Team"

from .api.rag_api import app, rag_pipeline
from .core.chunker import ChunkerFactory, ChunkingConfig
from .core.qa_extractor import QAExtractorFactory, GroundTruthManager, QAPair
from .embeddings.contextual_embeddings import EmbedderFactory, EmbeddingConfig, EmbeddingManager
from .llm.llm_client import LLMManager, LLMConfig, LLMClientFactory
from .retrievers.baseline_retrievers import RetrieverFactory
from .retrievers.vector_store import VectorStoreFactory, VectorStoreConfig, VectorStoreManager
from .utils.pdf_processor import pdf_factory, ProcessedDocument, DocumentChunk
from .evaluation.benchmark import BenchmarkManager, BenchmarkRunner

__all__ = [
    # Main components
    "app",
    "rag_pipeline",
    
    # Core functionality
    "ChunkerFactory",
    "ChunkingConfig",
    "QAExtractorFactory",
    "GroundTruthManager",
    "QAPair",
    
    # Embeddings
    "EmbedderFactory",
    "EmbeddingConfig",
    "EmbeddingManager",
    
    # LLM
    "LLMManager",
    "LLMConfig",
    "LLMClientFactory",
    
    # Retrieval
    "RetrieverFactory",
    "VectorStoreFactory",
    "VectorStoreConfig",
    "VectorStoreManager",
    
    # Utilities
    "pdf_factory",
    "ProcessedDocument",
    "DocumentChunk",
    
    # Evaluation
    "BenchmarkManager",
    "BenchmarkRunner",
]
