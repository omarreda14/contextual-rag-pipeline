"""
Contextual Embedding System implementing Anthropic's Contextual Retrieval approach.
Enhances document chunks with contextual information before embedding.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from ..utils.pdf_processor import DocumentChunk, ProcessedDocument

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """Configuration for embedding models."""
    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 32
    max_length: int = 512
    device: str = "auto"  # auto, cpu, cuda
    normalize_embeddings: bool = True
    context_window_size: int = 2000  # Characters for context


class BaseEmbedder(ABC):
    """Abstract base class for embedders."""
    
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        pass
    
    @abstractmethod
    def embed_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        pass


class SentenceTransformerEmbedder(BaseEmbedder):
    """Sentence Transformer based embedder."""
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.model = self._load_model()
    
    def _load_model(self) -> SentenceTransformer:
        """Load the sentence transformer model."""
        device = self._get_device()
        logger.info(f"Loading model {self.config.model_name} on {device}")
        
        model = SentenceTransformer(
            self.config.model_name,
            device=device
        )
        
        # Configure model parameters
        model.max_seq_length = self.config.max_length
        
        return model
    
    def _get_device(self) -> str:
        """Determine the best device for computation."""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return self.config.device
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        if not texts:
            return np.array([])
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            show_progress_bar=len(texts) > 100
        )
        
        return embeddings
    
    def embed_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        return self.embed([text])[0]


class ContextualEmbedder(BaseEmbedder):
    """
    Contextual Embedder implementing Anthropic's Contextual Retrieval approach.
    Enhances chunks with surrounding context before embedding.
    """
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.base_embedder = SentenceTransformerEmbedder(config)
        self.context_template = """
        Document Title: {title}
        Section Context: {context}
        Chunk Content: {chunk}
        
        This chunk is part of a research paper. Consider the surrounding context 
        when understanding its meaning and importance.
        """
    
    def embed(self, texts: List[str], contexts: Optional[List[str]] = None, 
              titles: Optional[List[str]] = None) -> np.ndarray:
        """Generate contextual embeddings."""
        if not texts:
            return np.array([])
        
        # Enhance texts with context
        enhanced_texts = []
        
        for i, text in enumerate(texts):
            context = contexts[i] if contexts and i < len(contexts) else ""
            title = titles[i] if titles and i < len(titles) else ""
            
            enhanced_text = self.context_template.format(
                title=title,
                context=context,
                chunk=text
            ).strip()
            
            enhanced_texts.append(enhanced_text)
        
        return self.base_embedder.embed(enhanced_texts)
    
    def embed_single(self, text: str, context: str = "", title: str = "") -> np.ndarray:
        """Generate contextual embedding for a single text."""
        enhanced_text = self.context_template.format(
            title=title,
            context=context,
            chunk=text
        ).strip()
        
        return self.base_embedder.embed_single(enhanced_text)
    
    def embed_chunks(self, chunks: List[DocumentChunk], document: ProcessedDocument) -> np.ndarray:
        """Generate contextual embeddings for document chunks."""
        texts = [chunk.text for chunk in chunks]
        contexts = [self._get_context_for_chunk(chunk, document) for chunk in chunks]
        titles = [document.title] * len(chunks)
        
        return self.embed(texts, contexts, titles)
    
    def _get_context_for_chunk(self, chunk: DocumentChunk, document: ProcessedDocument) -> str:
        """Get surrounding context for a chunk."""
        chunk_text = chunk.text
        full_text = document.full_text
        
        # Find the chunk in the full text
        chunk_start = full_text.find(chunk_text)
        if chunk_start == -1:
            return ""
        
        # Extract context window
        context_start = max(0, chunk_start - self.config.context_window_size // 2)
        context_end = min(len(full_text), chunk_start + len(chunk_text) + self.config.context_window_size // 2)
        
        context = full_text[context_start:context_end]
        
        # Add page information
        page_context = f"Page {chunk.page_number} of {document.title}. "
        
        return page_context + context


class HierarchicalEmbedder(BaseEmbedder):
    """
    Hierarchical embedder that combines sentence-level and document-level embeddings.
    """
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.sentence_embedder = SentenceTransformerEmbedder(config)
        self.document_embedder = SentenceTransformerEmbedder(config)
        self.weights = {"sentence": 0.7, "document": 0.3}
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate hierarchical embeddings."""
        if not texts:
            return np.array([])
        
        # Get sentence-level embeddings
        sentence_embeddings = self.sentence_embedder.embed(texts)
        
        # Get document-level embeddings (treating each text as a whole document)
        document_embeddings = self.document_embedder.embed(texts)
        
        # Combine embeddings
        combined_embeddings = (
            self.weights["sentence"] * sentence_embeddings +
            self.weights["document"] * document_embeddings
        )
        
        # Normalize final embeddings
        norms = np.linalg.norm(combined_embeddings, axis=1, keepdims=True)
        combined_embeddings = combined_embeddings / (norms + 1e-8)
        
        return combined_embeddings
    
    def embed_single(self, text: str) -> np.ndarray:
        """Generate hierarchical embedding for a single text."""
        return self.embed([text])[0]


class EmbeddingManager:
    """Manager for handling embeddings and vector operations."""
    
    def __init__(self, embedder: BaseEmbedder):
        self.embedder = embedder
    
    def compute_similarity(self, query_embedding: np.ndarray, 
                         document_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and documents."""
        # Normalize embeddings
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        doc_norms = document_embeddings / (np.linalg.norm(document_embeddings, axis=1, keepdims=True) + 1e-8)
        
        # Compute cosine similarity
        similarities = np.dot(doc_norms, query_norm)
        
        return similarities
    
    def find_most_similar(self, query_embedding: np.ndarray,
                         document_embeddings: np.ndarray,
                         top_k: int = 10) -> List[Tuple[int, float]]:
        """Find most similar documents to query."""
        similarities = self.compute_similarity(query_embedding, document_embeddings)
        
        # Get top-k indices and scores
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_scores = similarities[top_indices]
        
        return list(zip(top_indices, top_scores))
    
    def batch_embed(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Batch embed texts with progress tracking."""
        if batch_size is None:
            batch_size = self.embedder.config.batch_size if hasattr(self.embedder, 'config') else 32
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.embedder.embed(batch_texts)
            all_embeddings.append(batch_embeddings)
            
            if i % (batch_size * 10) == 0:
                logger.info(f"Processed {i}/{len(texts)} texts")
        
        return np.vstack(all_embeddings) if all_embeddings else np.array([])


class EmbedderFactory:
    """Factory for creating embedders."""
    
    @staticmethod
    def create_embedder(embedder_type: str, config: EmbeddingConfig) -> BaseEmbedder:
        """Create an embedder of the specified type."""
        embedders = {
            "sentence_transformer": SentenceTransformerEmbedder,
            "contextual": ContextualEmbedder,
            "hierarchical": HierarchicalEmbedder
        }
        
        if embedder_type not in embedders:
            raise ValueError(f"Unknown embedder type: {embedder_type}")
        
        return embedders[embedder_type](config)
