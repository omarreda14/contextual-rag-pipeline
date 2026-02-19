"""
Document chunking strategies for RAG pipeline.
Implements multiple chunking approaches including semantic and fixed-size strategies.
"""

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import nltk
import spacy
from sentence_transformers import SentenceTransformer
import tiktoken

from ..utils.pdf_processor import DocumentChunk, ProcessedDocument

logger = logging.getLogger(__name__)


@dataclass
class ChunkingConfig:
    """Configuration for chunking strategies."""
    chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 50
    max_chunk_size: int = 2048
    semantic_threshold: float = 0.3
    respect_sentence_boundaries: bool = True


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""
    
    def __init__(self, config: ChunkingConfig):
        self.config = config
    
    @abstractmethod
    def chunk(self, document: ProcessedDocument) -> List[DocumentChunk]:
        """Chunk a processed document into smaller pieces."""
        pass


class FixedSizeChunker(BaseChunker):
    """Fixed-size chunker with overlap support."""
    
    def __init__(self, config: ChunkingConfig):
        super().__init__(config)
        # Initialize tokenizer for accurate token counting
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            logger.warning("Failed to load tiktoken, using character count")
            self.tokenizer = None
    
    def chunk(self, document: ProcessedDocument) -> List[DocumentChunk]:
        """Chunk document using fixed-size windows with overlap."""
        chunks = []
        text = document.full_text
        
        if self.tokenizer:
            # Use token-based chunking
            tokens = self.tokenizer.encode(text)
            chunk_tokens = []
            
            for i in range(0, len(tokens), self.config.chunk_size - self.config.chunk_overlap):
                chunk_tokens_slice = tokens[i:i + self.config.chunk_size]
                if len(chunk_tokens_slice) < self.config.min_chunk_size:
                    continue
                
                chunk_text = self.tokenizer.decode(chunk_tokens_slice)
                
                # Find span positions
                span_start = i
                span_end = i + len(chunk_tokens_slice)
                
                chunk = DocumentChunk(
                    text=chunk_text,
                    page_number=self._find_page_number(document, chunk_text),
                    chunk_id=f"fixed_{len(chunks)}",
                    span_start=span_start,
                    span_end=span_end,
                    metadata={
                        "chunking_method": "fixed_size",
                        "token_count": len(chunk_tokens_slice),
                        "char_count": len(chunk_text)
                    }
                )
                chunks.append(chunk)
        else:
            # Fallback to character-based chunking
            for i in range(0, len(text), self.config.chunk_size - self.config.chunk_overlap):
                chunk_text = text[i:i + self.config.chunk_size]
                if len(chunk_text) < self.config.min_chunk_size:
                    continue
                
                chunk = DocumentChunk(
                    text=chunk_text,
                    page_number=self._find_page_number(document, chunk_text),
                    chunk_id=f"fixed_{len(chunks)}",
                    span_start=i,
                    span_end=i + len(chunk_text),
                    metadata={
                        "chunking_method": "fixed_size",
                        "char_count": len(chunk_text)
                    }
                )
                chunks.append(chunk)
        
        return chunks
    
    def _find_page_number(self, document: ProcessedDocument, chunk_text: str) -> int:
        """Find the most likely page number for a chunk."""
        # Simple heuristic: find which page contains most of the chunk text
        max_overlap = 0
        best_page = 1
        
        for page in document.pages:
            overlap = len(set(chunk_text.split()) & set(page["combined"].split()))
            if overlap > max_overlap:
                max_overlap = overlap
                best_page = page["page_number"]
        
        return best_page


class SemanticChunker(BaseChunker):
    """Semantic chunker using sentence embeddings."""
    
    def __init__(self, config: ChunkingConfig, model_name: str = "all-MiniLM-L6-v2"):
        super().__init__(config)
        self.model = SentenceTransformer(model_name)
        self.nlp = None
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found, using NLTK for sentence splitting")
            try:
                nltk.download('punkt', quiet=True)
            except Exception as e:
                logger.warning(f"Failed to download NLTK data: {e}")
    
    def chunk(self, document: ProcessedDocument) -> List[DocumentChunk]:
        """Chunk document using semantic similarity between sentences."""
        # Split document into sentences
        sentences = self._split_sentences(document.full_text)
        
        if len(sentences) < 2:
            # Fallback to fixed-size chunking
            return FixedSizeChunker(self.config).chunk(document)
        
        # Compute sentence embeddings
        embeddings = self.model.encode(sentences)
        
        # Group sentences based on semantic similarity
        chunks = self._group_sentences_semantically(sentences, embeddings, document)
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        if self.nlp:
            doc = self.nlp(text)
            return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        else:
            # Fallback to NLTK
            try:
                return nltk.sent_tokenize(text)
            except Exception:
                # Simple fallback
                return re.split(r'[.!?]+', text)
    
    def _group_sentences_semantically(self, sentences: List[str], embeddings, document: ProcessedDocument) -> List[DocumentChunk]:
        """Group sentences based on semantic similarity."""
        chunks = []
        current_group = [sentences[0]]
        current_embeddings = [embeddings[0]]
        
        for i in range(1, len(sentences)):
            sentence = sentences[i]
            embedding = embeddings[i]
            
            # Calculate similarity with current group
            group_embedding = sum(current_embeddings) / len(current_embeddings)
            similarity = self._cosine_similarity(embedding, group_embedding)
            
            if similarity >= self.config.semantic_threshold:
                # Add to current group
                current_group.append(sentence)
                current_embeddings.append(embedding)
            else:
                # Create chunk from current group
                chunk_text = " ".join(current_group)
                if len(chunk_text) >= self.config.min_chunk_size:
                    chunk = self._create_chunk(chunk_text, document, len(chunks))
                    chunks.append(chunk)
                
                # Start new group
                current_group = [sentence]
                current_embeddings = [embedding]
        
        # Handle last group
        if current_group:
            chunk_text = " ".join(current_group)
            if len(chunk_text) >= self.config.min_chunk_size:
                chunk = self._create_chunk(chunk_text, document, len(chunks))
                chunks.append(chunk)
        
        return chunks
    
    def _cosine_similarity(self, vec1, vec2) -> float:
        """Calculate cosine similarity between two vectors."""
        import numpy as np
        vec1, vec2 = np.array(vec1), np.array(vec2)
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def _create_chunk(self, text: str, document: ProcessedDocument, chunk_index: int) -> DocumentChunk:
        """Create a DocumentChunk from text."""
        return DocumentChunk(
            text=text,
            page_number=self._find_page_number(document, text),
            chunk_id=f"semantic_{chunk_index}",
            span_start=0,  # Could be enhanced to track actual positions
            span_end=len(text),
            metadata={
                "chunking_method": "semantic",
                "char_count": len(text),
                "sentence_count": len(text.split('.'))
            }
        )
    
    def _find_page_number(self, document: ProcessedDocument, chunk_text: str) -> int:
        """Find the most likely page number for a chunk."""
        max_overlap = 0
        best_page = 1
        
        for page in document.pages:
            overlap = len(set(chunk_text.split()) & set(page["combined"].split()))
            if overlap > max_overlap:
                max_overlap = overlap
                best_page = page["page_number"]
        
        return best_page


class RecursiveChunker(BaseChunker):
    """Recursive chunker that respects document structure."""
    
    def __init__(self, config: ChunkingConfig):
        super().__init__(config)
        self.separators = ["\n\n", "\n", ". ", " ", ""]
    
    def chunk(self, document: ProcessedDocument) -> List[DocumentChunk]:
        """Chunk document using recursive approach."""
        return self._recursive_split(document.full_text, 0, document)
    
    def _recursive_split(self, text: str, depth: int, document: ProcessedDocument) -> List[DocumentChunk]:
        """Recursively split text."""
        if depth >= len(self.separators):
            return self._create_final_chunks(text, document)
        
        separator = self.separators[depth]
        splits = text.split(separator)
        
        # Check if any split is too large
        good_splits = []
        for split in splits:
            if len(split) <= self.config.chunk_size:
                good_splits.append(split)
            else:
                # Recursively split large chunks
                sub_chunks = self._recursive_split(split, depth + 1, document)
                good_splits.extend([chunk.text for chunk in sub_chunks])
        
        # Create chunks from good splits
        chunks = []
        current_chunk = ""
        
        for split in good_splits:
            if len(current_chunk + separator + split) <= self.config.chunk_size:
                current_chunk += (separator if current_chunk else "") + split
            else:
                if current_chunk:
                    chunk = self._create_chunk(current_chunk, document, len(chunks))
                    chunks.append(chunk)
                current_chunk = split
        
        if current_chunk:
            chunk = self._create_chunk(current_chunk, document, len(chunks))
            chunks.append(chunk)
        
        return chunks
    
    def _create_final_chunks(self, text: str, document: ProcessedDocument) -> List[DocumentChunk]:
        """Create final chunks when recursion reaches max depth."""
        chunks = []
        for i in range(0, len(text), self.config.chunk_size):
            chunk_text = text[i:i + self.config.chunk_size]
            if len(chunk_text) >= self.config.min_chunk_size:
                chunk = self._create_chunk(chunk_text, document, len(chunks))
                chunks.append(chunk)
        return chunks
    
    def _create_chunk(self, text: str, document: ProcessedDocument, chunk_index: int) -> DocumentChunk:
        """Create a DocumentChunk from text."""
        return DocumentChunk(
            text=text,
            page_number=self._find_page_number(document, text),
            chunk_id=f"recursive_{chunk_index}",
            span_start=0,
            span_end=len(text),
            metadata={
                "chunking_method": "recursive",
                "char_count": len(text)
            }
        )
    
    def _find_page_number(self, document: ProcessedDocument, chunk_text: str) -> int:
        """Find the most likely page number for a chunk."""
        max_overlap = 0
        best_page = 1
        
        for page in document.pages:
            overlap = len(set(chunk_text.split()) & set(page["combined"].split()))
            if overlap > max_overlap:
                max_overlap = overlap
                best_page = page["page_number"]
        
        return best_page


class ChunkerFactory:
    """Factory for creating chunkers."""
    
    @staticmethod
    def create_chunker(chunker_type: str, config: ChunkingConfig) -> BaseChunker:
        """Create a chunker of the specified type."""
        chunkers = {
            "fixed": FixedSizeChunker,
            "semantic": SemanticChunker,
            "recursive": RecursiveChunker
        }
        
        if chunker_type not in chunkers:
            raise ValueError(f"Unknown chunker type: {chunker_type}")
        
        return chunkers[chunker_type](config)
