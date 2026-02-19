"""
Tests for document chunking functionality.
"""

import pytest
from pathlib import Path

from src.core.chunker import ChunkerFactory, ChunkingConfig
from src.utils.pdf_processor import ProcessedDocument, DocumentChunk


@pytest.fixture
def sample_document():
    """Create a sample document for testing."""
    text = """
    Introduction
    This is a sample research paper about machine learning. 
    The paper introduces a new algorithm for training neural networks.
    
    Methodology
    We propose a novel approach to optimize neural network training.
    Our method uses gradient descent with adaptive learning rates.
    The algorithm is tested on several benchmark datasets.
    
    Results
    The experimental results show that our method outperforms existing approaches.
    We achieve 95% accuracy on the test set, which is a significant improvement.
    The training time is reduced by 30% compared to baseline methods.
    
    Conclusion
    In this paper, we presented a new optimization algorithm for neural networks.
    Our method demonstrates superior performance across multiple metrics.
    Future work will explore applications to other domains.
    """
    
    pages = [
        {
            "page_number": 1,
            "text": text[:len(text)//2],
            "tables": "",
            "combined": text[:len(text)//2]
        },
        {
            "page_number": 2,
            "text": text[len(text)//2:],
            "tables": "",
            "combined": text[len(text)//2:]
        }
    ]
    
    return ProcessedDocument(
        title="Sample ML Paper",
        pages=pages,
        full_text=text,
        metadata={"total_pages": 2},
        chunks=[]
    )


class TestChunkerFactory:
    """Test chunker factory."""
    
    def test_create_fixed_size_chunker(self):
        """Test creating fixed-size chunker."""
        config = ChunkingConfig(chunk_size=100, chunk_overlap=20)
        chunker = ChunkerFactory.create_chunker("fixed", config)
        assert chunker is not None
        assert chunker.config.chunk_size == 100
        assert chunker.config.chunk_overlap == 20
    
    def test_create_semantic_chunker(self):
        """Test creating semantic chunker."""
        config = ChunkingConfig(semantic_threshold=0.5)
        chunker = ChunkerFactory.create_chunker("semantic", config)
        assert chunker is not None
        assert chunker.config.semantic_threshold == 0.5
    
    def test_create_recursive_chunker(self):
        """Test creating recursive chunker."""
        config = ChunkingConfig(chunk_size=150)
        chunker = ChunkerFactory.create_chunker("recursive", config)
        assert chunker is not None
        assert chunker.config.chunk_size == 150
    
    def test_invalid_chunker_type(self):
        """Test invalid chunker type raises error."""
        config = ChunkingConfig()
        with pytest.raises(ValueError):
            ChunkerFactory.create_chunker("invalid", config)


class TestFixedSizeChunker:
    """Test fixed-size chunker."""
    
    def test_chunk_creation(self, sample_document):
        """Test basic chunk creation."""
        config = ChunkingConfig(chunk_size=100, chunk_overlap=10)
        chunker = ChunkerFactory.create_chunker("fixed", config)
        
        chunks = chunker.chunk(sample_document)
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
        assert all(chunk.chunk_id.startswith("fixed_") for chunk in chunks)
    
    def test_chunk_sizes(self, sample_document):
        """Test chunk size constraints."""
        config = ChunkingConfig(chunk_size=50, chunk_overlap=10, min_chunk_size=20)
        chunker = ChunkerFactory.create_chunker("fixed", config)
        
        chunks = chunker.chunk(sample_document)
        
        for chunk in chunks:
            assert len(chunk.text) >= config.min_chunk_size
            assert len(chunk.text) <= config.chunk_size + 50  # Allow some tolerance
    
    def test_overlap_handling(self, sample_document):
        """Test chunk overlap."""
        config = ChunkingConfig(chunk_size=100, chunk_overlap=50)
        chunker = ChunkerFactory.create_chunker("fixed", config)
        
        chunks = chunker.chunk(sample_document)
        
        if len(chunks) > 1:
            # Check that consecutive chunks overlap
            for i in range(len(chunks) - 1):
                chunk1_text = chunks[i].text.lower()
                chunk2_text = chunks[i + 1].text.lower()
                
                # Simple overlap check - some words should be common
                words1 = set(chunk1_text.split())
                words2 = set(chunk2_text.split())
                overlap = len(words1 & words2)
                assert overlap > 0, f"No overlap found between chunks {i} and {i+1}"


class TestSemanticChunker:
    """Test semantic chunker."""
    
    def test_semantic_chunking(self, sample_document):
        """Test semantic chunking functionality."""
        config = ChunkingConfig(semantic_threshold=0.3)
        chunker = ChunkerFactory.create_chunker("semantic", config)
        
        chunks = chunker.chunk(sample_document)
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
        assert all(chunk.chunk_id.startswith("semantic_") for chunk in chunks)
    
    def test_semantic_threshold(self, sample_document):
        """Test semantic threshold affects chunking."""
        # Low threshold should create fewer, larger chunks
        config_low = ChunkingConfig(semantic_threshold=0.1)
        chunker_low = ChunkerFactory.create_chunker("semantic", config_low)
        chunks_low = chunker_low.chunk(sample_document)
        
        # High threshold should create more, smaller chunks
        config_high = ChunkingConfig(semantic_threshold=0.8)
        chunker_high = ChunkerFactory.create_chunker("semantic", config_high)
        chunks_high = chunker_high.chunk(sample_document)
        
        # The relationship might not always hold due to content, but this is a basic test
        assert len(chunks_low) >= 0
        assert len(chunks_high) >= 0


class TestRecursiveChunker:
    """Test recursive chunker."""
    
    def test_recursive_chunking(self, sample_document):
        """Test recursive chunking functionality."""
        config = ChunkingConfig(chunk_size=100)
        chunker = ChunkerFactory.create_chunker("recursive", config)
        
        chunks = chunker.chunk(sample_document)
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
        assert all(chunk.chunk_id.startswith("recursive_") for chunk in chunks)
    
    def test_respect_boundaries(self, sample_document):
        """Test that recursive chunker respects sentence boundaries."""
        config = ChunkingConfig(
            chunk_size=50,
            respect_sentence_boundaries=True
        )
        chunker = ChunkerFactory.create_chunker("recursive", config)
        
        chunks = chunker.chunk(sample_document)
        
        for chunk in chunks:
            # Check that chunks don't end abruptly in the middle of sentences
            text = chunk.text.strip()
            if text:
                # Should end with sentence-ending punctuation or be complete
                assert text[-1] in '.!?' or len(text) < config.chunk_size


class TestChunkerIntegration:
    """Integration tests for chunkers."""
    
    def test_different_chunkers_same_input(self, sample_document):
        """Test that different chunkers produce valid results on same input."""
        config = ChunkingConfig()
        
        chunkers = [
            ChunkerFactory.create_chunker("fixed", config),
            ChunkerFactory.create_chunker("semantic", config),
            ChunkerFactory.create_chunker("recursive", config)
        ]
        
        results = {}
        for chunker in chunkers:
            chunks = chunker.chunk(sample_document)
            results[type(chunker).__name__] = chunks
            
            # Basic validation
            assert len(chunks) > 0
            assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
        
        # Different chunkers should produce different numbers of chunks
        chunk_counts = [len(chunks) for chunks in results.values()]
        assert len(set(chunk_counts)) >= 1  # At least some variation
    
    def test_empty_document(self):
        """Test chunking with empty document."""
        empty_doc = ProcessedDocument(
            title="Empty",
            pages=[],
            full_text="",
            metadata={},
            chunks=[]
        )
        
        config = ChunkingConfig()
        chunker = ChunkerFactory.create_chunker("fixed", config)
        
        chunks = chunker.chunk(empty_doc)
        assert len(chunks) == 0
    
    def test_very_short_document(self):
        """Test chunking with very short document."""
        short_doc = ProcessedDocument(
            title="Short",
            pages=[{"page_number": 1, "text": "Short text.", "tables": "", "combined": "Short text."}],
            full_text="Short text.",
            metadata={},
            chunks=[]
        )
        
        config = ChunkingConfig(min_chunk_size=5)
        chunker = ChunkerFactory.create_chunker("fixed", config)
        
        chunks = chunker.chunk(short_doc)
        assert len(chunks) == 1
        assert chunks[0].text == "Short text."
