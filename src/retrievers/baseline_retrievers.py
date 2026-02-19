"""
Baseline Retrieval Methods: BM25 and TF-IDF implementations.
Traditional Information Retrieval methods for comparison with contextual embeddings.
"""

import logging
import math
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..utils.pdf_processor import DocumentChunk

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Represents a retrieval result with score and metadata."""
    chunk_id: str
    chunk: DocumentChunk
    score: float
    method: str
    rank: int


class BaseRetriever(ABC):
    """Abstract base class for retrievers."""
    
    @abstractmethod
    def index(self, chunks: List[DocumentChunk]) -> None:
        """Index the document chunks."""
        pass
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Retrieve top-k chunks for a query."""
        pass
    
    @abstractmethod
    def batch_retrieve(self, queries: List[str], top_k: int = 10) -> List[List[RetrievalResult]]:
        """Retrieve for multiple queries."""
        pass


class BM25Retriever(BaseRetriever):
    """BM25 retriever implementation."""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.bm25 = None
        self.chunks = []
        self.tokenized_chunks = []
    
    def index(self, chunks: List[DocumentChunk]) -> None:
        """Index chunks using BM25."""
        self.chunks = chunks
        
        # Tokenize chunks
        self.tokenized_chunks = []
        for chunk in chunks:
            tokens = self._tokenize(chunk.text)
            self.tokenized_chunks.append(tokens)
        
        # Create BM25 model
        self.bm25 = BM25Okapi(self.tokenized_chunks, k1=self.k1, b=self.b)
        
        logger.info(f"Indexed {len(chunks)} chunks with BM25")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Retrieve top-k chunks using BM25."""
        if self.bm25 is None:
            raise ValueError("Index not built. Call index() first.")
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k results
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] > 0:  # Only include non-zero scores
                result = RetrievalResult(
                    chunk_id=self.chunks[idx].chunk_id,
                    chunk=self.chunks[idx],
                    score=float(scores[idx]),
                    method="BM25",
                    rank=rank + 1
                )
                results.append(result)
        
        return results
    
    def batch_retrieve(self, queries: List[str], top_k: int = 10) -> List[List[RetrievalResult]]:
        """Retrieve for multiple queries."""
        return [self.retrieve(query, top_k) for query in queries]
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        # Convert to lowercase and split on whitespace and punctuation
        import re
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens


class TFIDFRetriever(BaseRetriever):
    """TF-IDF retriever implementation."""
    
    def __init__(self, max_features: int = 10000, ngram_range: Tuple[int, int] = (1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
        self.tfidf_matrix = None
        self.chunks = []
    
    def index(self, chunks: List[DocumentChunk]) -> None:
        """Index chunks using TF-IDF."""
        self.chunks = chunks
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            stop_words='english',
            lowercase=True,
            token_pattern=r'\b[a-zA-Z]{2,}\b'  # Only alphabetic tokens, min 2 chars
        )
        
        # Fit and transform
        documents = [chunk.text for chunk in chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        
        logger.info(f"Indexed {len(chunks)} chunks with TF-IDF")
        logger.info(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Retrieve top-k chunks using TF-IDF."""
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise ValueError("Index not built. Call index() first.")
        
        # Transform query
        query_vector = self.vectorizer.transform([query])
        
        # Compute cosine similarity
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(top_indices):
            if similarities[idx] > 0:  # Only include non-zero similarities
                result = RetrievalResult(
                    chunk_id=self.chunks[idx].chunk_id,
                    chunk=self.chunks[idx],
                    score=float(similarities[idx]),
                    method="TF-IDF",
                    rank=rank + 1
                )
                results.append(result)
        
        return results
    
    def batch_retrieve(self, queries: List[str], top_k: int = 10) -> List[List[RetrievalResult]]:
        """Retrieve for multiple queries."""
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise ValueError("Index not built. Call index() first.")
        
        # Transform all queries
        query_vectors = self.vectorizer.transform(queries)
        
        # Compute similarities for all queries
        similarities = cosine_similarity(query_vectors, self.tfidf_matrix)
        
        # Get results for each query
        all_results = []
        for query_idx, query_similarities in enumerate(similarities):
            top_indices = np.argsort(query_similarities)[::-1][:top_k]
            
            results = []
            for rank, idx in enumerate(top_indices):
                if query_similarities[idx] > 0:
                    result = RetrievalResult(
                        chunk_id=self.chunks[idx].chunk_id,
                        chunk=self.chunks[idx],
                        score=float(query_similarities[idx]),
                        method="TF-IDF",
                        rank=rank + 1
                    )
                    results.append(result)
            
            all_results.append(results)
        
        return all_results


class CustomBM25Retriever(BaseRetriever):
    """Custom BM25 implementation for more control."""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks = []
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        self.avgdl = 0
        self.corpus_size = 0
    
    def index(self, chunks: List[DocumentChunk]) -> None:
        """Index chunks with custom BM25."""
        self.chunks = chunks
        self.corpus_size = len(chunks)
        
        # Tokenize and compute document frequencies
        self.doc_freqs = []
        self.doc_len = []
        
        # Build vocabulary and document frequencies
        vocab = set()
        for chunk in chunks:
            tokens = self._tokenize(chunk.text)
            self.doc_freqs.append(Counter(tokens))
            self.doc_len.append(len(tokens))
            vocab.update(tokens)
        
        # Compute average document length
        self.avgdl = sum(self.doc_len) / self.corpus_size if self.corpus_size > 0 else 0
        
        # Compute IDF for each term
        for term in vocab:
            df = sum(1 for doc_freq in self.doc_freqs if term in doc_freq)
            self.idf[term] = math.log((self.corpus_size - df + 0.5) / (df + 0.5))
        
        logger.info(f"Indexed {len(chunks)} chunks with custom BM25")
        logger.info(f"Vocabulary size: {len(vocab)}")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Retrieve using custom BM25 scoring."""
        if not self.chunks:
            raise ValueError("Index not built. Call index() first.")
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        query_counter = Counter(query_tokens)
        
        # Compute BM25 scores for each document
        scores = []
        for doc_idx, doc_freq in enumerate(self.doc_freqs):
            score = 0
            for term, qf in query_counter.items():
                if term in doc_freq:
                    df = doc_freq[term]
                    idf = self.idf.get(term, 0)
                    
                    # BM25 formula
                    numerator = df * (self.k1 + 1)
                    denominator = df + self.k1 * (1 - self.b + self.b * (self.doc_len[doc_idx] / self.avgdl))
                    score += idf * (numerator / denominator)
            
            scores.append(score)
        
        # Get top-k results
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] > 0:
                result = RetrievalResult(
                    chunk_id=self.chunks[idx].chunk_id,
                    chunk=self.chunks[idx],
                    score=float(scores[idx]),
                    method="Custom-BM25",
                    rank=rank + 1
                )
                results.append(result)
        
        return results
    
    def batch_retrieve(self, queries: List[str], top_k: int = 10) -> List[List[RetrievalResult]]:
        """Retrieve for multiple queries."""
        return [self.retrieve(query, top_k) for query in queries]
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        import re
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining multiple methods."""
    
    def __init__(self, retrievers: List[BaseRetriever], weights: List[float] = None):
        if weights is None:
            weights = [1.0 / len(retrievers)] * len(retrievers)
        
        if len(retrievers) != len(weights):
            raise ValueError("Number of retrievers must match number of weights")
        
        self.retrievers = retrievers
        self.weights = weights
        self.chunks = []
    
    def index(self, chunks: List[DocumentChunk]) -> None:
        """Index chunks with all retrievers."""
        self.chunks = chunks
        
        for retriever in self.retrievers:
            retriever.index(chunks)
        
        logger.info(f"Indexed {len(chunks)} chunks with {len(self.retrievers)} retrievers")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Retrieve using hybrid scoring."""
        # Get results from all retrievers
        all_results = []
        for retriever in self.retrievers:
            results = retriever.retrieve(query, top_k * 2)  # Get more for better combination
            all_results.append(results)
        
        # Combine scores
        combined_scores = defaultdict(float)
        chunk_map = {chunk.chunk_id: chunk for chunk in self.chunks}
        
        for retriever_results, weight in zip(all_results, self.weights):
            for result in retriever_results:
                combined_scores[result.chunk_id] += result.score * weight
        
        # Sort by combined score
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Create final results
        final_results = []
        for rank, (chunk_id, score) in enumerate(sorted_results[:top_k]):
            result = RetrievalResult(
                chunk_id=chunk_id,
                chunk=chunk_map[chunk_id],
                score=score,
                method="Hybrid",
                rank=rank + 1
            )
            final_results.append(result)
        
        return final_results
    
    def batch_retrieve(self, queries: List[str], top_k: int = 10) -> List[List[RetrievalResult]]:
        """Retrieve for multiple queries."""
        return [self.retrieve(query, top_k) for query in queries]


class RetrieverFactory:
    """Factory for creating retrievers."""
    
    @staticmethod
    def create_retriever(retriever_type: str, **kwargs) -> BaseRetriever:
        """Create a retriever of the specified type."""
        retrievers = {
            "bm25": BM25Retriever,
            "tfidf": TFIDFRetriever,
            "custom_bm25": CustomBM25Retriever,
            "hybrid": HybridRetriever
        }
        
        if retriever_type not in retrievers:
            raise ValueError(f"Unknown retriever type: {retriever_type}")
        
        if retriever_type == "hybrid":
            # Hybrid needs special handling
            retrievers_list = kwargs.get("retrievers", [])
            weights = kwargs.get("weights", None)
            return HybridRetriever(retrievers_list, weights)
        else:
            return retrievers[retriever_type](**kwargs)
