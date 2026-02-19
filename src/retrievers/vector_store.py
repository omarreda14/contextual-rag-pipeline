"""
Vector Store implementation for storing and retrieving embeddings.
Supports multiple backends including FAISS and ChromaDB.
"""

import logging
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import faiss
import numpy as np
import chromadb
from chromadb.config import Settings

from ..utils.pdf_processor import DocumentChunk

logger = logging.getLogger(__name__)


@dataclass
class VectorStoreConfig:
    """Configuration for vector store."""
    backend: str = "faiss"  # faiss, chroma
    dimension: int = 384
    index_type: str = "flat"  # flat, ivf, hnsw
    metric: str = "cosine"  # cosine, l2, innerproduct
    persist_directory: str = "data/vector_store"


class BaseVectorStore(ABC):
    """Abstract base class for vector stores."""
    
    @abstractmethod
    def add_vectors(self, vectors: np.ndarray, chunks: List[DocumentChunk]) -> None:
        """Add vectors and associated chunks to the store."""
        pass
    
    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """Search for similar vectors."""
        pass
    
    @abstractmethod
    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        """Retrieve a chunk by ID."""
        pass
    
    @abstractmethod
    def save(self, path: Path) -> None:
        """Save the vector store to disk."""
        pass
    
    @abstractmethod
    def load(self, path: Path) -> None:
        """Load the vector store from disk."""
        pass


class FAISSVectorStore(BaseVectorStore):
    """FAISS-based vector store implementation."""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self.index = None
        self.chunks = {}  # chunk_id -> DocumentChunk
        self.id_mapping = {}  # FAISS index id -> chunk_id
        self.next_id = 0
    
    def _create_index(self) -> faiss.Index:
        """Create FAISS index based on configuration."""
        dimension = self.config.dimension
        
        if self.config.index_type == "flat":
            if self.config.metric == "cosine":
                index = faiss.IndexFlatIP(dimension)
            elif self.config.metric == "l2":
                index = faiss.IndexFlatL2(dimension)
            else:
                index = faiss.IndexFlatIP(dimension)
        elif self.config.index_type == "ivf":
            nlist = min(100, max(1, dimension // 4))
            quantizer = faiss.IndexFlatL2(dimension)
            if self.config.metric == "cosine":
                index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            else:
                index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
        elif self.config.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(dimension, 32)
            if self.config.metric == "cosine":
                index.hnsw.metric_type = faiss.METRIC_INNER_PRODUCT
        else:
            # Default to flat index
            index = faiss.IndexFlatIP(dimension)
        
        return index
    
    def add_vectors(self, vectors: np.ndarray, chunks: List[DocumentChunk]) -> None:
        """Add vectors to FAISS index."""
        if self.index is None:
            self.index = self._create_index()
        
        # Normalize vectors if using cosine similarity
        if self.config.metric == "cosine":
            vectors = self._normalize_vectors(vectors)
        
        # Add to index
        start_id = self.next_id
        end_id = start_id + len(vectors)
        
        self.index.add(vectors.astype(np.float32))
        
        # Update mappings
        for i, chunk in enumerate(chunks):
            faiss_id = start_id + i
            self.id_mapping[faiss_id] = chunk.chunk_id
            self.chunks[chunk.chunk_id] = chunk
        
        self.next_id = end_id
        
        logger.info(f"Added {len(vectors)} vectors to FAISS index")
    
    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """Search for similar vectors."""
        if self.index is None:
            raise ValueError("Index not built. Call add_vectors() first.")
        
        # Normalize query vector if using cosine similarity
        if self.config.metric == "cosine":
            query_vector = self._normalize_vectors(query_vector.reshape(1, -1))[0]
        
        # Search
        query_vector = query_vector.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_vector, top_k)
        
        # Convert to list of (chunk_id, score) tuples
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # FAISS returns -1 for invalid results
                chunk_id = self.id_mapping.get(int(idx))
                if chunk_id:
                    results.append((chunk_id, float(score)))
        
        return results
    
    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        """Retrieve a chunk by ID."""
        return self.chunks.get(chunk_id)
    
    def save(self, path: Path) -> None:
        """Save FAISS index and metadata to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, str(path / "faiss.index"))
        
        # Save metadata
        metadata = {
            "chunks": self.chunks,
            "id_mapping": self.id_mapping,
            "next_id": self.next_id,
            "config": self.config
        }
        
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Saved FAISS vector store to {path}")
    
    def load(self, path: Path) -> None:
        """Load FAISS index and metadata from disk."""
        path = Path(path)
        
        # Load FAISS index
        index_path = path / "faiss.index"
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
        
        # Load metadata
        metadata_path = path / "metadata.pkl"
        if metadata_path.exists():
            with open(metadata_path, "rb") as f:
                metadata = pickle.load(f)
            
            self.chunks = metadata["chunks"]
            self.id_mapping = metadata["id_mapping"]
            self.next_id = metadata["next_id"]
            self.config = metadata["config"]
        
        logger.info(f"Loaded FAISS vector store from {path}")
    
    def _normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """Normalize vectors to unit length."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / (norms + 1e-8)


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB-based vector store implementation."""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self.client = None
        self.collection = None
        self.chunks = {}  # Local cache of chunks
    
    def _get_client(self):
        """Get ChromaDB client."""
        if self.client is None:
            persist_dir = Path(self.config.persist_directory)
            persist_dir.mkdir(parents=True, exist_ok=True)
            
            self.client = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=Settings(anonymized_telemetry=False)
            )
        
        return self.client
    
    def _get_or_create_collection(self):
        """Get or create ChromaDB collection."""
        if self.collection is None:
            client = self._get_client()
            
            # Try to get existing collection
            try:
                self.collection = client.get_collection("document_chunks")
            except:
                # Create new collection
                self.collection = client.create_collection(
                    name="document_chunks",
                    metadata={"hnsw:space": "cosine"} if self.config.metric == "cosine" else {}
                )
        
        return self.collection
    
    def add_vectors(self, vectors: np.ndarray, chunks: List[DocumentChunk]) -> None:
        """Add vectors to ChromaDB."""
        collection = self._get_or_create_collection()
        
        # Prepare data
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = []
        
        for chunk in chunks:
            metadata = {
                "page_number": chunk.page_number,
                "span_start": chunk.span_start,
                "span_end": chunk.span_end,
                **chunk.metadata
            }
            metadatas.append(metadata)
            
            # Cache chunk locally
            self.chunks[chunk.chunk_id] = chunk
        
        # Add to collection
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=vectors.tolist()
        )
        
        logger.info(f"Added {len(vectors)} vectors to ChromaDB")
    
    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """Search for similar vectors."""
        collection = self._get_or_create_collection()
        
        # Query collection
        results = collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=top_k
        )
        
        # Convert to list of (chunk_id, score) tuples
        search_results = []
        if results['ids'] and results['ids'][0]:
            for chunk_id, distance in zip(results['ids'][0], results['distances'][0]):
                # Convert distance to similarity (lower distance = higher similarity)
                similarity = 1.0 - float(distance)
                search_results.append((chunk_id, similarity))
        
        return search_results
    
    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        """Retrieve a chunk by ID."""
        # Try local cache first
        if chunk_id in self.chunks:
            return self.chunks[chunk_id]
        
        # Query ChromaDB
        collection = self._get_or_create_collection()
        try:
            results = collection.get(ids=[chunk_id])
            if results['ids'] and results['ids'][0]:
                # Reconstruct DocumentChunk
                chunk_id = results['ids'][0]
                text = results['documents'][0]
                metadata = results['metadatas'][0]
                
                chunk = DocumentChunk(
                    text=text,
                    page_number=metadata.get('page_number', 1),
                    chunk_id=chunk_id,
                    span_start=metadata.get('span_start', 0),
                    span_end=metadata.get('span_end', 0),
                    metadata=metadata
                )
                
                # Cache locally
                self.chunks[chunk_id] = chunk
                return chunk
        except Exception as e:
            logger.error(f"Error retrieving chunk {chunk_id}: {e}")
        
        return None
    
    def save(self, path: Path) -> None:
        """ChromaDB automatically persists, but we can save additional metadata."""
        # ChromaDB automatically persists to the persist_directory
        logger.info(f"ChromaDB data persisted to {self.config.persist_directory}")
    
    def load(self, path: Path) -> None:
        """Load ChromaDB collection."""
        # ChromaDB automatically loads from persist_directory when client is created
        self._get_client()
        self._get_or_create_collection()
        logger.info(f"Loaded ChromaDB from {self.config.persist_directory}")


class VectorStoreManager:
    """Manager for handling vector store operations."""
    
    def __init__(self, vector_store: BaseVectorStore):
        self.vector_store = vector_store
    
    def index_chunks(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        """Index chunks with their embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        self.vector_store.add_vectors(embeddings, chunks)
    
    def search_similar(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[DocumentChunk, float]]:
        """Search for similar chunks."""
        results = self.vector_store.search(query_embedding, top_k)
        
        chunk_results = []
        for chunk_id, score in results:
            chunk = self.vector_store.get_chunk(chunk_id)
            if chunk:
                chunk_results.append((chunk, score))
        
        return chunk_results
    
    def get_all_chunks(self) -> List[DocumentChunk]:
        """Get all indexed chunks."""
        # This implementation depends on the vector store type
        if hasattr(self.vector_store, 'chunks'):
            return list(self.vector_store.chunks.values())
        else:
            # For ChromaDB, we'd need to implement a different approach
            return []
    
    def save_store(self, path: Path) -> None:
        """Save the vector store."""
        self.vector_store.save(path)
    
    def load_store(self, path: Path) -> None:
        """Load the vector store."""
        self.vector_store.load(path)


class VectorStoreFactory:
    """Factory for creating vector stores."""
    
    @staticmethod
    def create_vector_store(config: VectorStoreConfig) -> BaseVectorStore:
        """Create a vector store of the specified type."""
        if config.backend == "faiss":
            return FAISSVectorStore(config)
        elif config.backend == "chroma":
            return ChromaVectorStore(config)
        else:
            raise ValueError(f"Unknown vector store backend: {config.backend}")
