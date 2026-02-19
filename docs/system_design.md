# Contextual RAG Pipeline - System Design

## Overview

The Contextual RAG Pipeline implements Anthropic's Contextual Retrieval approach for research paper question-answering. The system processes PDF documents, extracts contextual embeddings, and provides multiple retrieval methods with comprehensive benchmarking capabilities.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           Contextual RAG Pipeline                              │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              Input Layer                                        │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • PDF Documents (8-10 pages)                                                  │
│  • Ground Truth QA Pairs                                                       │
│  • Configuration Files                                                         │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            Processing Layer                                     │
├─────────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐                │
│  │   PDF Processor │  │   QA Extractor  │  │    Chunker      │                │
│  │                 │  │                 │  │                 │                │
│  │ • PyMuPDF       │  │ • Rule-based    │  │ • Fixed-size    │                │
│  │ • PDFPlumber    │  │ • LLM-based     │  │ • Semantic      │                │
│  │ • PyPDF2        │  │ • Span annot.   │  │ • Recursive     │                │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘                │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           Embedding Layer                                       │
├─────────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────────────────────┐ │
│  │                    Contextual Embedder                                    │ │
│  │                                                                             │ │
│  │  • Document Title + Section Context + Chunk Content                        │ │
│  │  • Sentence Transformers (all-MiniLM-L6-v2)                               │ │
│  │  • Context Window Enhancement                                              │ │
│  │  • Hierarchical Embedding Support                                          │ │
│  └─────────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            Retrieval Layer                                     │
├─────────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐                │
│  │  Vector Store   │  │   BM25 Index    │  │  TF-IDF Index   │                │
│  │                 │  │                 │  │                 │                │
│  │ • FAISS         │  │ • Custom BM25   │  │ • Scikit-learn  │                │
│  │ • ChromaDB      │  │ • Rank-BM25     │  │ • N-gram support│                │
│  │ • Cosine Sim    │  │ • Tokenization   │  │ • Sparse vectors│                │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘                │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            Generation Layer                                     │
├─────────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────────────────────┐ │
│  │                           LLM Manager                                      │ │
│  │                                                                             │ │
│  │  • OpenAI (GPT-3.5/4)                                                      │ │
│  │  • Anthropic (Claude)                                                       │ │
│  │  • Local Models (Hugging Face)                                              │ │
│  │  • Custom API Endpoints                                                     │ │
│  │  • Fallback Support                                                          │ │
│  └─────────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              API Layer                                          │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • RESTful Endpoints (FastAPI)                                                 │
│  • OpenAPI Specification                                                       │
│  • Query Processing                                                            │
│  • Response Formatting                                                         │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         Evaluation & Benchmarking                              │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Latency Measurement                                                         │
│  • Semantic Similarity (Cosine, ROUGE, BLEU)                                   │
│  • Retrieval Metrics (Recall@K, MRR)                                           │
│  • Comprehensive Reporting                                                     │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## Data Flow

### 1. Document Processing Pipeline

```
PDF Input → Text Extraction → Table Detection → Structured Document
    │
    ▼
Chunking Strategy → Document Chunks → Context Enhancement
    │
    ▼
Embedding Generation → Vector Storage → Index Creation
```

### 2. Query Processing Pipeline

```
User Query → Query Embedding → Multi-Method Retrieval
    │              │                     │
    │              ▼                     ▼
    │         Contextual Search    BM25 Search    TF-IDF Search
    │              │                     │              │
    ▼              ▼                     ▼              ▼
Result Fusion → Context Assembly → LLM Generation → Final Answer
```

## Component Interactions

### Core Components

1. **PDF Processor**: Multi-library approach with fallback support
2. **Chunker**: Three strategies (fixed, semantic, recursive)
3. **Contextual Embedder**: Enhanced embeddings with document context
4. **Retrieval System**: Multiple methods for comprehensive comparison
5. **LLM Manager**: Flexible provider switching with fallback
6. **Evaluation System**: Comprehensive metrics and reporting

### Data Models

- **ProcessedDocument**: Complete document structure with metadata
- **DocumentChunk**: Text segment with contextual information
- **QAPair**: Ground truth question-answer pairs with span annotations
- **RetrievalResult**: Search results with scoring and metadata

## Key Features

### Contextual Retrieval Implementation

Following Anthropic's approach, the system enhances chunks with:

1. **Document Title**: Provides high-level context
2. **Section Context**: Surrounding text for semantic understanding
3. **Chunk Content**: The actual text segment
4. **Page Information**: Location metadata for citation

### Multi-Method Retrieval

- **Contextual Embeddings**: Semantic similarity with context enhancement
- **BM25**: Traditional keyword-based retrieval
- **TF-IDF**: Term frequency-inverse document frequency
- **Hybrid**: Combined scoring from multiple methods

### Flexible LLM Integration

- **Provider Agnostic**: Easy switching between OpenAI, Anthropic, local models
- **Fallback Support**: Automatic failover between providers
- **Custom Endpoints**: Support for any OpenAI-compatible API

## Performance Considerations

### Scalability

- **Batch Processing**: Efficient embedding computation
- **Vector Indexing**: Optimized similarity search with FAISS
- **Caching**: Repeated query optimization
- **Async Processing**: Non-blocking API operations

### Accuracy

- **Context Enhancement**: Improved semantic understanding
- **Multiple Retrieval**: Comprehensive result coverage
- **Reranking**: Result quality optimization
- **Ground Truth Validation**: QA pair quality assurance

## Configuration Management

### Environment-Based Configuration

```yaml
llm:
  providers:
    - provider: "openai"
      api_key: "${OPENAI_API_KEY}"
    - provider: "anthropic" 
      api_key: "${ANTHROPIC_API_KEY}"
```

### Modular Design

- **Factory Patterns**: Easy component swapping
- **Dependency Injection**: Testable architecture
- **Configuration-Driven**: Runtime behavior control

## Security & Reliability

### API Security

- **Input Validation**: Request sanitization
- **Rate Limiting**: Abuse prevention
- **Error Handling**: Graceful degradation

### Data Management

- **Persistent Storage**: Vector and metadata persistence
- **Backup Support**: Data recovery capabilities
- **Privacy**: No data retention beyond session

## Monitoring & Observability

### Metrics Collection

- **Latency Tracking**: Component-level timing
- **Success Rates**: Error monitoring
- **Resource Usage**: Performance optimization

### Logging Strategy

- **Structured Logging**: JSON format for analysis
- **Level-Based**: Debug, info, warning, error
- **Component Isolation**: Clear responsibility boundaries

This system design provides a robust, scalable, and accurate RAG pipeline that implements state-of-the-art contextual retrieval while maintaining flexibility and extensibility.
