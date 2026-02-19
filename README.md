# Contextual RAG Pipeline

A comprehensive Retrieval-Augmented Generation (RAG) pipeline implementing Anthropic's Contextual Retrieval approach for research paper question-answering. This system processes PDF documents, extracts contextual embeddings, and provides multiple retrieval methods with comprehensive benchmarking capabilities.

## 🚀 Features

### Core Functionality
- **PDF Processing**: Multi-library approach (PyMuPDF, PDFPlumber, PyPDF2) with automatic fallback
- **Contextual Embeddings**: Enhanced document chunks with surrounding context following Anthropic's approach
- **Multiple Retrieval Methods**: Contextual embeddings, BM25, TF-IDF, and hybrid approaches
- **Flexible LLM Integration**: Support for OpenAI, Anthropic, local models, and custom endpoints
- **Ground Truth Extraction**: Automatic QA pair extraction with span annotations
- **Comprehensive Benchmarking**: Latency, semantic similarity, and retrieval metrics

### Technical Highlights
- **Object-Oriented Design**: Modular, extensible architecture with dependency injection
- **Factory Patterns**: Easy component swapping and configuration
- **RESTful API**: FastAPI-based service with OpenAPI specification
- **Vector Stores**: Support for FAISS and ChromaDB backends
- **Evaluation System**: ROUGE, BLEU, cosine similarity, Recall@K, MRR metrics

## 📋 Requirements

- Python 3.8+
- CUDA-capable GPU (optional, for local models)
- API keys for LLM providers (OpenAI, Anthropic, etc.)

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd contextual-rag-pipeline
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Language Models
```bash
python -c "import nltk; nltk.download('punkt')"
python -m spacy download en_core_web_sm
```

### 5. Set Up Environment Variables
Create a `.env` file:
```bash
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

## 🚀 Quick Start

### 1. Process a Document
```bash
python main.py process data/pdfs/your_paper.pdf --chunker-type semantic
```

### 2. Extract Ground Truth QA Pairs
```bash
python main.py extract-qa data/pdfs/your_paper.pdf --extractor-type rule_based
```

### 3. Start the API Server
```bash
python main.py api
```

### 4. Query the API
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"q": "What is the main contribution of this paper?", "k": 5}'
```

## 📖 Usage Guide

### CLI Commands

#### Process Documents
```bash
# Process with semantic chunking (recommended)
python main.py process paper.pdf --chunker-type semantic

# Process with fixed-size chunking
python main.py process paper.pdf --chunker-type fixed

# Process with recursive chunking
python main.py process paper.pdf --chunker-type recursive
```

#### Extract QA Pairs
```bash
# Rule-based extraction (fast, basic quality)
python main.py extract-qa paper.pdf --extractor-type rule_based

# LLM-based extraction (slower, higher quality)
python main.py extract-qa paper.pdf --extractor-type llm_based
```

#### Run Benchmarks
```bash
python main.py benchmark --ground-truth-file qa_pairs.json --output-dir results
```

### API Usage

#### Index a Document
```bash
curl -X POST "http://localhost:8000/index" \
  -H "Content-Type: application/json" \
  -d '{"pdf_path": "data/pdfs/paper.pdf", "chunker_type": "semantic"}'
```

#### Query with Multiple Retrieval Methods
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "q": "What methodology was used in this study?",
    "k": 10,
    "retrieval_methods": ["contextual", "bm25", "tfidf"],
    "use_reranking": true
  }'
```

#### Check Health Status
```bash
curl "http://localhost:8000/health"
```

### Python API

```python
from src import (
    ChunkerFactory, EmbedderFactory, 
    RetrieverFactory, VectorStoreFactory,
    pdf_factory, BenchmarkManager
)

# Process document
document = pdf_factory.process_with_fallback("paper.pdf")

# Create chunks
chunker = ChunkerFactory.create_chunker("semantic", ChunkingConfig())
chunks = chunker.chunk(document)

# Create embeddings
embedder = EmbedderFactory.create_embedder("contextual", EmbeddingConfig())
embeddings = embedder.embed_chunks(chunks, document)

# Setup vector store
vector_store = VectorStoreFactory.create_vector_store(VectorStoreConfig())
vector_store.add_vectors(embeddings, chunks)

# Search
query_embedding = embedder.embed_single("What is the main result?")
results = vector_store.search(query_embedding, top_k=5)
```

## ⚙️ Configuration

Edit `config/config.yaml` to customize:

```yaml
# LLM Providers
llm:
  providers:
    - provider: "openai"
      model_name: "gpt-3.5-turbo"
      api_key: "${OPENAI_API_KEY}"
    - provider: "anthropic"
      model_name: "claude-3-haiku-20240307"
      api_key: "${ANTHROPIC_API_KEY}"

# Embedding Settings
embeddings:
  model_name: "all-MiniLM-L6-v2"
  batch_size: 32
  context_window_size: 2000

# Chunking Parameters
chunking:
  chunk_size: 512
  chunk_overlap: 50
  semantic_threshold: 0.3

# Vector Store
vector_store:
  backend: "faiss"  # or "chroma"
  metric: "cosine"
```

## 📊 Benchmarking

### Running Benchmarks
```bash
python main.py benchmark \
  --ground-truth-file data/ground_truth/paper_qa_pairs.json \
  --output-dir data/benchmarks
```

### Metrics Evaluated
- **Latency**: Retrieval, embedding, and generation times
- **Semantic Similarity**: Cosine similarity between generated and ground truth answers
- **ROUGE Scores**: ROUGE-1, ROUGE-2, ROUGE-L
- **BLEU Score**: N-gram overlap metric
- **Retrieval Performance**: Recall@K, Mean Reciprocal Rank

### Sample Benchmark Report
```markdown
## Summary Statistics
Total Queries Evaluated: 15

## Answer Quality Analysis
- Average Cosine Similarity: 0.8234
- Average ROUGE-1: 0.7543
- Average ROUGE-2: 0.6234
- Average ROUGE-L: 0.7123

## Retrieval Performance
### Average Recall@K by Method
| method    | recall_at_1 | recall_at_3 | recall_at_5 |
|-----------|-------------|-------------|-------------|
| contextual| 0.7333      | 0.8667      | 0.9333      |
| bm25      | 0.6000      | 0.7333      | 0.8000      |
| tfidf     | 0.5333      | 0.6667      | 0.7333      |
```

## 🏗️ Architecture

### System Components

1. **Processing Layer**: PDF processing, QA extraction, chunking
2. **Embedding Layer**: Contextual embeddings with document context
3. **Retrieval Layer**: Multiple retrieval methods (contextual, BM25, TF-IDF)
4. **Generation Layer**: Flexible LLM integration with fallback
5. **API Layer**: RESTful endpoints with OpenAPI spec
6. **Evaluation Layer**: Comprehensive benchmarking system

### Contextual Retrieval Implementation

Following Anthropic's approach, each chunk is enhanced with:
- Document title for high-level context
- Surrounding text for semantic understanding
- Page information for citation
- Metadata for filtering and analysis

## 🧪 Testing

### Run Unit Tests
```bash
pytest tests/
```

### Run Integration Tests
```bash
pytest tests/integration/
```

### Test API Endpoints
```bash
# Start server
python main.py api

# Run API tests
python -m pytest tests/api/
```

## 🔧 Development

### Code Style
```bash
# Format code
black src/

# Lint code
flake8 src/

# Type checking
mypy src/
```

### Adding New Components

1. **New Chunker**: Extend `BaseChunker` in `src/core/chunker.py`
2. **New Retriever**: Extend `BaseRetriever` in `src/retrievers/baseline_retrievers.py`
3. **New LLM Provider**: Extend `BaseLLMClient` in `src/llm/llm_client.py`
4. **New Vector Store**: Extend `BaseVectorStore` in `src/retrievers/vector_store.py`

### Factory Pattern Usage
```python
# Create new chunker
chunker = ChunkerFactory.create_chunker("your_type", config)

# Register new type
ChunkerFactory.chunkers["your_type"] = YourChunkerClass
```

## 📁 Project Structure

```
contextual-rag-pipeline/
├── src/
│   ├── core/                 # Core processing logic
│   │   ├── chunker.py       # Document chunking strategies
│   │   └── qa_extractor.py  # Ground truth QA extraction
│   ├── embeddings/           # Embedding systems
│   │   └── contextual_embeddings.py
│   ├── retrievers/          # Retrieval methods
│   │   ├── baseline_retrievers.py
│   │   └── vector_store.py
│   ├── llm/                 # LLM integration
│   │   └── llm_client.py
│   ├── api/                 # REST API
│   │   └── rag_api.py
│   ├── evaluation/          # Benchmarking
│   │   └── benchmark.py
│   └── utils/               # Utilities
│       └── pdf_processor.py
├── config/                  # Configuration files
├── data/                    # Data directories
│   ├── pdfs/
│   ├── ground_truth/
│   └── vector_store/
├── tests/                   # Test files
├── docs/                    # Documentation
├── main.py                  # CLI entry point
└── requirements.txt         # Dependencies
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Anthropic** for the Contextual Retrieval approach
- **Sentence Transformers** for embedding models
- **FAISS** for efficient vector similarity search
- **FastAPI** for the web framework
- **OpenAI** and **Anthropic** for LLM services

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation in `docs/`
- Review the configuration examples in `config/`

---

**Built with ❤️ for the research community**
