"""
Main entry point for the Contextual RAG Pipeline.
Provides CLI interface for processing documents and running benchmarks.
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src import (
    ChunkerFactory, ChunkingConfig,
    QAExtractorFactory, GroundTruthManager,
    EmbedderFactory, EmbeddingConfig,
    LLMManager, LLMConfig,
    RetrieverFactory,
    VectorStoreFactory, VectorStoreConfig,
    pdf_factory, BenchmarkManager
)

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        return {}


def process_document_command(args):
    """Process a document and create chunks."""
    config = load_config(args.config)
    
    # Process PDF
    logger.info(f"Processing PDF: {args.pdf_path}")
    document = pdf_factory.process_with_fallback(Path(args.pdf_path))
    
    # Create chunks
    chunking_config = ChunkingConfig(**config.get('chunking', {}))
    chunker = ChunkerFactory.create_chunker(args.chunker_type, chunking_config)
    chunks = chunker.chunk(document)
    
    logger.info(f"Created {len(chunks)} chunks using {args.chunker_type} chunking")
    
    # Save chunks info
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    chunks_file = output_path / f"{Path(args.pdf_path).stem}_chunks.json"
    import json
    with open(chunks_file, 'w') as f:
        json.dump([{
            'chunk_id': chunk.chunk_id,
            'text': chunk.text,
            'page_number': chunk.page_number,
            'metadata': chunk.metadata
        } for chunk in chunks], f, indent=2)
    
    logger.info(f"Chunks saved to {chunks_file}")


def extract_qa_command(args):
    """Extract QA pairs from document."""
    config = load_config(args.config)
    
    # Process PDF
    logger.info(f"Processing PDF for QA extraction: {args.pdf_path}")
    document = pdf_factory.process_with_fallback(Path(args.pdf_path))
    
    # Create QA extractor
    if args.extractor_type == "llm_based":
        # Initialize LLM manager
        llm_configs = []
        for llm_config in config.get('llm', {}).get('providers', []):
            llm_configs.append(LLMConfig(**llm_config))
        
        llm_manager = LLMManager(llm_configs)
        extractor = QAExtractorFactory.create_extractor("llm_based", llm_manager)
    else:
        extractor = QAExtractorFactory.create_extractor("rule_based")
    
    # Extract QA pairs
    logger.info(f"Extracting QA pairs using {args.extractor_type}")
    qa_pairs = extractor.extract_qa_pairs(document)
    
    # Save QA pairs
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    ground_truth_manager = GroundTruthManager(output_path)
    qa_file = ground_truth_manager.save_qa_pairs(
        qa_pairs, 
        f"{Path(args.pdf_path).stem}_qa_pairs.json"
    )
    
    logger.info(f"Extracted {len(qa_pairs)} QA pairs saved to {qa_file}")
    
    # Validate QA pairs
    if ground_truth_manager.validate_qa_pairs(qa_pairs, min_count=10):
        logger.info("QA pairs validation passed")
    else:
        logger.warning("QA pairs validation failed")


def run_api_command(args):
    """Run the REST API server."""
    import uvicorn
    from src.api.rag_api import app
    
    config = load_config(args.config)
    api_config = config.get('api', {})
    
    logger.info(f"Starting API server on {api_config.get('host', '0.0.0.0')}:{api_config.get('port', 8000)}")
    uvicorn.run(
        app,
        host=api_config.get('host', '0.0.0.0'),
        port=api_config.get('port', 8000),
        debug=api_config.get('debug', False)
    )


def run_benchmark_command(args):
    """Run benchmarks on processed document."""
    config = load_config(args.config)
    
    # Initialize RAG pipeline
    from src.api.rag_api import RAGPipeline
    
    # Setup LLM configs
    llm_configs = []
    for llm_config in config.get('llm', {}).get('providers', []):
        llm_configs.append(LLMConfig(**llm_config))
    
    # Create pipeline
    pipeline = RAGPipeline()
    pipeline.initialize(llm_configs)
    
    # Process document if needed
    if args.pdf_path:
        logger.info(f"Processing document for benchmark: {args.pdf_path}")
        pipeline.process_document(args.pdf_path, args.chunker_type)
    
    # Run benchmark
    benchmark_manager = BenchmarkManager(pipeline)
    results = benchmark_manager.run_full_benchmark(
        args.ground_truth_file,
        args.output_dir
    )
    
    logger.info("Benchmark completed:")
    for key, value in results.items():
        logger.info(f"  {key}: {value}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Contextual RAG Pipeline CLI")
    parser.add_argument("--config", default="config/config.yaml", help="Configuration file path")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Process document command
    process_parser = subparsers.add_parser("process", help="Process a PDF document")
    process_parser.add_argument("pdf_path", help="Path to PDF file")
    process_parser.add_argument("--chunker-type", default="semantic", 
                               choices=["fixed", "semantic", "recursive"],
                               help="Chunking strategy")
    process_parser.add_argument("--output-dir", default="data/processed", 
                               help="Output directory")
    
    # Extract QA command
    qa_parser = subparsers.add_parser("extract-qa", help="Extract QA pairs from document")
    qa_parser.add_argument("pdf_path", help="Path to PDF file")
    qa_parser.add_argument("--extractor-type", default="rule_based",
                          choices=["rule_based", "llm_based"],
                          help="QA extraction method")
    qa_parser.add_argument("--output-dir", default="data/ground_truth",
                          help="Output directory")
    
    # Run API command
    api_parser = subparsers.add_parser("api", help="Run REST API server")
    
    # Run benchmark command
    benchmark_parser = subparsers.add_parser("benchmark", help="Run benchmarks")
    benchmark_parser.add_argument("--pdf-path", help="Path to PDF file (optional)")
    benchmark_parser.add_argument("--ground-truth-file", required=True,
                                 help="Ground truth QA pairs file")
    benchmark_parser.add_argument("--chunker-type", default="semantic",
                                 choices=["fixed", "semantic", "recursive"],
                                 help="Chunking strategy")
    benchmark_parser.add_argument("--output-dir", default="data/benchmarks",
                                 help="Output directory")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    try:
        if args.command == "process":
            process_document_command(args)
        elif args.command == "extract-qa":
            extract_qa_command(args)
        elif args.command == "api":
            run_api_command(args)
        elif args.command == "benchmark":
            run_benchmark_command(args)
        else:
            parser.print_help()
            sys.exit(1)
    except Exception as e:
        logger.error(f"Command failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
