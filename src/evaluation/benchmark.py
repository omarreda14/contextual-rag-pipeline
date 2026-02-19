"""
Benchmarking and Evaluation System for RAG Pipeline.
Measures latency, semantic similarity, and retrieval performance.
"""

import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer

from ..core.qa_extractor import QAPair, GroundTruthManager
from ..embeddings.contextual_embeddings import EmbeddingManager, EmbeddingConfig, EmbedderFactory

logger = logging.getLogger(__name__)


@dataclass
class LatencyMetrics:
    """Latency metrics for different components."""
    retrieval_latency: float
    embedding_latency: float
    answer_generation_latency: float
    total_latency: float
    method: str


@dataclass
class SimilarityMetrics:
    """Similarity metrics between generated and ground truth answers."""
    cosine_similarity: float
    rouge_1: float
    rouge_2: float
    rouge_l: float
    bleu_score: float


@dataclass
class RetrievalMetrics:
    """Retrieval performance metrics."""
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    mean_reciprocal_rank: float
    method: str


@dataclass
class BenchmarkResult:
    """Complete benchmark result for a single query."""
    query: str
    ground_truth_answer: str
    generated_answer: str
    latency_metrics: Dict[str, LatencyMetrics]
    similarity_metrics: SimilarityMetrics
    retrieval_metrics: Dict[str, RetrievalMetrics]
    retrieved_chunks: Dict[str, List[Dict]]


class BenchmarkEvaluator:
    """Evaluator for benchmarking RAG pipeline performance."""
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
        )
    
    def evaluate_latency(self, query_func, query: str, k: int = 10, 
                       methods: List[str] = None) -> Dict[str, LatencyMetrics]:
        """Evaluate latency for different retrieval methods."""
        if methods is None:
            methods = ["contextual", "bm25", "tfidf"]
        
        latency_results = {}
        
        for method in methods:
            # Measure total latency
            start_time = time.time()
            result = query_func(query, k, [method])
            total_latency = time.time() - start_time
            
            # Extract component latencies
            latencies = result.get("latency", {})
            
            latency_metrics = LatencyMetrics(
                retrieval_latency=latencies.get(method, 0.0),
                embedding_latency=latencies.get("contextual", 0.0) if method == "contextual" else 0.0,
                answer_generation_latency=latencies.get("answer_generation", 0.0),
                total_latency=total_latency,
                method=method
            )
            
            latency_results[method] = latency_metrics
        
        return latency_results
    
    def evaluate_similarity(self, generated_answer: str, ground_truth_answer: str) -> SimilarityMetrics:
        """Evaluate semantic similarity between answers."""
        # Compute embeddings
        gen_embedding = self.embedding_model.encode(generated_answer)
        gt_embedding = self.embedding_model.encode(ground_truth_answer)
        
        # Cosine similarity
        cosine_sim = np.dot(gen_embedding, gt_embedding) / (
            np.linalg.norm(gen_embedding) * np.linalg.norm(gt_embedding)
        )
        
        # ROUGE scores
        rouge_scores = self.rouge_scorer.score(ground_truth_answer, generated_answer)
        
        # Simple BLEU score (using n-gram precision)
        bleu_score = self._compute_bleu(generated_answer, ground_truth_answer)
        
        return SimilarityMetrics(
            cosine_similarity=float(cosine_sim),
            rouge_1=rouge_scores['rouge1'].fmeasure,
            rouge_2=rouge_scores['rouge2'].fmeasure,
            rouge_l=rouge_scores['rougeL'].fmeasure,
            bleu_score=bleu_score
        )
    
    def evaluate_retrieval(self, retrieved_chunks: List[Dict], 
                          ground_truth_chunk_ids: List[str],
                          k_values: List[int] = [1, 3, 5, 10]) -> RetrievalMetrics:
        """Evaluate retrieval performance."""
        retrieved_ids = [chunk["chunk_id"] for chunk in retrieved_chunks]
        
        # Calculate recall@k
        recalls = {}
        for k in k_values:
            retrieved_k = retrieved_ids[:k]
            recall = len(set(retrieved_k) & set(ground_truth_chunk_ids)) / len(ground_truth_chunk_ids)
            recalls[f"recall_at_{k}"] = recall
        
        # Calculate Mean Reciprocal Rank
        mrr = 0.0
        for i, chunk_id in enumerate(retrieved_ids):
            if chunk_id in ground_truth_chunk_ids:
                mrr = 1.0 / (i + 1)
                break
        
        return RetrievalMetrics(
            recall_at_1=recalls.get("recall_at_1", 0.0),
            recall_at_3=recalls.get("recall_at_3", 0.0),
            recall_at_5=recalls.get("recall_at_5", 0.0),
            recall_at_10=recalls.get("recall_at_10", 0.0),
            mean_reciprocal_rank=mrr,
            method=""  # Will be set by caller
        )
    
    def _compute_bleu(self, candidate: str, reference: str) -> float:
        """Compute simple BLEU score."""
        candidate_tokens = candidate.lower().split()
        reference_tokens = reference.lower().split()
        
        # Simple 1-gram precision
        candidate_counts = {}
        for token in candidate_tokens:
            candidate_counts[token] = candidate_counts.get(token, 0) + 1
        
        reference_counts = {}
        for token in reference_tokens:
            reference_counts[token] = reference_counts.get(token, 0) + 1
        
        # Count matches
        matches = 0
        for token, count in candidate_counts.items():
            matches += min(count, reference_counts.get(token, 0))
        
        # Precision
        if len(candidate_tokens) == 0:
            return 0.0
        
        return matches / len(candidate_tokens)


class BenchmarkRunner:
    """Runner for executing comprehensive benchmarks."""
    
    def __init__(self, rag_pipeline, ground_truth_manager: GroundTruthManager):
        self.rag_pipeline = rag_pipeline
        self.ground_truth_manager = ground_truth_manager
        self.evaluator = BenchmarkEvaluator()
        self.results: List[BenchmarkResult] = []
    
    def run_benchmark(self, qa_pairs: List[QAPair], 
                     methods: List[str] = None,
                     output_file: Optional[str] = None) -> List[BenchmarkResult]:
        """Run comprehensive benchmark on QA pairs."""
        if methods is None:
            methods = ["contextual", "bm25", "tfidf"]
        
        self.results = []
        
        logger.info(f"Starting benchmark with {len(qa_pairs)} QA pairs")
        
        for i, qa_pair in enumerate(qa_pairs):
            logger.info(f"Processing QA pair {i+1}/{len(qa_pairs)}")
            
            try:
                # Run query
                result = self.rag_pipeline.query(
                    query=qa_pair.question,
                    k=10,
                    retrieval_methods=methods
                )
                
                # Evaluate latency
                latency_metrics = {}
                for method in methods:
                    if method in result["latency"]:
                        latency_metrics[method] = LatencyMetrics(
                            retrieval_latency=result["latency"].get(method, 0.0),
                            embedding_latency=result["latency"].get("contextual", 0.0) if method == "contextual" else 0.0,
                            answer_generation_latency=result["latency"].get("answer_generation", 0.0),
                            total_latency=result["latency"].get("total", 0.0),
                            method=method
                        )
                
                # Evaluate similarity
                similarity_metrics = self.evaluator.evaluate_similarity(
                    result["answer"], qa_pair.answer
                )
                
                # Evaluate retrieval for each method
                retrieval_metrics = {}
                for method in methods:
                    if method in result["all_results"]:
                        # Find ground truth chunk IDs (simplified - using page as proxy)
                        gt_chunk_ids = [f"{method}_{qa_pair.page}"]
                        
                        retrieval_result = self.evaluator.evaluate_retrieval(
                            result["all_results"][method],
                            gt_chunk_ids
                        )
                        retrieval_result.method = method
                        retrieval_metrics[method] = retrieval_result
                
                # Create benchmark result
                benchmark_result = BenchmarkResult(
                    query=qa_pair.question,
                    ground_truth_answer=qa_pair.answer,
                    generated_answer=result["answer"],
                    latency_metrics=latency_metrics,
                    similarity_metrics=similarity_metrics,
                    retrieval_metrics=retrieval_metrics,
                    retrieved_chunks=result["all_results"]
                )
                
                self.results.append(benchmark_result)
                
            except Exception as e:
                logger.error(f"Error processing QA pair {i+1}: {e}")
                continue
        
        # Save results if output file specified
        if output_file:
            self.save_results(output_file)
        
        logger.info(f"Benchmark completed. Processed {len(self.results)} QA pairs")
        return self.results
    
    def generate_report(self, output_file: str) -> str:
        """Generate comprehensive benchmark report."""
        if not self.results:
            return "No benchmark results available"
        
        # Calculate aggregate metrics
        report_lines = []
        report_lines.append("# Contextual RAG Pipeline Benchmark Report\n")
        
        # Summary statistics
        report_lines.append("## Summary Statistics\n")
        report_lines.append(f"Total Queries Evaluated: {len(self.results)}\n")
        
        # Latency analysis
        report_lines.append("## Latency Analysis\n")
        latency_df = self._create_latency_dataframe()
        if not latency_df.empty:
            report_lines.append("### Average Latency by Method (seconds)\n")
            report_lines.append(latency_df.groupby('method')['total_latency'].mean().to_markdown())
            report_lines.append("")
        
        # Similarity analysis
        report_lines.append("## Answer Quality Analysis\n")
        similarity_scores = [r.similarity_metrics for r in self.results]
        if similarity_scores:
            avg_cosine = np.mean([s.cosine_similarity for s in similarity_scores])
            avg_rouge1 = np.mean([s.rouge_1 for s in similarity_scores])
            avg_rouge2 = np.mean([s.rouge_2 for s in similarity_scores])
            avg_rouge_l = np.mean([s.rouge_l for s in similarity_scores])
            
            report_lines.append(f"- **Average Cosine Similarity**: {avg_cosine:.4f}")
            report_lines.append(f"- **Average ROUGE-1**: {avg_rouge1:.4f}")
            report_lines.append(f"- **Average ROUGE-2**: {avg_rouge2:.4f}")
            report_lines.append(f"- **Average ROUGE-L**: {avg_rouge_l:.4f}\n")
        
        # Retrieval analysis
        report_lines.append("## Retrieval Performance\n")
        retrieval_df = self._create_retrieval_dataframe()
        if not retrieval_df.empty:
            report_lines.append("### Average Recall@K by Method\n")
            recall_cols = [col for col in retrieval_df.columns if 'recall_at' in col]
            recall_summary = retrieval_df.groupby('method')[recall_cols].mean()
            report_lines.append(recall_summary.to_markdown())
            report_lines.append("")
            
            report_lines.append("### Mean Reciprocal Rank by Method\n")
            mrr_summary = retrieval_df.groupby('method')['mean_reciprocal_rank'].mean()
            report_lines.append(mrr_summary.to_markdown())
            report_lines.append("")
        
        # Detailed results
        report_lines.append("## Detailed Results\n")
        for i, result in enumerate(self.results):
            report_lines.append(f"### Query {i+1}: {result.query}\n")
            report_lines.append(f"**Ground Truth**: {result.ground_truth_answer}")
            report_lines.append(f"**Generated Answer**: {result.generated_answer}")
            report_lines.append(f"**Cosine Similarity**: {result.similarity_metrics.cosine_similarity:.4f}")
            
            for method, metrics in result.retrieval_metrics.items():
                report_lines.append(f"**{method.upper()} Recall@5**: {metrics.recall_at_5:.4f}")
            
            report_lines.append("")
        
        report_content = "\n".join(report_lines)
        
        # Save report
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        logger.info(f"Benchmark report saved to {output_file}")
        return report_content
    
    def _create_latency_dataframe(self) -> pd.DataFrame:
        """Create DataFrame from latency metrics."""
        data = []
        for result in self.results:
            for method, metrics in result.latency_metrics.items():
                data.append({
                    'query': result.query,
                    'method': method,
                    'retrieval_latency': metrics.retrieval_latency,
                    'embedding_latency': metrics.embedding_latency,
                    'answer_generation_latency': metrics.answer_generation_latency,
                    'total_latency': metrics.total_latency
                })
        return pd.DataFrame(data)
    
    def _create_retrieval_dataframe(self) -> pd.DataFrame:
        """Create DataFrame from retrieval metrics."""
        data = []
        for result in self.results:
            for method, metrics in result.retrieval_metrics.items():
                data.append({
                    'query': result.query,
                    'method': method,
                    'recall_at_1': metrics.recall_at_1,
                    'recall_at_3': metrics.recall_at_3,
                    'recall_at_5': metrics.recall_at_5,
                    'recall_at_10': metrics.recall_at_10,
                    'mean_reciprocal_rank': metrics.mean_reciprocal_rank
                })
        return pd.DataFrame(data)
    
    def save_results(self, output_file: str):
        """Save benchmark results to JSON file."""
        results_data = []
        for result in self.results:
            result_dict = asdict(result)
            # Convert non-serializable objects
            result_dict['latency_metrics'] = {
                k: asdict(v) for k, v in result.latency_metrics.items()
            }
            result_dict['similarity_metrics'] = asdict(result.similarity_metrics)
            result_dict['retrieval_metrics'] = {
                k: asdict(v) for k, v in result.retrieval_metrics.items()
            }
            results_data.append(result_dict)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Benchmark results saved to {output_file}")


class BenchmarkManager:
    """Manager for running benchmarks and generating reports."""
    
    def __init__(self, rag_pipeline, ground_truth_dir: str = "data/ground_truth"):
        self.rag_pipeline = rag_pipeline
        self.ground_truth_manager = GroundTruthManager(Path(ground_truth_dir))
        self.runner = BenchmarkRunner(rag_pipeline, self.ground_truth_manager)
    
    def run_full_benchmark(self, ground_truth_file: str, 
                          output_dir: str = "data/benchmarks") -> Dict[str, str]:
        """Run full benchmark and generate all reports."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Load ground truth
        qa_pairs = self.ground_truth_manager.load_qa_pairs(ground_truth_file)
        
        # Run benchmark
        results = self.runner.run_benchmark(qa_pairs)
        
        # Generate reports
        timestamp = int(time.time())
        json_file = output_path / f"benchmark_results_{timestamp}.json"
        report_file = output_path / f"benchmark_report_{timestamp}.md"
        
        self.runner.save_results(str(json_file))
        report_content = self.runner.generate_report(str(report_file))
        
        return {
            "results_file": str(json_file),
            "report_file": str(report_file),
            "total_queries": len(results),
            "report_preview": report_content[:1000] + "..." if len(report_content) > 1000 else report_content
        }
