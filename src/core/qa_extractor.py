"""
Ground Truth QA Pair Extraction System.
Extracts question-answer pairs from research papers with span annotations.
"""

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nltk
from sentence_transformers import SentenceTransformer
import spacy

from ..utils.pdf_processor import ProcessedDocument

logger = logging.getLogger(__name__)


@dataclass
class QAPair:
    """Represents a question-answer pair with metadata."""
    question: str
    answer: str
    page: int
    span_start: int
    span_end: int
    context: str
    difficulty: str = "medium"  # easy, medium, hard
    category: str = "general"   # methodology, results, conclusion, etc.


class BaseQAExtractor(ABC):
    """Abstract base class for QA extractors."""
    
    @abstractmethod
    def extract_qa_pairs(self, document: ProcessedDocument) -> List[QAPair]:
        """Extract QA pairs from a processed document."""
        pass


class RuleBasedQAExtractor(BaseQAExtractor):
    """Rule-based QA extractor using patterns and heuristics."""
    
    def __init__(self):
        self.nlp = None
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found, using basic pattern matching")
        
        # Patterns for identifying potential QA content
        self.question_patterns = [
            r"(?:what|how|why|when|where|which|who)\s+.*\?",
            r".*\?",
            r"(?:does|do|did|can|could|would|should|is|are|was|were)\s+.*\?",
        ]
        
        self.answer_indicators = [
            "the answer is",
            "the result is",
            "we found that",
            "our results show",
            "the study found",
            "according to",
            "based on",
            "the data suggests",
            "we conclude that",
            "in conclusion",
        ]
    
    def extract_qa_pairs(self, document: ProcessedDocument) -> List[QAPair]:
        """Extract QA pairs using rule-based patterns."""
        qa_pairs = []
        
        for page in document.pages:
            text = page["combined"]
            page_num = page["page_number"]
            
            # Find questions in the text
            questions = self._find_questions(text)
            
            for question_info in questions:
                question, start_pos = question_info
                
                # Find potential answer context
                answer_context = self._find_answer_context(text, start_pos)
                
                if answer_context:
                    # Extract answer from context
                    answer = self._extract_answer(answer_context)
                    
                    if answer and len(answer) > 10:  # Minimum answer length
                        qa_pair = QAPair(
                            question=question,
                            answer=answer,
                            page=page_num,
                            span_start=start_pos,
                            span_end=start_pos + len(question),
                            context=answer_context,
                            difficulty=self._assess_difficulty(question, answer),
                            category=self._categorize_qa(question, answer)
                        )
                        qa_pairs.append(qa_pair)
        
        return qa_pairs
    
    def _find_questions(self, text: str) -> List[Tuple[str, int]]:
        """Find questions in text using patterns."""
        questions = []
        
        for pattern in self.question_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                question = match.group().strip()
                if len(question) > 10:  # Minimum question length
                    questions.append((question, match.start()))
        
        return questions
    
    def _find_answer_context(self, text: str, question_start: int) -> Optional[str]:
        """Find context around a question that likely contains the answer."""
        # Look in the text following the question
        text_after = text[question_start:]
        
        # Split into sentences and look for answer indicators
        sentences = re.split(r'[.!?]+', text_after)
        
        # Look in the next few sentences for answer indicators
        for i, sentence in enumerate(sentences[:5]):  # Check next 5 sentences
            if any(indicator in sentence.lower() for indicator in self.answer_indicators):
                # Return a window of sentences around this one
                start_idx = max(0, i - 1)
                end_idx = min(len(sentences), i + 3)
                context = '. '.join(sentences[start_idx:end_idx]).strip()
                return context
        
        # If no explicit indicators, return the next few sentences
        if len(sentences) > 1:
            context = '. '.join(sentences[1:4]).strip()
            return context if len(context) > 20 else None
        
        return None
    
    def _extract_answer(self, context: str) -> Optional[str]:
        """Extract the most likely answer from context."""
        # Look for sentences with answer indicators
        sentences = re.split(r'[.!?]+', context)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if any(indicator in sentence.lower() for indicator in self.answer_indicators):
                return sentence
        
        # If no indicators found, return the longest sentence
        if sentences:
            return max(sentences, key=len).strip()
        
        return context[:200]  # Fallback to first 200 chars
    
    def _assess_difficulty(self, question: str, answer: str) -> str:
        """Assess difficulty level of QA pair."""
        # Simple heuristic based on length and complexity
        total_length = len(question) + len(answer)
        
        if total_length < 100:
            return "easy"
        elif total_length < 300:
            return "medium"
        else:
            return "hard"
    
    def _categorize_qa(self, question: str, answer: str) -> str:
        """Categorize QA pair by topic."""
        text = (question + " " + answer).lower()
        
        if any(word in text for word in ["method", "approach", "technique", "procedure"]):
            return "methodology"
        elif any(word in text for word in ["result", "finding", "outcome", "data"]):
            return "results"
        elif any(word in text for word in ["conclusion", "summary", "final"]):
            return "conclusion"
        elif any(word in text for word in ["introduction", "background", "overview"]):
            return "introduction"
        else:
            return "general"


class LLMBasedQAExtractor(BaseQAExtractor):
    """LLM-based QA extractor for higher quality pairs."""
    
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.system_prompt = """
        You are an expert at extracting high-quality question-answer pairs from academic research papers.
        
        For each section of the paper, identify:
        1. Important questions that readers might ask
        2. Clear, concise answers based on the text
        
        Guidelines:
        - Questions should be natural and specific
        - Answers should be directly supported by the text
        - Include a variety of difficulty levels
        - Cover different aspects: methodology, results, conclusions
        - Each QA pair should be self-contained
        
        Return your response as a JSON array of objects with this format:
        {
            "question": "...",
            "answer": "...",
            "difficulty": "easy|medium|hard",
            "category": "methodology|results|conclusion|introduction|general"
        }
        """
    
    def extract_qa_pairs(self, document: ProcessedDocument) -> List[QAPair]:
        """Extract QA pairs using LLM generation."""
        qa_pairs = []
        
        # Process document in chunks to avoid context limits
        chunk_size = 2000
        text = document.full_text
        
        for i in range(0, len(text), chunk_size):
            chunk = text[i:i + chunk_size]
            
            try:
                # Generate QA pairs for this chunk
                prompt = f"""
                Document chunk:
                {chunk}
                
                Extract 3-5 high-quality question-answer pairs from this text.
                """
                
                response = self.llm_client.generate_response(
                    prompt=prompt,
                    system_prompt=self.system_prompt,
                    max_tokens=1000
                )
                
                # Parse the response
                chunk_qa_pairs = self._parse_llm_response(response)
                
                # Add page and span information
                for qa_data in chunk_qa_pairs:
                    qa_pair = QAPair(
                        question=qa_data["question"],
                        answer=qa_data["answer"],
                        page=self._find_page_for_text(document, chunk),
                        span_start=i,
                        span_end=i + len(chunk),
                        context=chunk,
                        difficulty=qa_data.get("difficulty", "medium"),
                        category=qa_data.get("category", "general")
                    )
                    qa_pairs.append(qa_pair)
                    
            except Exception as e:
                logger.error(f"Error extracting QA pairs with LLM: {e}")
                continue
        
        return qa_pairs
    
    def _parse_llm_response(self, response: str) -> List[Dict]:
        """Parse LLM response into structured QA data."""
        try:
            # Try to parse as JSON
            if response.strip().startswith('['):
                return json.loads(response)
            elif '```json' in response:
                json_start = response.find('```json') + 7
                json_end = response.find('```', json_start)
                return json.loads(response[json_start:json_end])
            else:
                # Fallback: try to extract JSON-like structure
                json_match = re.search(r'\[.*\]', response, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM response as JSON")
        
        return []
    
    def _find_page_for_text(self, document: ProcessedDocument, text: str) -> int:
        """Find which page contains the given text."""
        for page in document.pages:
            if text[:100] in page["combined"]:
                return page["page_number"]
        return 1


class QAExtractorFactory:
    """Factory for creating QA extractors."""
    
    @staticmethod
    def create_extractor(extractor_type: str, llm_client=None) -> BaseQAExtractor:
        """Create a QA extractor of the specified type."""
        if extractor_type == "rule_based":
            return RuleBasedQAExtractor()
        elif extractor_type == "llm_based":
            if llm_client is None:
                raise ValueError("LLM client required for LLM-based extractor")
            return LLMBasedQAExtractor(llm_client)
        else:
            raise ValueError(f"Unknown extractor type: {extractor_type}")


class GroundTruthManager:
    """Manager for handling ground truth QA pairs."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def save_qa_pairs(self, qa_pairs: List[QAPair], filename: str) -> Path:
        """Save QA pairs to JSON file."""
        output_path = self.output_dir / filename
        
        # Convert to serializable format
        qa_data = [asdict(qa) for qa in qa_pairs]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(qa_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(qa_pairs)} QA pairs to {output_path}")
        return output_path
    
    def load_qa_pairs(self, filename: str) -> List[QAPair]:
        """Load QA pairs from JSON file."""
        input_path = self.output_dir / filename
        
        if not input_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {input_path}")
        
        with open(input_path, 'r', encoding='utf-8') as f:
            qa_data = json.load(f)
        
        # Convert back to QAPair objects
        qa_pairs = [QAPair(**qa) for qa in qa_data]
        
        logger.info(f"Loaded {len(qa_pairs)} QA pairs from {input_path}")
        return qa_pairs
    
    def validate_qa_pairs(self, qa_pairs: List[QAPair], min_count: int = 10) -> bool:
        """Validate QA pairs meet requirements."""
        if len(qa_pairs) < min_count:
            logger.error(f"Insufficient QA pairs: {len(qa_pairs)} < {min_count}")
            return False
        
        # Check for required fields
        for i, qa in enumerate(qa_pairs):
            if not qa.question or not qa.answer:
                logger.error(f"QA pair {i} missing question or answer")
                return False
            
            if qa.page < 1:
                logger.error(f"QA pair {i} has invalid page number: {qa.page}")
                return False
        
        logger.info(f"Validation passed: {len(qa_pairs)} QA pairs")
        return True
