"""
PDF Processing Module for extracting text and metadata from research papers.
Supports multiple PDF libraries for robust extraction.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pdfplumber
import PyPDF2
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a chunk of text with metadata."""
    text: str
    page_number: int
    chunk_id: str
    span_start: int
    span_end: int
    metadata: Dict[str, any]


@dataclass
class ProcessedDocument:
    """Represents a fully processed PDF document."""
    title: str
    pages: List[Dict[str, any]]
    full_text: str
    metadata: Dict[str, any]
    chunks: List[DocumentChunk]


class PDFProcessor(ABC):
    """Abstract base class for PDF processors."""
    
    @abstractmethod
    def extract_text(self, pdf_path: Path) -> ProcessedDocument:
        """Extract text and metadata from PDF."""
        pass


class PyMuPDFProcessor(PDFProcessor):
    """PDF processor using PyMuPDF (fitz) for high-quality extraction."""
    
    def __init__(self):
        self.name = "PyMuPDF"
    
    def extract_text(self, pdf_path: Path) -> ProcessedDocument:
        """Extract text using PyMuPDF with table detection."""
        try:
            doc = fitz.open(pdf_path)
            pages = []
            full_text_parts = []
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extract text
                text = page.get_text()
                
                # Extract tables
                tables = page.find_tables()
                table_text = ""
                for table in tables:
                    table_data = table.extract()
                    table_text += "\n".join(["\t".join(row) for row in table_data]) + "\n"
                
                page_content = {
                    "page_number": page_num + 1,
                    "text": text,
                    "tables": table_text,
                    "combined": text + "\n" + table_text if table_text else text
                }
                
                pages.append(page_content)
                full_text_parts.append(page_content["combined"])
            
            doc.close()
            
            # Extract title from first page or filename
            title = self._extract_title(pages[0]["text"]) if pages else pdf_path.stem
            
            return ProcessedDocument(
                title=title,
                pages=pages,
                full_text="\n".join(full_text_parts),
                metadata={
                    "processor": self.name,
                    "total_pages": len(pages),
                    "file_path": str(pdf_path)
                },
                chunks=[]  # Will be populated by chunker
            )
            
        except Exception as e:
            logger.error(f"Error processing PDF with PyMuPDF: {e}")
            raise


class PDFPlumberProcessor(PDFProcessor):
    """PDF processor using pdfplumber for detailed extraction."""
    
    def __init__(self):
        self.name = "PDFPlumber"
    
    def extract_text(self, pdf_path: Path) -> ProcessedDocument:
        """Extract text using pdfplumber with table extraction."""
        try:
            pages = []
            full_text_parts = []
            
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    # Extract text
                    text = page.extract_text() or ""
                    
                    # Extract tables
                    tables = page.extract_tables()
                    table_text = ""
                    for table in tables:
                        table_text += "\n".join(["\t".join([str(cell) if cell else "" for cell in row]) 
                                               for row in table]) + "\n"
                    
                    page_content = {
                        "page_number": page_num + 1,
                        "text": text,
                        "tables": table_text,
                        "combined": text + "\n" + table_text if table_text else text
                    }
                    
                    pages.append(page_content)
                    full_text_parts.append(page_content["combined"])
            
            # Extract title
            title = self._extract_title(pages[0]["text"]) if pages else pdf_path.stem
            
            return ProcessedDocument(
                title=title,
                pages=pages,
                full_text="\n".join(full_text_parts),
                metadata={
                    "processor": self.name,
                    "total_pages": len(pages),
                    "file_path": str(pdf_path)
                },
                chunks=[]
            )
            
        except Exception as e:
            logger.error(f"Error processing PDF with PDFPlumber: {e}")
            raise
    
    def _extract_title(self, first_page_text: str) -> str:
        """Extract title from first page text."""
        lines = first_page_text.split('\n')[:5]  # Check first 5 lines
        for line in lines:
            line = line.strip()
            if len(line) > 10 and len(line) < 100:  # Reasonable title length
                # Skip if it looks like a header/footer
                if not any(x in line.lower() for x in ['page', 'chapter', 'section', 'abstract']):
                    return line
        return "Unknown Title"


class PyPDF2Processor(PDFProcessor):
    """Fallback PDF processor using PyPDF2."""
    
    def __init__(self):
        self.name = "PyPDF2"
    
    def extract_text(self, pdf_path: Path) -> ProcessedDocument:
        """Extract text using PyPDF2 (basic extraction)."""
        try:
            pages = []
            full_text_parts = []
            
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    
                    page_content = {
                        "page_number": page_num + 1,
                        "text": text,
                        "tables": "",  # PyPDF2 doesn't extract tables well
                        "combined": text
                    }
                    
                    pages.append(page_content)
                    full_text_parts.append(text)
            
            title = pdf_path.stem  # Fallback to filename
            
            return ProcessedDocument(
                title=title,
                pages=pages,
                full_text="\n".join(full_text_parts),
                metadata={
                    "processor": self.name,
                    "total_pages": len(pages),
                    "file_path": str(pdf_path)
                },
                chunks=[]
            )
            
        except Exception as e:
            logger.error(f"Error processing PDF with PyPDF2: {e}")
            raise


class PDFProcessorFactory:
    """Factory for creating PDF processors with fallback support."""
    
    def __init__(self):
        self.processors = [
            PyMuPDFProcessor(),
            PDFPlumberProcessor(),
            PyPDF2Processor()
        ]
    
    def create_processor(self, preferred: Optional[str] = None) -> PDFProcessor:
        """Get a PDF processor, with optional preference."""
        if preferred:
            for processor in self.processors:
                if processor.name == preferred:
                    return processor
        
        # Return first available processor (PyMuPDF is preferred)
        return self.processors[0]
    
    def process_with_fallback(self, pdf_path: Path) -> ProcessedDocument:
        """Process PDF with automatic fallback to other processors."""
        last_error = None
        
        for processor in self.processors:
            try:
                logger.info(f"Attempting to process PDF with {processor.name}")
                return processor.extract_text(pdf_path)
            except Exception as e:
                logger.warning(f"{processor.name} failed: {e}")
                last_error = e
                continue
        
        raise Exception(f"All PDF processors failed. Last error: {last_error}")


# Global factory instance
pdf_factory = PDFProcessorFactory()
