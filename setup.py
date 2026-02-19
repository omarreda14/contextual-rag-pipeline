"""
Setup script for Contextual RAG Pipeline.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="contextual-rag-pipeline",
    version="1.0.0",
    author="Contextual RAG Team",
    author_email="team@contextual-rag.com",
    description="A Contextual Retrieval-Augmented Generation pipeline for research papers",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/contextual-rag/pipeline",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-asyncio>=0.21.1",
            "black>=23.11.0",
            "flake8>=6.1.0",
            "mypy>=1.7.1",
        ],
        "docs": [
            "sphinx>=5.0.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "contextual-rag=main:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.md"],
    },
    keywords=[
        "rag",
        "retrieval-augmented-generation",
        "contextual-retrieval",
        "question-answering",
        "research-papers",
        "embeddings",
        "vector-search",
        "nlp",
        "machine-learning",
    ],
    project_urls={
        "Bug Reports": "https://github.com/contextual-rag/pipeline/issues",
        "Source": "https://github.com/contextual-rag/pipeline",
        "Documentation": "https://contextual-rag-pipeline.readthedocs.io/",
    },
)
