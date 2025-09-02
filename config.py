import os
from typing import List
from pydantic import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    API_TITLE: str = "QA Backend with AI"
    API_VERSION: str = "1.0.0"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    DEBUG: bool = False
    
    # Database Settings
    CHROMA_DB_PATH: str = "./chroma_db"
    DEFAULT_COLLECTION_NAME: str = "default"
    
    # Vectorization Settings
    SENTENCE_TRANSFORMER_MODEL: str = "all-MiniLM-L6-v2"
    # Alternative models:
    # "all-mpnet-base-v2" - Higher quality, slower
    # "multi-qa-MiniLM-L6-cos-v1" - Optimized for Q&A
    # "paraphrase-multilingual-MiniLM-L12-v2" - Multilingual support
    
    # Text Processing Settings
    CHUNK_SIZE: int = 1000  # Words per chunk
    CHUNK_OVERLAP: int = 200  # Overlapping words between chunks
    MIN_CHUNK_SIZE: int = 100  # Minimum chunk size in characters
    
    # Scraping Settings
    REQUEST_TIMEOUT: int = 30  # Seconds
    MAX_RETRIES: int = 3
    USER_AGENT: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    
    # Search Settings
    DEFAULT_SEARCH_LIMIT: int = 5
    MAX_SEARCH_LIMIT: int = 50
    SIMILARITY_THRESHOLD: float = 0.5  # Minimum similarity score
    
    # CORS Settings
    CORS_ORIGINS: List[str] = ["*"]  # Configure for production
    CORS_METHODS: List[str] = ["*"]
    CORS_HEADERS: List[str] = ["*"]
    
    # Logging Settings
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Performance Settings
    MAX_CONCURRENT_REQUESTS: int = 10
    CACHE_SIZE: int = 1000  # Number of embeddings to cache
    
    # Security Settings (for production)
    API_KEY: str = ""  # Set this for API key authentication
    RATE_LIMIT_PER_MINUTE: int = 100
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Create global settings instance
settings = Settings()

# Model configurations for different use cases
MODEL_CONFIGS = {
    "fast": {
        "model_name": "all-MiniLM-L6-v2",
        "description": "Fast and efficient, good for general use"
    },
    "quality": {
        "model_name": "all-mpnet-base-v2", 
        "description": "Higher quality embeddings, slower processing"
    },
    "qa_optimized": {
        "model_name": "multi-qa-MiniLM-L6-cos-v1",
        "description": "Optimized for question-answering tasks"
    },
    "multilingual": {
        "model_name": "paraphrase-multilingual-MiniLM-L12-v2",
        "description": "Supports multiple languages"
    }
}

# Supported content types for scraping
SUPPORTED_CONTENT_TYPES = [
    "text/html",
    "application/xhtml+xml",
    "text/plain"
]

# HTML elements to remove during scraping
ELEMENTS_TO_REMOVE = [
    "script",
    "style", 
    "nav",
    "footer",
    "header",
    "aside",
    "advertisement",
    ".ad",
    ".ads",
    ".advertisement"
]

# Content selectors (in order of preference)
CONTENT_SELECTORS = [
    "main",
    "article", 
    '[role="main"]',
    ".content",
    ".main-content",
    "#content",
    "#main",
    ".post-content",
    ".entry-content",
    ".article-content",
    ".page-content"
]