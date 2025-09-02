from pydantic import BaseModel, HttpUrl, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

class URLRequest(BaseModel):
    """Request model for URL processing"""
    url: HttpUrl = Field(..., description="The URL to process")
    collection_name: Optional[str] = Field(None, description="Name of the collection to store data in")
    
    class Config:
        schema_extra = {
            "example": {
                "url": "https://example.com",
                "collection_name": "my_website_docs"
            }
        }

class ProcessResponse(BaseModel):
    """Response model for URL processing"""
    message: str
    url: str
    collection_name: Optional[str] = None
    status: str
    timestamp: datetime = Field(default_factory=datetime.now)

class ScrapedData(BaseModel):
    """Model for scraped website data"""
    url: str
    title: Optional[str] = None
    content: str
    metadata: Dict[str, Any] = {}
    timestamp: datetime = Field(default_factory=datetime.now)
    word_count: int = 0
    chunks: List[str] = []

class VectorData(BaseModel):
    """Model for vectorized data"""
    text: str
    vector: List[float]
    metadata: Dict[str, Any]
    chunk_id: str
    source_url: str

class QueryRequest(BaseModel):
    """Request model for querying the knowledge base"""
    query: str = Field(..., description="The query string")
    collection_name: Optional[str] = Field(None, description="Collection to search in")
    limit: Optional[int] = Field(5, description="Number of results to return")
    
    class Config:
        schema_extra = {
            "example": {
                "query": "What is machine learning?",
                "collection_name": "my_website_docs",
                "limit": 5
            }
        }

class SearchResult(BaseModel):
    """Model for search results"""
    text: str
    score: float
    metadata: Dict[str, Any]
    source_url: str

class QueryResponse(BaseModel):
    """Response model for queries"""
    query: str
    results: List[SearchResult]
    collection_name: str
    timestamp: datetime = Field(default_factory=datetime.now)

class CollectionInfo(BaseModel):
    """Model for collection information"""
    name: str
    count: int
    metadata: Dict[str, Any] = {}

class AnswerRequest(BaseModel):
    """Request for generated answer using RAG"""
    query: str
    collection_name: Optional[str] = None
    limit: Optional[int] = 5

class AnswerResponse(BaseModel):
    """LLM-generated answer and supporting context"""
    answer: str
    query: str
    contexts: List[SearchResult]
    collection_name: str
    timestamp: datetime = Field(default_factory=datetime.now)