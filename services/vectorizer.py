from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Any
import logging
import hashlib
from datetime import datetime

from models.schemas import ScrapedData, VectorData

logger = logging.getLogger(__name__)

class VectorizerService:
    """Service for vectorizing text content using sentence transformers"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the vectorizer service
        
        Args:
            model_name: Name of the sentence transformer model to use
                       Popular options:
                       - "all-MiniLM-L6-v2" (default, fast and good quality)
                       - "all-mpnet-base-v2" (higher quality, slower)
                       - "multi-qa-MiniLM-L6-cos-v1" (optimized for QA)
        """
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model"""
        try:
            logger.info(f"Loading sentence transformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {str(e)}")
            raise Exception(f"Failed to initialize vectorizer: {str(e)}")
    
    async def vectorize_content(self, scraped_data: ScrapedData) -> List[VectorData]:
        """
        Vectorize scraped content into embeddings
        
        Args:
            scraped_data: ScrapedData object containing text content
            
        Returns:
            List of VectorData objects with embeddings
        """
        try:
            vector_data_list = []
            
            # If we have chunks, vectorize each chunk
            if scraped_data.chunks:
                texts_to_vectorize = scraped_data.chunks
            else:
                # Fall back to splitting the content
                texts_to_vectorize = self._split_text(scraped_data.content)
            
            logger.info(f"Vectorizing {len(texts_to_vectorize)} text chunks")
            
            # Generate embeddings for all texts at once (more efficient)
            embeddings = self.model.encode(
                texts_to_vectorize,
                convert_to_numpy=True,
                show_progress_bar=True if len(texts_to_vectorize) > 10 else False
            )
            
            # Create VectorData objects
            for i, (text, embedding) in enumerate(zip(texts_to_vectorize, embeddings)):
                chunk_id = self._generate_chunk_id(scraped_data.url, text, i)
                
                # Prepare metadata for this chunk
                chunk_metadata = {
                    'source_url': scraped_data.url,
                    'title': scraped_data.title,
                    'chunk_index': i,
                    'chunk_id': chunk_id,
                    'word_count': len(text.split()),
                    'char_count': len(text),
                    'timestamp': datetime.now().isoformat(),
                    'model_name': self.model_name
                }
                
                # Add original metadata
                chunk_metadata.update(scraped_data.metadata)
                
                vector_data = VectorData(
                    text=text,
                    vector=embedding.tolist(),
                    metadata=chunk_metadata,
                    chunk_id=chunk_id,
                    source_url=scraped_data.url
                )
                
                vector_data_list.append(vector_data)
            
            logger.info(f"Successfully vectorized {len(vector_data_list)} chunks")
            return vector_data_list
            
        except Exception as e:
            logger.error(f"Error vectorizing content: {str(e)}")
            raise Exception(f"Vectorization failed: {str(e)}")
    
    async def vectorize_query(self, query: str) -> List[float]:
        """
        Vectorize a query string
        
        Args:
            query: The query string to vectorize
            
        Returns:
            List of floats representing the query embedding
        """
        try:
            logger.info(f"Vectorizing query: {query[:100]}...")
            
            # Generate embedding for the query
            embedding = self.model.encode([query], convert_to_numpy=True)[0]
            
            return embedding.tolist()
            
        except Exception as e:
            logger.error(f"Error vectorizing query: {str(e)}")
            raise Exception(f"Query vectorization failed: {str(e)}")
    
    def _split_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """
        Split text into chunks if no chunks are provided
        
        Args:
            text: Text to split
            chunk_size: Maximum number of words per chunk
            overlap: Number of overlapping words between chunks
            
        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []
        
        words = text.split()
        if len(words) <= chunk_size:
            return [text]
        
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            if len(chunk_text.strip()) > 50:  # Only add substantial chunks
                chunks.append(chunk_text.strip())
        
        return chunks
    
    def _generate_chunk_id(self, url: str, text: str, index: int) -> str:
        """
        Generate a unique ID for a text chunk
        
        Args:
            url: Source URL
            text: Text content
            index: Chunk index
            
        Returns:
            Unique chunk ID
        """
        content_hash = hashlib.md5(f"{url}_{text}_{index}".encode()).hexdigest()
        return f"chunk_{content_hash[:8]}_{index}"
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by the current model
        
        Returns:
            Dimension of the embedding vectors
        """
        return self.model.get_sentence_embedding_dimension()
    
    async def vectorize_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Vectorize a batch of texts
        
        Args:
            texts: List of texts to vectorize
            
        Returns:
            List of embedding vectors
        """
        try:
            logger.info(f"Vectorizing batch of {len(texts)} texts")
            
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 10
            )
            
            return [embedding.tolist() for embedding in embeddings]
            
        except Exception as e:
            logger.error(f"Error in batch vectorization: {str(e)}")
            raise Exception(f"Batch vectorization failed: {str(e)}")
    
    def calculate_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score
        """
        try:
            v1 = np.array(vec1)
            v2 = np.array(vec2)
            
            # Calculate cosine similarity
            similarity = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error calculating similarity: {str(e)}")
            return 0.0