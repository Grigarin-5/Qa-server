import re
import hashlib
import logging
from urllib.parse import urlparse, urljoin
from typing import List, Dict, Any, Optional
from datetime import datetime
import validators

logger = logging.getLogger(__name__)

def validate_url(url: str) -> bool:
    """Validate if a URL is properly formatted and accessible"""
    try:
        return validators.url(url)
    except Exception:
        return False

def clean_url(url: str) -> str:
    """Clean and normalize URL"""
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    
    # Remove trailing slash
    url = url.rstrip('/')
    
    return url

def extract_domain(url: str) -> str:
    """Extract domain from URL"""
    try:
        parsed = urlparse(url)
        return parsed.netloc
    except Exception:
        return ""

def generate_collection_name(url: str) -> str:
    """Generate a collection name from URL"""
    domain = extract_domain(url)
    
    # Clean domain name
    clean_domain = re.sub(r'[^\w\-_]', '_', domain)
    clean_domain = re.sub(r'_+', '_', clean_domain)
    clean_domain = clean_domain.strip('_')
    
    # Add timestamp to make it unique
    timestamp = datetime.now().strftime("%Y%m%d")
    
    return f"{clean_domain}_{timestamp}"

def calculate_text_stats(text: str) -> Dict[str, Any]:
    """Calculate statistics for text content"""
    if not text:
        return {
            'word_count': 0,
            'char_count': 0,
            'sentence_count': 0,
            'paragraph_count': 0,
            'avg_words_per_sentence': 0
        }
    
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    paragraphs = text.split('\n\n')
    
    word_count = len(words)
    sentence_count = len([s for s in sentences if s.strip()])
    
    return {
        'word_count': word_count,
        'char_count': len(text),
        'sentence_count': sentence_count,
        'paragraph_count': len(paragraphs),
        'avg_words_per_sentence': word_count / max(sentence_count, 1)
    }

def clean_text(text: str) -> str:
    """Clean and normalize text content"""
    if not text:
        return ""
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\"\'\/]', ' ', text)
    
    # Remove excessive punctuation
    text = re.sub(r'\.{3,}', '...', text)
    text = re.sub(r'[!]{2,}', '!', text)
    text = re.sub(r'[?]{2,}', '?', text)
    
    return text.strip()

def create_text_hash(text: str) -> str:
    """Create a hash for text content"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences"""
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]

def extract_keywords(text: str, min_length: int = 3, max_keywords: int = 10) -> List[str]:
    """Extract keywords from text (simple implementation)"""
    if not text:
        return []
    
    # Remove common stop words (basic list)
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
        'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
        'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
        'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 
        'they', 'them', 'their', 'there', 'where', 'when', 'what', 'how', 'why'
    }
    
    words = re.findall(r'\b\w+\b', text.lower())
    keywords = []
    
    word_count = {}
    for word in words:
        if len(word) >= min_length and word not in stop_words:
            word_count[word] = word_count.get(word, 0) + 1
    
    # Sort by frequency and take top keywords
    sorted_words = sorted(word_count.items(), key=lambda x: x[1], reverse=True)
    keywords = [word for word, count in sorted_words[:max_keywords]]
    
    return keywords

def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format"""
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f} {size_names[i]}"

def is_valid_content_type(content_type: str) -> bool:
    """Check if content type is supported for processing"""
    supported_types = [
        'text/html',
        'application/xhtml+xml',
        'text/plain'
    ]
    
    return any(supported in content_type.lower() for supported in supported_types)

def create_chunks_with_overlap(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    min_chunk_size: int = 100
) -> List[Dict[str, Any]]:
    """Create text chunks with metadata"""
    if not text:
        return []
    
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunk_text = ' '.join(chunk_words)
        
        if len(chunk_text) >= min_chunk_size:
            chunk_info = {
                'text': chunk_text,
                'start_word': i,
                'end_word': min(i + chunk_size, len(words)),
                'word_count': len(chunk_words),
                'char_count': len(chunk_text),
                'chunk_index': len(chunks)
            }
            chunks.append(chunk_info)
    
    return chunks

def extract_metadata_from_response(response, url: str) -> Dict[str, Any]:
    """Extract metadata from HTTP response"""
    metadata = {
        'url': url,
        'status_code': getattr(response, 'status_code', None),
        'content_type': getattr(response, 'headers', {}).get('content-type', ''),
        'content_length': getattr(response, 'headers', {}).get('content-length', ''),
        'last_modified': getattr(response, 'headers', {}).get('last-modified', ''),
        'server': getattr(response, 'headers', {}).get('server', ''),
        'scraped_at': datetime.now().isoformat()
    }
    
    return metadata

def sanitize_filename(filename: str) -> str:
    """Sanitize filename for safe storage"""
    # Remove or replace invalid characters
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # Remove excessive dots and spaces
    filename = re.sub(r'\.{2,}', '.', filename)
    filename = re.sub(r'\s+', '_', filename)
    # Limit length
    if len(filename) > 255:
        name, ext = filename.rsplit('.', 1) if '.' in filename else (filename, '')
        filename = name[:250] + ('.' + ext if ext else '')
    
    return filename.strip('._')

def get_content_language(text: str) -> Optional[str]:
    """Simple language detection (basic implementation)"""
    # This is a very basic implementation
    # For production, consider using langdetect or similar library
    
    common_english_words = ['the', 'and', 'is', 'in', 'to', 'of', 'a', 'that', 'it', 'with']
    words = text.lower().split()
    
    english_count = sum(1 for word in words[:100] if word in common_english_words)
    
    if english_count > len(words[:100]) * 0.1:  # 10% threshold
        return 'en'
    
    return None

def log_processing_stats(operation: str, **kwargs):
    """Log processing statistics"""
    stats_msg = f"Operation: {operation}"
    for key, value in kwargs.items():
        stats_msg += f", {key}: {value}"
    
    logger.info(stats_msg)