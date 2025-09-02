import httpx
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import logging
import html2text
from typing import Dict, List, Optional
import re

from models.schemas import ScrapedData

logger = logging.getLogger(__name__)

class WebScraperService:
    """Service for scraping web content"""
    
    def __init__(self):
        self.session = None
        self.html2text_converter = html2text.HTML2Text()
        self.html2text_converter.ignore_links = True
        self.html2text_converter.ignore_images = True
        
        # Headers to mimic a real browser
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        }

    async def scrape_url(self, url: str) -> ScrapedData:
        """Scrape content from a single URL"""
        try:
            async with httpx.AsyncClient(
                headers=self.headers,
                timeout=30.0,
                follow_redirects=True
            ) as client:
                logger.info(f"Fetching content from: {url}")
                response = await client.get(url)
                response.raise_for_status()
                
                # Parse HTML content
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract title
                title = self._extract_title(soup)
                
                # Extract main content
                content = self._extract_content(soup)
                
                # Clean and process content
                cleaned_content = self._clean_content(content)
                
                # Create chunks for better vectorization
                chunks = self._create_chunks(cleaned_content)
                
                # Extract metadata
                metadata = self._extract_metadata(soup, url, response)
                
                return ScrapedData(
                    url=url,
                    title=title,
                    content=cleaned_content,
                    metadata=metadata,
                    word_count=len(cleaned_content.split()),
                    chunks=chunks
                )
                
        except httpx.HTTPError as e:
            logger.error(f"HTTP error while scraping {url}: {str(e)}")
            raise Exception(f"Failed to fetch URL: {str(e)}")
        except Exception as e:
            logger.error(f"Error scraping {url}: {str(e)}")
            raise Exception(f"Scraping failed: {str(e)}")

    def _extract_title(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract page title"""
        title_tag = soup.find('title')
        if title_tag:
            return title_tag.get_text().strip()
        
        # Fallback to h1
        h1_tag = soup.find('h1')
        if h1_tag:
            return h1_tag.get_text().strip()
        
        return None

    def _extract_content(self, soup: BeautifulSoup) -> str:
        """Extract main content from the page"""
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header", "aside"]):
            script.decompose()
        
        # Try to find main content areas
        content_selectors = [
            'main',
            'article',
            '[role="main"]',
            '.content',
            '.main-content',
            '#content',
            '#main',
            '.post-content',
            '.entry-content'
        ]
        
        main_content = None
        for selector in content_selectors:
            main_content = soup.select_one(selector)
            if main_content:
                break
        
        # If no main content area found, use body
        if not main_content:
            main_content = soup.find('body')
        
        if not main_content:
            main_content = soup
        
        # Convert to text using html2text for better formatting
        html_content = str(main_content)
        text_content = self.html2text_converter.handle(html_content)
        
        return text_content

    def _clean_content(self, content: str) -> str:
        """Clean and normalize the extracted content"""
        # Remove excessive whitespace
        content = re.sub(r'\n\s*\n', '\n\n', content)
        content = re.sub(r'[ \t]+', ' ', content)
        
        # Remove common noise
        content = re.sub(r'\[.*?\]', '', content)  # Remove markdown links
        content = re.sub(r'_{3,}', '', content)   # Remove underscores
        content = re.sub(r'-{3,}', '', content)   # Remove dashes
        
        # Remove excessive newlines
        content = re.sub(r'\n{3,}', '\n\n', content)
        
        return content.strip()

    def _create_chunks(self, content: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split content into overlapping chunks for better vectorization"""
        if not content:
            return []
        
        words = content.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            if len(chunk_text.strip()) > 100:  # Only add substantial chunks
                chunks.append(chunk_text.strip())
        
        return chunks

    def _extract_metadata(self, soup: BeautifulSoup, url: str, response) -> Dict:
        """Extract metadata from the page"""
        metadata = {
            'url': url,
            'domain': urlparse(url).netloc,
            'status_code': response.status_code,
            'content_type': response.headers.get('content-type', ''),
        }
        
        # Extract meta tags
        meta_tags = soup.find_all('meta')
        for tag in meta_tags:
            name = tag.get('name') or tag.get('property')
            content = tag.get('content')
            
            if name and content:
                metadata[f'meta_{name}'] = content
        
        # Extract headings structure
        headings = []
        for level in range(1, 7):
            heading_tags = soup.find_all(f'h{level}')
            for heading in heading_tags:
                headings.append({
                    'level': level,
                    'text': heading.get_text().strip()
                })
        
        if headings:
            metadata['headings'] = headings[:10]  # Limit to first 10 headings
        
        # Extract language
        lang = soup.get('lang') or soup.find('html', attrs={'lang': True})
        if lang:
            metadata['language'] = lang if isinstance(lang, str) else lang.get('lang')
        
        return metadata

    async def scrape_multiple_urls(self, urls: List[str]) -> List[ScrapedData]:
        """Scrape multiple URLs concurrently"""
        scraped_data = []
        
        for url in urls:
            try:
                data = await self.scrape_url(url)
                scraped_data.append(data)
            except Exception as e:
                logger.error(f"Failed to scrape {url}: {str(e)}")
                # Continue with other URLs
                continue
        
        return scraped_data