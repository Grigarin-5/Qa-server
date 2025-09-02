from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
from typing import Optional, List
import uvicorn
import logging
from datetime import datetime

from services.web_scraper import WebScraperService
from services.vectorizer import VectorizerService
from services.database import ChromaDBService
from services.tinylama import TinyLlamaService
from models.schemas import (
    URLRequest,
    ProcessResponse,
    QueryRequest,
    QueryResponse,
    AnswerRequest,
    AnswerResponse,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="QA Backend with AI",
    description="Backend service for processing URLs, vectorizing content, and storing in ChromaDB",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services (deferred/lazy to avoid blocking import/reload)
scraper_service: WebScraperService | None = None
vectorizer_service: VectorizerService | None = None
db_service: ChromaDBService | None = None
llm_service: TinyLlamaService | None = None

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting up QA Backend...")
    global scraper_service, vectorizer_service, db_service, llm_service
    if scraper_service is None:
        scraper_service = WebScraperService()
    if vectorizer_service is None:
        vectorizer_service = VectorizerService()
    if db_service is None:
        db_service = ChromaDBService()
        await db_service.initialize()
    # NOTE: Defer TinyLlamaService initialization until first /answer call to avoid blocking startup

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down QA Backend...")

@app.get("/")
async def root():
    return {"message": "QA Backend with AI is running", "timestamp": datetime.now()}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "services": {
            "scraper": "active",
            "vectorizer": "active",
            "database": "active"
        },
        "timestamp": datetime.now()
    }

@app.post("/process-url", response_model=ProcessResponse)
@app.post("/api/process-url", response_model=ProcessResponse)
async def process_url(request: URLRequest, background_tasks: BackgroundTasks):
    """Process a URL: scrape, vectorize, and store in ChromaDB"""
    try:
        logger.info(f"Processing URL request received: {request.url} (collection={request.collection_name})")
        
        # Add background task for processing
        final_collection = request.collection_name or "default"
        background_tasks.add_task(
            process_url_background,
            str(request.url),
            final_collection
        )
        
        return ProcessResponse(
            message="URL processing started",
            url=str(request.url),
            collection_name=final_collection,
            status="processing"
        )
    
    except Exception as e:
        logger.error(f"Error processing URL {request.url}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing URL: {str(e)}")

async def process_url_background(url: str, collection_name: Optional[str] = None):
    """Background task to process URL"""
    try:
        # Step 1: Scrape the website
        logger.info(f"Scraping URL: {url}")
        scraped_data = await scraper_service.scrape_url(url)
        
        # Step 2: Vectorize the content
        logger.info("Vectorizing content...")
        vectors = await vectorizer_service.vectorize_content(scraped_data)
        
        # Step 3: Store in ChromaDB
        logger.info("Storing in ChromaDB...")
        await db_service.store_vectors(
            vectors=vectors,
            metadata=scraped_data.dict(),
            collection_name=collection_name or "default"
        )
        
        logger.info(f"Successfully processed URL: {url}")
        
    except Exception as e:
        logger.error(f"Background processing failed for {url}: {str(e)}")

@app.post("/query", response_model=QueryResponse)
@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge(request: QueryRequest):
    """Query the knowledge base"""
    try:
        logger.info(f"Query request received: '{request.query}' (collection={request.collection_name}, limit={request.limit})")
        
        # Vectorize the query
        query_vector = await vectorizer_service.vectorize_query(request.query)
        
        # Search in ChromaDB
        results = await db_service.similarity_search(
            query_vector=query_vector,
            collection_name=request.collection_name or "default",
            limit=request.limit or 5
        )
        
        return QueryResponse(
            query=request.query,
            results=results,
            collection_name=request.collection_name or "default"
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/collections")
@app.get("/api/collections")
async def list_collections():
    """List all available collections"""
    try:
        collections = await db_service.list_collections()
        return {"collections": collections}
    except Exception as e:
        logger.error(f"Error listing collections: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error listing collections: {str(e)}")

@app.delete("/collections/{collection_name}")
@app.delete("/api/collections/{collection_name}")
async def delete_collection(collection_name: str):
    """Delete a collection"""
    try:
        await db_service.delete_collection(collection_name)
        return {"message": f"Collection '{collection_name}' deleted successfully"}
    except Exception as e:
        logger.error(f"Error deleting collection: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting collection: {str(e)}")

@app.post("/answer", response_model=AnswerResponse)
@app.post("/api/answer", response_model=AnswerResponse)
async def generate_answer(request: AnswerRequest):
    """Retrieve top-k context from ChromaDB and generate an answer with TinyLLaMA."""
    try:
        logger.info(f"Answer request received: '{request.query}' (collection={request.collection_name}, limit={request.limit})")
        collection = request.collection_name or "default"

        # 1) Vectorize query
        query_vector = await vectorizer_service.vectorize_query(request.query)

        # 2) Retrieve context
        results = await db_service.similarity_search(
            query_vector=query_vector,
            collection_name=collection,
            limit=request.limit or 5,
        )

        contexts = [r.text for r in results]

        # 3) Generate answer (lazy-init LLM service if needed, with safe fallback)
        global llm_service
        if llm_service is None:
            try:
                llm_service = TinyLlamaService()
            except Exception as e:
                logger.error(f"Failed to initialize LLM service: {str(e)}")
                raise HTTPException(status_code=500, detail=f"LLM initialization failed: {str(e)}")

        if llm_service is None:
            raise HTTPException(status_code=500, detail="LLM service unavailable")

        try:
            answer_text = llm_service.generate(query=request.query, contexts=contexts)
        except Exception as e:
            logger.error(f"LLM generation failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"LLM generation failed: {str(e)}")

        return AnswerResponse(
            answer=answer_text,
            query=request.query,
            contexts=results,
            collection_name=collection,
        )
    except Exception as e:
        logger.error(f"Error generating answer: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )