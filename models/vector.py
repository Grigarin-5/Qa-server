from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class VectorData(BaseModel):
    id: str
    text: str
    embedding: List[float]
    metadata: Optional[Dict[str, Any]] = None
