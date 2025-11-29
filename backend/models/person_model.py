from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class PersonModel(BaseModel):
    id: str
    created_at: Optional[datetime] = None

