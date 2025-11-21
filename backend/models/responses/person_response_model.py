from pydantic import BaseModel
from typing import List
from models.appearence_model import Appearance

class PersonResponse(BaseModel):
    person_id: str
    appearances: List[Appearance]