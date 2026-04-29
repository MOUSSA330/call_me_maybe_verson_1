from pydantic import BaseModel
from typing import Dict


class Prompt(BaseModel):
    prompt: str


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict
    returns: Dict[str, str]
