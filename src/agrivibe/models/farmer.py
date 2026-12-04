"""
Project : AgriVibes MCP Multi Agent Orchestration
Maintained By : D.K.C.N Gomes
Year : 2026
"""

"""Body for GET /me."""

from pydantic import BaseModel, Field


class Farmer(BaseModel):
    """The farmer the app is acting for."""

    id: str = Field(description="An opaque id, the kind an auth service issues.", examples=["frm_gampaha_007"])
    name: str
