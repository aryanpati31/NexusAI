"""Pydantic schemas for system health and platform module status."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


ModuleStatus = Literal["active", "in_progress", "planned"]


class ModuleInfo(BaseModel):
    """Describes an AI domain module in the NexusAI platform."""

    id: str
    name: str
    phase: int = Field(ge=1, le=8)
    status: ModuleStatus
    description: str


class HealthResponse(BaseModel):
    """Standard health check payload returned by GET /api/v1/health."""

    status: Literal["healthy"]
    app_name: str
    version: str
    environment: str
    api_version: str
    python_version: str
    timestamp_utc: datetime
    modules: list[ModuleInfo]

