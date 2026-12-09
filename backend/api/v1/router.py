"""Version 1 API router aggregating all module endpoints."""

from fastapi import APIRouter

from backend.api.v1 import datasets, health

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(datasets.router)

