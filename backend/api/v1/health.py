"""System health and platform capability endpoints."""

from datetime import datetime, timezone
import platform

from fastapi import APIRouter, Depends

from backend.core.config import Settings, get_settings
from backend.schemas.health import HealthResponse, ModuleInfo

router = APIRouter(tags=["System"])

PLATFORM_MODULES: list[ModuleInfo] = [
    ModuleInfo(
        id="data-intelligence",
        name="Data Science & Analytics",
        phase=1,
        status="active",
        description="Dataset ingestion, automated profiling, missingness, and EDA charts.",
    ),
    ModuleInfo(
        id="machine-learning",
        name="Machine Learning Engine",
        phase=2,
        status="active",
        description="Tabular training, preprocessing, evaluation, model comparison, and live inference.",
    ),
    ModuleInfo(
        id="deep-learning",
        name="Deep Learning",
        phase=3,
        status="planned",
        description="PyTorch neural architectures, training telemetry, and inference.",
    ),
    ModuleInfo(
        id="computer-vision",
        name="Computer Vision",
        phase=3,
        status="planned",
        description="OpenCV image pipelines, object detection, and visual diagnostics.",
    ),
    ModuleInfo(
        id="nlp",
        name="Natural Language Processing",
        phase=3,
        status="planned",
        description="Transformers tokenization, classification, NER, and semantic analysis.",
    ),
    ModuleInfo(
        id="generative-ai",
        name="Generative AI",
        phase=4,
        status="planned",
        description="Structured LLM workflows, prompt templates, and streaming responses.",
    ),
    ModuleInfo(
        id="rag",
        name="Retrieval-Augmented Generation",
        phase=4,
        status="planned",
        description="Document chunking, Sentence Transformers embeddings, and Qdrant retrieval.",
    ),
    ModuleInfo(
        id="multi-agent",
        name="Multi-Agent AI Systems",
        phase=5,
        status="planned",
        description="LangGraph stateful orchestration across specialized reasoning agents.",
    ),
    ModuleInfo(
        id="reinforcement-learning",
        name="Reinforcement Learning",
        phase=6,
        status="planned",
        description="Policy simulation, reward curves, and environment evaluation.",
    ),
    ModuleInfo(
        id="mlops",
        name="Model Evaluation & MLOps",
        phase=7,
        status="planned",
        description="MLflow experiment tracking, model registry, and drift monitoring.",
    ),
]


@router.get("/health", response_model=HealthResponse, summary="Check backend health")
def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service health metadata and the status of all NexusAI modules."""
    return HealthResponse(
        status="healthy",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        api_version="v1",
        python_version=platform.python_version(),
        timestamp_utc=datetime.now(timezone.utc),
        modules=PLATFORM_MODULES,
    )

