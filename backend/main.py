"""FastAPI application entrypoint for NexusAI."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.v1.router import api_router
from backend.core.config import Settings, get_settings
from backend.core.exceptions import register_exception_handlers
from backend.core.logging import setup_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    app_settings = settings or get_settings()
    logger = setup_logging(app_settings.log_level)

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="NexusAI — Modular Autonomous Intelligence Platform API",
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.dependency_overrides[get_settings] = lambda: app_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(api_router, prefix=app_settings.api_v1_prefix)

    @app.get("/", tags=["System"], summary="API root metadata")
    def read_root() -> dict[str, str]:
        """Provide quick links to API health and documentation endpoints."""
        return {
            "service": app_settings.app_name,
            "version": app_settings.app_version,
            "health": f"{app_settings.api_v1_prefix}/health",
            "docs": "/docs",
        }

    logger.info(
        "Initialized %s v%s (%s)",
        app_settings.app_name,
        app_settings.app_version,
        app_settings.environment,
    )
    return app


app = create_app()

