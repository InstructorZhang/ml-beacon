from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict:
    services = request.app.state.services
    return {
        "status": "ok",
        "service": services["settings"].service_name,
        "version": services["settings"].service_version,
        "model_ready": services["inference_service"] is not None,
    }
