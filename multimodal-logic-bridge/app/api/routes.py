"""
FastAPI Routes

Defines REST API endpoints for the Multimodal Logic Bridge system.
"""

import base64
import io
import time
from typing import Optional, List

import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import cv2

from app.models.schemas import (
    ProcessingResult, ProcessingStatus, WorkflowGraph,
    ValidationReport, ImageUploadRequest
)
from app.services.workflow_service import WorkflowService
from app.pipelines.processing_pipeline import ProcessingPipeline

router = APIRouter(prefix="/api/v1", tags=["workflow"])

# Initialize services
workflow_service = WorkflowService()
pipeline = ProcessingPipeline()


class ProcessImageResponse(BaseModel):
    """Response model for image processing."""
    success: bool
    result: Optional[ProcessingResult] = None
    error: Optional[str] = None
    processing_time: float


class WorkflowSummaryResponse(BaseModel):
    """Response model for workflow summary."""
    summary: str
    task_list: List[dict]
    node_count: int
    edge_count: int


class CodeGenerationRequest(BaseModel):
    """Request model for code generation."""
    workflow_id: str
    language: str = "python"  # python, javascript, bpmn


class CodeGenerationResponse(BaseModel):
    """Response model for code generation."""
    language: str
    code: str
    filename: str


@router.post("/process", response_model=ProcessImageResponse)
async def process_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    use_llm: bool = True
):
    """
    Process a whiteboard image and extract workflow.

    Args:
        file: Image file (PNG, JPG, etc.)
        use_llm: Whether to use LLM for interpretation

    Returns:
        ProcessingResult with extracted workflow
    """
    start_time = time.time()

    try:
        # Validate file type
        allowed_types = {"image/jpeg", "image/png", "image/jpg", "image/webp"}
        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Allowed: {allowed_types}"
            )

        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Could not decode image")

        # Process image
        result = await pipeline.process(image, use_llm=use_llm)

        processing_time = time.time() - start_time

        return ProcessImageResponse(
            success=True,
            result=result,
            processing_time=processing_time
        )

    except Exception as e:
        processing_time = time.time() - start_time
        return ProcessImageResponse(
            success=False,
            error=str(e),
            processing_time=processing_time
        )


@router.post("/process-base64", response_model=ProcessImageResponse)
async def process_image_base64(
    request: ImageUploadRequest,
    use_llm: bool = True
):
    """
    Process a base64-encoded image.

    Args:
        request: ImageUploadRequest with base64 data
        use_llm: Whether to use LLM for interpretation

    Returns:
        ProcessingResult with extracted workflow
    """
    start_time = time.time()

    try:
        # Decode base64
        image_data = base64.b64decode(request.image_base64)
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Could not decode image")

        # Process image
        result = await pipeline.process(image, use_llm=use_llm)

        processing_time = time.time() - start_time

        return ProcessImageResponse(
            success=True,
            result=result,
            processing_time=processing_time
        )

    except Exception as e:
        processing_time = time.time() - start_time
        return ProcessImageResponse(
            success=False,
            error=str(e),
            processing_time=processing_time
        )


@router.get("/workflow/{workflow_id}/summary", response_model=WorkflowSummaryResponse)
async def get_workflow_summary(workflow_id: str):
    """
    Get a summary of a processed workflow.

    Args:
        workflow_id: ID of the workflow

    Returns:
        Workflow summary and task list
    """
    try:
        summary = await workflow_service.get_summary(workflow_id)
        return summary
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/workflow/{workflow_id}/validate", response_model=ValidationReport)
async def validate_workflow(workflow_id: str):
    """
    Validate a workflow for logical errors.

    Args:
        workflow_id: ID of the workflow

    Returns:
        ValidationReport with errors, warnings, and suggestions
    """
    try:
        report = await workflow_service.validate(workflow_id)
        return report
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/workflow/{workflow_id}/generate-code", response_model=CodeGenerationResponse)
async def generate_code(workflow_id: str, request: CodeGenerationRequest):
    """
    Generate executable code from a workflow.

    Args:
        workflow_id: ID of the workflow
        request: CodeGenerationRequest with language preference

    Returns:
        Generated code
    """
    try:
        code = await workflow_service.generate_code(workflow_id, request.language)

        # Determine filename
        extensions = {
            "python": "py",
            "javascript": "js",
            "bpmn": "bpmn"
        }
        ext = extensions.get(request.language, "txt")
        filename = f"workflow_{workflow_id}.{ext}"

        return CodeGenerationResponse(
            language=request.language,
            code=code,
            filename=filename
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/workflow/{workflow_id}/export/{format}")
async def export_workflow(workflow_id: str, format: str):
    """
    Export workflow in various formats.

    Args:
        workflow_id: ID of the workflow
        format: Export format (json, yaml, xml, mermaid)

    Returns:
        Exported workflow data
    """
    try:
        data = await workflow_service.export(workflow_id, format)
        return JSONResponse(content=data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "services": {
            "pipeline": "ready",
            "ocr": "ready",
            "llm": "ready"
        }
    }


@router.get("/models")
async def list_available_models():
    """List available ML models and their status."""
    return {
        "shape_detector": {
            "name": "Contour-based Shape Detector",
            "status": "loaded",
            "supports": ["rectangle", "diamond", "circle", "oval"]
        },
        "arrow_detector": {
            "name": "Arrow Detection",
            "status": "loaded",
            "method": "contour_analysis"
        },
        "ocr": {
            "name": "EasyOCR",
            "status": "loaded",
            "languages": ["en"]
        },
        "llm": {
            "name": "OpenAI GPT-4",
            "status": "available",
            "requires_api_key": True
        }
    }
