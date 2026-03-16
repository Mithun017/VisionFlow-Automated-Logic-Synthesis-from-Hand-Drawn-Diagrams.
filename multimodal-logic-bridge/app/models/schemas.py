from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any, Literal
from enum import Enum


class NodeType(str, Enum):
    """Enumeration of workflow node types."""
    START = "start"
    END = "end"
    PROCESS = "process"
    DECISION = "decision"
    INPUT = "input"
    OUTPUT = "output"


class Node(BaseModel):
    """Represents a node in the workflow graph."""
    id: str = Field(..., description="Unique identifier for the node")
    type: NodeType = Field(..., description="Type of workflow node")
    label: str = Field(..., description="Human-readable label/text content")
    text: Optional[str] = Field(None, description="Extracted text from OCR")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Detection confidence")
    bbox: Optional[List[int]] = Field(None, description="Bounding box [x, y, w, h]")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)


class Edge(BaseModel):
    """Represents a directed edge between two nodes."""
    source: str = Field(..., description="Source node ID")
    target: str = Field(..., description="Target node ID")
    label: Optional[str] = Field(None, description="Edge label (e.g., Yes/No for decisions)")
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class WorkflowGraph(BaseModel):
    """Complete workflow graph representation."""
    nodes: List[Node] = Field(default_factory=list)
    edges: List[Edge] = Field(default_factory=list)

    class Config:
        json_schema_extra = {
            "example": {
                "nodes": [
                    {"id": "start", "type": "start", "label": "Start"},
                    {"id": "process1", "type": "process", "label": "Check Email"}
                ],
                "edges": [
                    {"source": "start", "target": "process1"}
                ]
            }
        }


class ProcessingStatus(str, Enum):
    """Status of the processing pipeline."""
    PENDING = "pending"
    PREPROCESSING = "preprocessing"
    DETECTING_SHAPES = "detecting_shapes"
    DETECTING_ARROWS = "detecting_arrows"
    EXTRACTING_TEXT = "extracting_text"
    BUILDING_GRAPH = "building_graph"
    REASONING = "reasoning"
    GENERATING_OUTPUTS = "generating_outputs"
    COMPLETED = "completed"
    ERROR = "error"


class ProcessingResult(BaseModel):
    """Result of the complete processing pipeline."""
    status: ProcessingStatus
    workflow_graph: Optional[WorkflowGraph] = None
    summary: Optional[str] = None
    task_list: Optional[List[str]] = None
    json_output: Optional[Dict[str, Any]] = None
    python_code: Optional[str] = None
    validation_report: Optional[Dict[str, Any]] = None
    processing_time: Optional[float] = None
    error_message: Optional[str] = None


class ImageUploadRequest(BaseModel):
    """Request model for image upload."""
    image_base64: str = Field(..., description="Base64 encoded image")
    filename: Optional[str] = Field("uploaded_image.jpg")
    options: Optional[Dict[str, Any]] = Field(default_factory=dict)


class WorkflowSummary(BaseModel):
    """Executive summary of the workflow."""
    title: str
    description: str
    complexity_score: float = Field(ge=0.0, le=1.0)
    estimated_steps: int
    key_decisions: List[str]


class ValidationReport(BaseModel):
    """Workflow validation report."""
    is_valid: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
