"""
Workflow Service

Business logic layer for workflow management and operations.
"""

import uuid
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging

from app.models.schemas import WorkflowGraph, ValidationReport, ProcessingResult
from graph_engine.workflow_validator import WorkflowValidator
from outputs.summary_generator import SummaryGenerator
from outputs.code_generator import CodeGenerator
from reasoning.llm_interpreter import LLMInterpreter, FallbackInterpreter

logger = logging.getLogger(__name__)


class WorkflowService:
    """
    Service layer for workflow operations.

    Handles:
    - Workflow storage and retrieval
    - Summary generation
    - Validation
    - Code generation
    - Export operations
    """

    def __init__(self):
        """Initialize workflow service."""
        self.workflows: Dict[str, ProcessingResult] = {}
        self.validator = WorkflowValidator()
        self.summary_generator = SummaryGenerator()
        self.code_generator = CodeGenerator()

        # Gracefully handle missing LLM API keys
        try:
            self.llm_interpreter = LLMInterpreter()
        except Exception as e:
            logger.warning(f"LLM not available ({e}), using fallback interpreter.")
            self.llm_interpreter = FallbackInterpreter()

    async def store(self, result: ProcessingResult) -> str:
        """
        Store a workflow result.

        Args:
            result: ProcessingResult to store

        Returns:
            Workflow ID
        """
        workflow_id = str(uuid.uuid4())[:8]
        self.workflows[workflow_id] = result
        logger.info(f"Stored workflow {workflow_id}")
        return workflow_id

    async def get(self, workflow_id: str) -> ProcessingResult:
        """
        Retrieve a workflow by ID.

        Args:
            workflow_id: Workflow ID

        Returns:
            ProcessingResult

        Raises:
            ValueError: If workflow not found
        """
        if workflow_id not in self.workflows:
            raise ValueError(f"Workflow {workflow_id} not found")
        return self.workflows[workflow_id]

    async def get_summary(self, workflow_id: str) -> Dict[str, Any]:
        """
        Get summary of a workflow.

        Args:
            workflow_id: Workflow ID

        Returns:
            Dictionary with summary data
        """
        result = await self.get(workflow_id)

        if not result.workflow_graph:
            raise ValueError("Workflow has no graph data")

        graph = result.workflow_graph

        # Generate summary
        executive_summary = self.summary_generator.generate_executive_summary(graph)
        task_list = self.summary_generator.generate_task_list(graph)

        return {
            "summary": executive_summary,
            "task_list": task_list,
            "node_count": len(graph.nodes),
            "edge_count": len(graph.edges),
            "workflow_id": workflow_id
        }

    async def validate(self, workflow_id: str) -> ValidationReport:
        """
        Validate a workflow.

        Args:
            workflow_id: Workflow ID

        Returns:
            ValidationReport
        """
        result = await self.get(workflow_id)

        if not result.workflow_graph:
            raise ValueError("Workflow has no graph data")

        return self.validator.validate(result.workflow_graph)

    async def generate_code(self, workflow_id: str,
                          language: str = "python") -> str:
        """
        Generate code from a workflow.

        Args:
            workflow_id: Workflow ID
            language: Target language

        Returns:
            Generated code
        """
        result = await self.get(workflow_id)

        if not result.workflow_graph:
            raise ValueError("Workflow has no graph data")

        return self.code_generator.generate_python(result.workflow_graph)

    async def export(self, workflow_id: str,
                    format: str) -> Dict[str, Any]:
        """
        Export workflow in various formats.

        Args:
            workflow_id: Workflow ID
            format: Export format (json, yaml, mermaid)

        Returns:
            Exported data
        """
        result = await self.get(workflow_id)

        if not result.workflow_graph:
            raise ValueError("Workflow has no graph data")

        graph = result.workflow_graph

        if format == "json":
            return {
                "workflow_id": workflow_id,
                "timestamp": datetime.now().isoformat(),
                "nodes": [n.dict() for n in graph.nodes],
                "edges": [e.dict() for e in graph.edges]
            }

        elif format == "mermaid":
            return {
                "workflow_id": workflow_id,
                "diagram": self.summary_generator.generate_mermaid_diagram(graph)
            }

        elif format == "markdown":
            return {
                "workflow_id": workflow_id,
                "content": self.summary_generator.generate_markdown_documentation(graph)
            }

        else:
            raise ValueError(f"Unsupported export format: {format}")

    async def interpret(self, workflow_id: str) -> Dict[str, Any]:
        """
        Get LLM interpretation of a workflow.

        Args:
            workflow_id: Workflow ID

        Returns:
            Interpretation data
        """
        result = await self.get(workflow_id)

        if not result.workflow_graph:
            raise ValueError("Workflow has no graph data")

        summary = self.llm_interpreter.generate_summary(result.workflow_graph)
        suggestions = self.llm_interpreter.suggest_improvements(
            result.workflow_graph,
            result.validation_report
        )

        return {
            "summary": summary,
            "suggestions": suggestions,
            "workflow_id": workflow_id
        }

    async def list_workflows(self) -> List[Dict[str, Any]]:
        """
        List all stored workflows.

        Returns:
            List of workflow metadata
        """
        return [
            {
                "id": wid,
                "status": w.status,
                "node_count": len(w.workflow_graph.nodes) if w.workflow_graph else 0,
                "edge_count": len(w.workflow_graph.edges) if w.workflow_graph else 0,
                "has_summary": w.summary is not None
            }
            for wid, w in self.workflows.items()
        ]

    async def delete(self, workflow_id: str) -> bool:
        """
        Delete a workflow.

        Args:
            workflow_id: Workflow ID

        Returns:
            True if deleted
        """
        if workflow_id in self.workflows:
            del self.workflows[workflow_id]
            logger.info(f"Deleted workflow {workflow_id}")
            return True
        return False
