"""
Tests for Graph Engine Module
"""

import pytest

from app.models.schemas import WorkflowGraph, Node, Edge, NodeType
from graph_engine.graph_builder import WorkflowGraphBuilder
from graph_engine.workflow_validator import WorkflowValidator


class TestWorkflowGraphBuilder:
    """Test graph building functionality."""

    @pytest.fixture
    def sample_nodes(self):
        """Create sample nodes."""
        return [
            Node(id="start", type=NodeType.START, label="Start", confidence=0.9),
            Node(id="process1", type=NodeType.PROCESS, label="Step 1", confidence=0.8),
            Node(id="end", type=NodeType.END, label="End", confidence=0.9)
        ]

    @pytest.fixture
    def sample_edges(self):
        """Create sample edges."""
        return [
            Edge(source="start", target="process1", confidence=0.9),
            Edge(source="process1", target="end", confidence=0.9)
        ]

    def test_builder_initialization(self):
        """Test builder can be initialized."""
        builder = WorkflowGraphBuilder()
        assert builder is not None

    def test_graph_construction(self, sample_nodes, sample_edges):
        """Test graph construction from nodes and edges."""
        graph = WorkflowGraph(nodes=sample_nodes, edges=sample_edges)

        assert len(graph.nodes) == 3
        assert len(graph.edges) == 2

    def test_node_types(self, sample_nodes):
        """Test node type assignment."""
        start_nodes = [n for n in sample_nodes if n.type == NodeType.START]
        end_nodes = [n for n in sample_nodes if n.type == NodeType.END]

        assert len(start_nodes) == 1
        assert len(end_nodes) == 1


class TestWorkflowValidator:
    """Test workflow validation functionality."""

    @pytest.fixture
    def valid_workflow(self):
        """Create a valid workflow."""
        nodes = [
            Node(id="start", type=NodeType.START, label="Start"),
            Node(id="process", type=NodeType.PROCESS, label="Process"),
            Node(id="end", type=NodeType.END, label="End")
        ]
        edges = [
            Edge(source="start", target="process"),
            Edge(source="process", target="end")
        ]
        return WorkflowGraph(nodes=nodes, edges=edges)

    @pytest.fixture
    def invalid_workflow_no_start(self):
        """Create workflow without start node."""
        nodes = [
            Node(id="process", type=NodeType.PROCESS, label="Process"),
            Node(id="end", type=NodeType.END, label="End")
        ]
        edges = [
            Edge(source="process", target="end")
        ]
        return WorkflowGraph(nodes=nodes, edges=edges)

    @pytest.fixture
    def invalid_workflow_dead_end(self):
        """Create workflow with dead end."""
        nodes = [
            Node(id="start", type=NodeType.START, label="Start"),
            Node(id="process1", type=NodeType.PROCESS, label="Process 1"),
            Node(id="process2", type=NodeType.PROCESS, label="Process 2"),
            Node(id="end", type=NodeType.END, label="End")
        ]
        edges = [
            Edge(source="start", target="process1"),
            Edge(source="process1", target="end"),
            # process2 is unreachable
        ]
        return WorkflowGraph(nodes=nodes, edges=edges)

    def test_validator_initialization(self):
        """Test validator can be initialized."""
        validator = WorkflowValidator()
        assert validator is not None

    def test_valid_workflow(self, valid_workflow):
        """Test validation of valid workflow."""
        validator = WorkflowValidator()
        report = validator.validate(valid_workflow)

        assert report.is_valid is True
        assert len(report.errors) == 0

    def test_missing_start_detection(self, invalid_workflow_no_start):
        """Test detection of missing start node."""
        validator = WorkflowValidator()
        report = validator.validate(invalid_workflow_no_start)

        assert report.is_valid is False
        assert any("start" in e.lower() for e in report.errors)

    def test_unreachable_node_detection(self, invalid_workflow_dead_end):
        """Test detection of unreachable nodes."""
        validator = WorkflowValidator()
        report = validator.validate(invalid_workflow_dead_end)

        # Should have warnings about unreachable nodes
        assert len(report.warnings) > 0 or len(report.errors) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
