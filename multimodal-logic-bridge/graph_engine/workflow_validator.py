"""
Workflow Validation Module

Validates workflow graphs for logical errors such as:
- Missing start/end nodes
- Dead ends
- Infinite loops
- Unreachable nodes
- Disconnected components
"""

import networkx as nx
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import logging

from app.models.schemas import WorkflowGraph, NodeType, ValidationReport

logger = logging.getLogger(__name__)


class ValidationErrorType(Enum):
    """Types of validation errors."""
    MISSING_START = "missing_start"
    MISSING_END = "missing_end"
    DEAD_END = "dead_end"
    INFINITE_LOOP = "infinite_loop"
    UNREACHABLE_NODE = "unreachable_node"
    DISCONNECTED_COMPONENT = "disconnected_component"
    INVALID_DECISION = "invalid_decision"
    DUPLICATE_NODE = "duplicate_node"


@dataclass
class ValidationIssue:
    """Represents a validation issue."""
    error_type: ValidationErrorType
    message: str
    node_ids: List[str] = field(default_factory=list)
    severity: str = "error"  # error, warning, suggestion


class WorkflowValidator:
    """
    Validates workflow graphs for structural and logical correctness.
    """

    def __init__(self):
        """Initialize validator."""
        self.errors: List[ValidationIssue] = []
        self.warnings: List[ValidationIssue] = []
        self.suggestions: List[ValidationIssue] = []

    def validate(self, workflow_graph: WorkflowGraph) -> ValidationReport:
        """
        Validate a workflow graph.

        Args:
            workflow_graph: The workflow graph to validate

        Returns:
            ValidationReport with errors, warnings, and suggestions
        """
        logger.info("Starting workflow validation")

        self.errors = []
        self.warnings = []
        self.suggestions = []

        # Build NetworkX graph
        G = nx.DiGraph()

        for node in workflow_graph.nodes:
            G.add_node(node.id, type=node.type, label=node.label)

        for edge in workflow_graph.edges:
            G.add_edge(edge.source, edge.target, label=edge.label)

        # Run validation checks
        self._check_start_node(G)
        self._check_end_node(G)
        self._check_dead_ends(G)
        self._check_infinite_loops(G)
        self._check_unreachable_nodes(G)
        self._check_disconnected_components(G)
        self._check_decision_nodes(G)
        self._check_duplicate_nodes(G, workflow_graph)

        # Generate report
        is_valid = len(self.errors) == 0

        report = ValidationReport(
            is_valid=is_valid,
            errors=[e.message for e in self.errors],
            warnings=[w.message for w in self.warnings],
            suggestions=[s.message for s in self.suggestions]
        )

        logger.info(f"Validation complete: {len(self.errors)} errors, "
                   f"{len(self.warnings)} warnings, {len(self.suggestions)} suggestions")

        return report

    def _check_start_node(self, G: nx.DiGraph):
        """Check for at least one start node with no incoming edges."""
        start_nodes = [
            n for n, attr in G.nodes(data=True)
            if attr.get('type') == NodeType.START
        ]

        nodes_with_no_incoming = [n for n in G.nodes() if G.in_degree(n) == 0]

        if not start_nodes:
            self.errors.append(ValidationIssue(
                error_type=ValidationErrorType.MISSING_START,
                message="No start node found. Workflow should have a clear starting point.",
                severity="error"
            ))
        elif len(start_nodes) > 1:
            self.warnings.append(ValidationIssue(
                error_type=ValidationErrorType.MISSING_START,
                message=f"Multiple start nodes found: {start_nodes}. "
                       "Consider having a single entry point.",
                node_ids=start_nodes,
                severity="warning"
            ))

        # Check if start nodes have incoming edges
        for node in start_nodes:
            if G.in_degree(node) > 0:
                self.warnings.append(ValidationIssue(
                    error_type=ValidationErrorType.MISSING_START,
                    message=f"Start node '{node}' has incoming edges. "
                           "Start nodes should not have predecessors.",
                    node_ids=[node],
                    severity="warning"
                ))

    def _check_end_node(self, G: nx.DiGraph):
        """Check for at least one end node with no outgoing edges."""
        end_nodes = [
            n for n, attr in G.nodes(data=True)
            if attr.get('type') == NodeType.END
        ]

        nodes_with_no_outgoing = [n for n in G.nodes() if G.out_degree(n) == 0]

        if not end_nodes:
            # Check if there are nodes with no outgoing edges
            if nodes_with_no_outgoing:
                self.suggestions.append(ValidationIssue(
                    error_type=ValidationErrorType.MISSING_END,
                    message=f"No explicit end node found. Consider marking "
                           f"{nodes_with_no_outgoing} as end nodes.",
                    node_ids=nodes_with_no_outgoing,
                    severity="suggestion"
                ))
            else:
                self.errors.append(ValidationIssue(
                    error_type=ValidationErrorType.MISSING_END,
                    message="No end node found. Workflow should have a clear ending point.",
                    severity="error"
                ))

    def _check_dead_ends(self, G: nx.DiGraph):
        """Check for nodes that lead to dead ends (excluding end nodes)."""
        end_nodes = [
            n for n, attr in G.nodes(data=True)
            if attr.get('type') == NodeType.END
        ]

        # Find nodes with no path to any end node
        for node in G.nodes():
            if node in end_nodes:
                continue

            has_path_to_end = False
            for end in end_nodes:
                try:
                    if nx.has_path(G, node, end):
                        has_path_to_end = True
                        break
                except nx.NetworkXNoPath:
                    continue

            if not has_path_to_end and G.out_degree(node) > 0:
                self.errors.append(ValidationIssue(
                    error_type=ValidationErrorType.DEAD_END,
                    message=f"Node '{node}' leads to a dead end with no path to an end node.",
                    node_ids=[node],
                    severity="error"
                ))

    def _check_infinite_loops(self, G: nx.DiGraph):
        """Check for infinite loops in the workflow."""
        try:
            # Find cycles in the graph
            cycles = list(nx.simple_cycles(G))

            if cycles:
                for cycle in cycles:
                    # Check if cycle has an exit
                    has_exit = False
                    for node in cycle:
                        for successor in G.successors(node):
                            if successor not in cycle:
                                has_exit = True
                                break
                        if has_exit:
                            break

                    if not has_exit:
                        self.errors.append(ValidationIssue(
                            error_type=ValidationErrorType.INFINITE_LOOP,
                            message=f"Infinite loop detected: {' → '.join(cycle)}. "
                                   "Add an exit condition.",
                            node_ids=cycle,
                            severity="error"
                        ))
                    else:
                        self.warnings.append(ValidationIssue(
                            error_type=ValidationErrorType.INFINITE_LOOP,
                            message=f"Cycle detected with exit: {' → '.join(cycle)}. "
                                   "Ensure exit condition is clear.",
                            node_ids=cycle,
                            severity="warning"
                        ))
        except Exception as e:
            logger.warning(f"Could not check for cycles: {e}")

    def _check_unreachable_nodes(self, G: nx.DiGraph):
        """Check for nodes that cannot be reached from any start node."""
        start_nodes = [
            n for n, attr in G.nodes(data=True)
            if attr.get('type') == NodeType.START
        ]

        if not start_nodes:
            return

        reachable = set()
        for start in start_nodes:
            reachable.update(nx.descendants(G, start))
            reachable.add(start)

        unreachable = set(G.nodes()) - reachable

        if unreachable:
            self.errors.append(ValidationIssue(
                error_type=ValidationErrorType.UNREACHABLE_NODE,
                message=f"Unreachable nodes detected: {list(unreachable)}. "
                       "These nodes cannot be reached from the start.",
                node_ids=list(unreachable),
                severity="error"
            ))

    def _check_disconnected_components(self, G: nx.DiGraph):
        """Check for disconnected components in the graph."""
        if len(G.nodes()) == 0:
            return

        # Convert to undirected for component analysis
        undirected = G.to_undirected()
        components = list(nx.connected_components(undirected))

        if len(components) > 1:
            component_info = [list(c) for c in components]
            self.warnings.append(ValidationIssue(
                error_type=ValidationErrorType.DISCONNECTED_COMPONENT,
                message=f"Disconnected components detected: {component_info}. "
                       "Consider connecting these components.",
                severity="warning"
            ))

    def _check_decision_nodes(self, G: nx.DiGraph):
        """Check that decision nodes have appropriate outgoing edges."""
        decision_nodes = [
            n for n, attr in G.nodes(data=True)
            if attr.get('type') == NodeType.DECISION
        ]

        for node in decision_nodes:
            out_degree = G.out_degree(node)

            if out_degree == 0:
                self.errors.append(ValidationIssue(
                    error_type=ValidationErrorType.INVALID_DECISION,
                    message=f"Decision node '{node}' has no outgoing edges. "
                           "Decisions should have at least 2 branches.",
                    node_ids=[node],
                    severity="error"
                ))
            elif out_degree == 1:
                self.warnings.append(ValidationIssue(
                    error_type=ValidationErrorType.INVALID_DECISION,
                    message=f"Decision node '{node}' has only one outgoing edge. "
                           "Consider adding an alternative branch.",
                    node_ids=[node],
                    severity="warning"
                ))
            elif out_degree > 2:
                self.suggestions.append(ValidationIssue(
                    error_type=ValidationErrorType.INVALID_DECISION,
                    message=f"Decision node '{node}' has {out_degree} outgoing edges. "
                           "Ensure all branches are clearly labeled.",
                    node_ids=[node],
                    severity="suggestion"
                ))

            # Check for labeled edges
            edges = G.out_edges(node, data=True)
            unlabeled = [e for e in edges if not e[2].get('label')]

            if unlabeled and out_degree > 1:
                self.suggestions.append(ValidationIssue(
                    error_type=ValidationErrorType.INVALID_DECISION,
                    message=f"Decision node '{node}' has unlabeled branches. "
                           "Consider adding Yes/No or other labels.",
                    node_ids=[node],
                    severity="suggestion"
                ))

    def _check_duplicate_nodes(self, G: nx.DiGraph, workflow_graph: WorkflowGraph):
        """Check for nodes with duplicate labels."""
        labels = {}
        for node in workflow_graph.nodes:
            label = node.label.lower().strip() if node.label else ""
            if label and label not in ['start', 'end', '']:
                if label in labels:
                    labels[label].append(node.id)
                else:
                    labels[label] = [node.id]

        duplicates = {label: ids for label, ids in labels.items() if len(ids) > 1}

        if duplicates:
            for label, ids in duplicates.items():
                self.warnings.append(ValidationIssue(
                    error_type=ValidationErrorType.DUPLICATE_NODE,
                    message=f"Duplicate nodes with label '{label}': {ids}. "
                           "Consider merging or distinguishing these nodes.",
                    node_ids=ids,
                    severity="warning"
                ))

    def get_validation_summary(self) -> Dict[str, Any]:
        """Get a summary of validation results."""
        return {
            'error_count': len(self.errors),
            'warning_count': len(self.warnings),
            'suggestion_count': len(self.suggestions),
            'is_valid': len(self.errors) == 0,
            'issues': [
                {
                    'type': issue.error_type.value,
                    'message': issue.message,
                    'nodes': issue.node_ids,
                    'severity': issue.severity
                }
                for issue in self.errors + self.warnings + self.suggestions
            ]
        }


def validate_workflow(workflow_graph: WorkflowGraph) -> ValidationReport:
    """
    Convenience function to validate a workflow graph.

    Args:
        workflow_graph: The workflow graph to validate

    Returns:
        ValidationReport
    """
    validator = WorkflowValidator()
    return validator.validate(workflow_graph)
