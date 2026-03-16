"""
Summary Generator Module

Generates various human-readable outputs from workflow graphs:
- Executive summaries
- Step-by-step task lists
- Markdown documentation
- Mermaid diagrams
"""

from typing import List, Dict, Any, Optional
import logging

from app.models.schemas import WorkflowGraph, NodeType, Node, Edge

logger = logging.getLogger(__name__)


class SummaryGenerator:
    """
    Generates human-readable summaries and documentation from workflows.
    """

    def __init__(self):
        """Initialize summary generator."""
        pass

    def generate_executive_summary(self, workflow_graph: WorkflowGraph) -> str:
        """
        Generate an executive summary of the workflow.

        Args:
            workflow_graph: The workflow graph

        Returns:
            Executive summary text
        """
        nodes = workflow_graph.nodes
        edges = workflow_graph.edges

        # Count node types
        start_nodes = [n for n in nodes if n.type == NodeType.START]
        end_nodes = [n for n in nodes if n.type == NodeType.END]
        process_nodes = [n for n in nodes if n.type == NodeType.PROCESS]
        decision_nodes = [n for n in nodes if n.type == NodeType.DECISION]

        # Build summary
        summary_parts = []

        summary_parts.append("# Workflow Executive Summary\n")

        # Overview
        summary_parts.append(f"""
## Overview
This workflow consists of **{len(nodes)} steps** connected by **{len(edges)} transitions**.

- **Start Points**: {len(start_nodes)}
- **End Points**: {len(end_nodes)}
- **Process Steps**: {len(process_nodes)}
- **Decision Points**: {len(decision_nodes)}
""")

        # Purpose
        if start_nodes and end_nodes:
            start_label = start_nodes[0].label or "Start"
            end_label = end_nodes[0].label or "End"
            summary_parts.append(f"""
## Purpose
This workflow guides the process from **{start_label}** to **{end_label}**,
""")

            if decision_nodes:
                summary_parts.append(f"incorporating **{len(decision_nodes)} decision point(s)** for conditional branching.")
            else:
                summary_parts.append("following a linear sequence of steps.")

        # Key steps
        summary_parts.append("\n## Key Steps\n")
        for i, node in enumerate(nodes, 1):
            if node.type not in [NodeType.START, NodeType.END]:
                label = node.label or f"Step {i}"
                summary_parts.append(f"{i}. **{label}** ({node.type.value})")

        # Complexity assessment
        complexity = self._assess_complexity(workflow_graph)
        summary_parts.append(f"""

## Complexity Assessment
{complexity}
""")

        return "\n".join(summary_parts)

    def generate_task_list(self, workflow_graph: WorkflowGraph) -> List[Dict[str, Any]]:
        """
        Generate a step-by-step task list.

        Args:
            workflow_graph: The workflow graph

        Returns:
            List of task dictionaries
        """
        tasks = []

        # Build adjacency list
        adjacency = {}
        for edge in workflow_graph.edges:
            if edge.source not in adjacency:
                adjacency[edge.source] = []
            adjacency[edge.source].append((edge.target, edge.label))

        # Find start node
        start_nodes = [n for n in workflow_graph.nodes if n.type == NodeType.START]
        if not start_nodes:
            # Use node with no incoming edges
            incoming = set(e.target for e in workflow_graph.edges)
            start_nodes = [n for n in workflow_graph.nodes if n.id not in incoming]

        if not start_nodes:
            logger.warning("No start node found, using first node")
            start_nodes = [workflow_graph.nodes[0]]

        # Traverse workflow
        visited = set()
        queue = [(start_nodes[0], 1)]

        while queue:
            current, step_num = queue.pop(0)

            if current.id in visited:
                continue

            visited.add(current.id)

            task = {
                'step': step_num,
                'id': current.id,
                'type': current.type.value,
                'description': current.label or current.text or f"Step {step_num}",
                'details': current.text if current.text != current.label else None
            }

            # Add outgoing connections
            outgoing = adjacency.get(current.id, [])
            if outgoing:
                task['next_steps'] = [
                    {'target': t, 'condition': c} for t, c in outgoing
                ]

            tasks.append(task)

            # Add next nodes to queue
            for target_id, _ in outgoing:
                if target_id not in visited:
                    target_node = next((n for n in workflow_graph.nodes if n.id == target_id), None)
                    if target_node:
                        queue.append((target_node, step_num + 1))

        return tasks

    def generate_markdown_documentation(self, workflow_graph: WorkflowGraph) -> str:
        """
        Generate comprehensive Markdown documentation.

        Args:
            workflow_graph: The workflow graph

        Returns:
            Markdown documentation
        """
        lines = []

        lines.append("# Workflow Documentation\n")

        # Overview
        lines.append("## Overview\n")
        lines.append(f"- **Total Steps**: {len(workflow_graph.nodes)}")
        lines.append(f"- **Connections**: {len(workflow_graph.edges)}")
        lines.append("")

        # Node details
        lines.append("## Workflow Steps\n")

        for node in workflow_graph.nodes:
            lines.append(f"### {node.label or node.id}")
            lines.append(f"- **Type**: {node.type.value}")
            lines.append(f"- **ID**: {node.id}")

            if node.text:
                lines.append(f"- **Description**: {node.text}")

            # Incoming edges
            incoming = [e for e in workflow_graph.edges if e.target == node.id]
            if incoming:
                sources = [e.source for e in incoming]
                lines.append(f"- **Preceded by**: {', '.join(sources)}")

            # Outgoing edges
            outgoing = [e for e in workflow_graph.edges if e.source == node.id]
            if outgoing:
                lines.append("- **Followed by**:")
                for edge in outgoing:
                    label = f" ({edge.label})" if edge.label else ""
                    lines.append(f"  - {edge.target}{label}")

            lines.append("")

        # Mermaid diagram
        lines.append("## Visual Representation\n")
        lines.append("```mermaid")
        lines.append(self.generate_mermaid_diagram(workflow_graph))
        lines.append("```")

        return "\n".join(lines)

    def generate_mermaid_diagram(self, workflow_graph: WorkflowGraph) -> str:
        """
        Generate a Mermaid flowchart diagram.

        Args:
            workflow_graph: The workflow graph

        Returns:
            Mermaid diagram syntax
        """
        lines = ["flowchart TD"]

        # Node definitions
        for node in workflow_graph.nodes:
            node_id = node.id.replace("-", "_")
            label = node.label or node.id

            # Escape special characters
            label = label.replace('"', '"')

            # Choose shape based on type
            if node.type == NodeType.START:
                lines.append(f"    {node_id}([\"{label}\"])")
            elif node.type == NodeType.END:
                lines.append(f"    {node_id}([\"{label}\"])")
            elif node.type == NodeType.DECISION:
                lines.append(f"    {node_id}{{'{label}'}}")
            else:
                lines.append(f"    {node_id}[\"{label}\"]")

        # Edges
        for edge in workflow_graph.edges:
            source = edge.source.replace("-", "_")
            target = edge.target.replace("-", "_")

            if edge.label:
                lines.append(f"    {source} --\"{edge.label}\"--> {target}")
            else:
                lines.append(f"    {source} --> {target}")

        return "\n".join(lines)

    def _assess_complexity(self, workflow_graph: WorkflowGraph) -> str:
        """Assess the complexity of the workflow."""
        node_count = len(workflow_graph.nodes)
        edge_count = len(workflow_graph.edges)
        decision_count = len([n for n in workflow_graph.nodes if n.type == NodeType.DECISION])

        if node_count <= 5 and decision_count == 0:
            return "**Low Complexity**: This is a straightforward linear workflow with minimal steps."
        elif node_count <= 10 and decision_count <= 2:
            return "**Medium Complexity**: This workflow has moderate complexity with some branching."
        else:
            return "**High Complexity**: This is a complex workflow with multiple steps and decision points. Consider breaking it into sub-workflows."


def generate_all_outputs(workflow_graph: WorkflowGraph) -> Dict[str, Any]:
    """
    Generate all output formats.

    Args:
        workflow_graph: The workflow graph

    Returns:
        Dictionary with all output formats
    """
    generator = SummaryGenerator()

    return {
        'executive_summary': generator.generate_executive_summary(workflow_graph),
        'task_list': generator.generate_task_list(workflow_graph),
        'markdown': generator.generate_markdown_documentation(workflow_graph),
        'mermaid': generator.generate_mermaid_diagram(workflow_graph)
    }
