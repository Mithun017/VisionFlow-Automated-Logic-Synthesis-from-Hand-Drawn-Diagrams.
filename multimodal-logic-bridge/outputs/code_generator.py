"""
Code Generator Module

Generates executable code from workflow graphs.
Supports Python, JavaScript, and other languages.
"""

from typing import List, Dict, Any, Optional
import logging

from app.models.schemas import WorkflowGraph, NodeType, Node, Edge

logger = logging.getLogger(__name__)


class CodeGenerator:
    """
    Generates executable code from workflow graphs.
    """

    def __init__(self):
        """Initialize code generator."""
        self.indent = "    "

    def generate_python(self, workflow_graph: WorkflowGraph,
                       class_name: str = "Workflow") -> str:
        """
        Generate Python code from workflow graph.

        Args:
            workflow_graph: The workflow graph
            class_name: Name for the generated class

        Returns:
            Python code as string
        """
        lines = []

        # Imports
        lines.append("from typing import Any, Dict, Optional, Callable")
        lines.append("from enum import Enum")
        lines.append("from dataclasses import dataclass")
        lines.append("")

        # Node type enum
        lines.append("class NodeType:")
        lines.append(f"{self.indent}START = 'start'")
        lines.append(f"{self.indent}END = 'end'")
        lines.append(f"{self.indent}PROCESS = 'process'")
        lines.append(f"{self.indent}DECISION = 'decision'")
        lines.append("")

        # Node dataclass
        lines.append("@dataclass")
        lines.append("class WorkflowNode:")
        lines.append(f"{self.indent}id: str")
        lines.append(f"{self.indent}type: str")
        lines.append(f"{self.indent}label: str")
        lines.append(f"{self.indent}action: Optional[Callable] = None")
        lines.append("")

        # Main class
        lines.append(f"class {class_name}:")
        lines.append(f'{self.indent}"""')
        lines.append(f"{self.indent}Auto-generated workflow from whiteboard diagram.")
        lines.append(f'{self.indent}"""')
        lines.append("")

        # Init
        lines.append(f"{self.indent}def __init__(self):")
        lines.append(f"{self.indent}{self.indent}self.nodes = {{}}")
        lines.append(f"{self.indent}{self.indent}self.edges = {{}}")
        lines.append(f"{self.indent}{self.indent}self._build_workflow()")
        lines.append("")

        # Build workflow method
        lines.append(f"{self.indent}def _build_workflow(self):")
        lines.append(f'{self.indent}{self.indent}"""Build the workflow graph."""')

        # Add nodes
        for node in workflow_graph.nodes:
            label = node.label or node.id
            lines.append(f"{self.indent}{self.indent}# {label}")
            lines.append(f"{self.indent}{self.indent}self.nodes['{node.id}'] = WorkflowNode(")
            lines.append(f"{self.indent}{self.indent}{self.indent}id='{node.id}',")
            lines.append(f"{self.indent}{self.indent}{self.indent}type=NodeType.{node.type.value.upper()},")
            lines.append(f"{self.indent}{self.indent}{self.indent}label='{label}'")
            lines.append(f"{self.indent}{self.indent})")

        lines.append("")

        # Add edges
        for edge in workflow_graph.edges:
            label = edge.label or "next"
            lines.append(f"{self.indent}{self.indent}# {edge.source} -> {edge.target}")
            lines.append(f"{self.indent}{self.indent}if '{edge.source}' not in self.edges:")
            lines.append(f"{self.indent}{self.indent}{self.indent}self.edges['{edge.source}'] = []")
            lines.append(f"{self.indent}{self.indent}self.edges['{edge.source}'].append(('{edge.target}', '{label}'))")

        lines.append("")

        # Execute method
        lines.append(f"{self.indent}def execute(self, context: Dict[str, Any] = None) -> Dict[str, Any]:")
        lines.append(f'{self.indent}{self.indent}"""')
        lines.append(f"{self.indent}{self.indent}Execute the workflow.")
        lines.append(f"")
        lines.append(f"{self.indent}{self.indent}Args:")
        lines.append(f"{self.indent}{self.indent}{self.indent}context: Optional context dictionary")
        lines.append(f"")
        lines.append(f"{self.indent}{self.indent}Returns:")
        lines.append(f"{self.indent}{self.indent}{self.indent}Final context state")
        lines.append(f'{self.indent}{self.indent}"""')
        lines.append(f"{self.indent}{self.indent}context = context or {{}}")
        lines.append(f"{self.indent}{self.indent}visited = set()")
        lines.append("")

        # Find start node
        start_nodes = [n for n in workflow_graph.nodes if n.type == NodeType.START]
        if start_nodes:
            start_id = start_nodes[0].id
        else:
            start_id = workflow_graph.nodes[0].id if workflow_graph.nodes else "start"

        lines.append(f"{self.indent}{self.indent}current = '{start_id}'")
        lines.append(f"{self.indent}{self.indent}max_steps = 100  # Prevent infinite loops")
        lines.append(f"{self.indent}{self.indent}steps = 0")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}while current and steps < max_steps:")
        lines.append(f"{self.indent}{self.indent}{self.indent}if current in visited:")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}raise RuntimeError(f'Loop detected at {{current}}')")
        lines.append(f"{self.indent}{self.indent}{self.indent}visited.add(current)")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}node = self.nodes.get(current)")
        lines.append(f"{self.indent}{self.indent}{self.indent}if not node:")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}break")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}# Execute node logic")
        lines.append(f"{self.indent}{self.indent}{self.indent}context = self._execute_node(node, context)")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}# Check if end node")
        lines.append(f"{self.indent}{self.indent}{self.indent}if node.type == NodeType.END:")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}break")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}# Get next node")
        lines.append(f"{self.indent}{self.indent}{self.indent}next_nodes = self.edges.get(current, [])")
        lines.append(f"{self.indent}{self.indent}{self.indent}if not next_nodes:")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}break")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}# Handle decisions")
        lines.append(f"{self.indent}{self.indent}{self.indent}if len(next_nodes) > 1:")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}current = self._make_decision(node, next_nodes, context)")
        lines.append(f"{self.indent}{self.indent}{self.indent}else:")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}current = next_nodes[0][0]")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}steps += 1")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}return context")
        lines.append("")

        # Execute node method
        lines.append(f"{self.indent}def _execute_node(self, node: WorkflowNode,")
        lines.append(f"{self.indent}{self.indent}context: Dict[str, Any]) -> Dict[str, Any]:")
        lines.append(f'{self.indent}{self.indent}"""Execute a single node."""')
        lines.append(f"{self.indent}{self.indent}print(f'Executing: {{node.label}}')")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}if node.action:")
        lines.append(f"{self.indent}{self.indent}{self.indent}return node.action(context)")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}# Default: no-op")
        lines.append(f"{self.indent}{self.indent}return context")
        lines.append("")

        # Decision method
        lines.append(f"{self.indent}def _make_decision(self, node: WorkflowNode,")
        lines.append(f"{self.indent}{self.indent}options: list,")
        lines.append(f"{self.indent}{self.indent}context: Dict[str, Any]) -> str:")
        lines.append(f'{self.indent}{self.indent}"""Make a decision at a branch point."""')
        lines.append(f"{self.indent}{self.indent}print(f'Decision: {{node.label}}')")
        lines.append(f"{self.indent}{self.indent}for target, label in options:")
        lines.append(f"{self.indent}{self.indent}{self.indent}print(f'  - {{label}}: {{target}}')")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}# Default: take first option")
        lines.append(f"{self.indent}{self.indent}return options[0][0]")
        lines.append("")

        # Example usage
        lines.append("# Example usage:")
        lines.append(f"# workflow = {class_name}()")
        lines.append("# result = workflow.execute({'input': 'data'})")
        lines.append("# print(result)")

        return "\n".join(lines)

    def generate_javascript(self, workflow_graph: WorkflowGraph,
                           class_name: str = "Workflow") -> str:
        """
        Generate JavaScript/TypeScript code from workflow graph.

        Args:
            workflow_graph: The workflow graph
            class_name: Name for the generated class

        Returns:
            JavaScript code as string
        """
        lines = []

        lines.append(f"/**")
        lines.append(f" * Auto-generated workflow from whiteboard diagram.")
        lines.append(f" */")
        lines.append("")

        # Node type enum
        lines.append("const NodeType = {")
        lines.append(f"{self.indent}START: 'start',")
        lines.append(f"{self.indent}END: 'end',")
        lines.append(f"{self.indent}PROCESS: 'process',")
        lines.append(f"{self.indent}DECISION: 'decision'")
        lines.append("};")
        lines.append("")

        # Main class
        lines.append(f"class {class_name} {{")
        lines.append(f"{self.indent}constructor() {{")
        lines.append(f"{self.indent}{self.indent}this.nodes = {{}};")
        lines.append(f"{self.indent}{self.indent}this.edges = {{}};")
        lines.append(f"{self.indent}{self.indent}this._buildWorkflow();")
        lines.append(f"{self.indent}}}")
        lines.append("")

        # Build workflow
        lines.append(f"{self.indent}_buildWorkflow() {{")

        # Add nodes
        for node in workflow_graph.nodes:
            label = node.label or node.id
            lines.append(f"{self.indent}{self.indent}// {label}")
            lines.append(f"{self.indent}{self.indent}this.nodes['{node.id}'] = {{")
            lines.append(f"{self.indent}{self.indent}{self.indent}id: '{node.id}',")
            lines.append(f"{self.indent}{self.indent}{self.indent}type: NodeType.{node.type.value.upper()},")
            lines.append(f"{self.indent}{self.indent}{self.indent}label: '{label}',")
            lines.append(f"{self.indent}{self.indent}{self.indent}action: null")
            lines.append(f"{self.indent}{self.indent}}};")

        lines.append("")

        # Add edges
        for edge in workflow_graph.edges:
            label = edge.label or "next"
            lines.append(f"{self.indent}{self.indent}// {edge.source} -> {edge.target}")
            lines.append(f"{self.indent}{self.indent}if (!this.edges['{edge.source}']) {{")
            lines.append(f"{self.indent}{self.indent}{self.indent}this.edges['{edge.source}'] = [];")
            lines.append(f"{self.indent}{self.indent}}}")
            lines.append(f"{self.indent}{self.indent}this.edges['{edge.source}'].push({{target: '{edge.target}', label: '{label}'}});")

        lines.append(f"{self.indent}}}")
        lines.append("")

        # Execute method
        lines.append(f"{self.indent}async execute(context = {{}}) {{")
        lines.append(f"{self.indent}{self.indent}const visited = new Set();")
        lines.append("")

        # Find start node
        start_nodes = [n for n in workflow_graph.nodes if n.type == NodeType.START]
        start_id = start_nodes[0].id if start_nodes else (workflow_graph.nodes[0].id if workflow_graph.nodes else "start")

        lines.append(f"{self.indent}{self.indent}let current = '{start_id}';")
        lines.append(f"{self.indent}{self.indent}const maxSteps = 100;")
        lines.append(f"{self.indent}{self.indent}let steps = 0;")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}while (current && steps < maxSteps) {{")
        lines.append(f"{self.indent}{self.indent}{self.indent}if (visited.has(current)) {{")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}throw new Error(`Loop detected at ${{current}}`);")
        lines.append(f"{self.indent}{self.indent}{self.indent}}}")
        lines.append(f"{self.indent}{self.indent}{self.indent}visited.add(current);")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}const node = this.nodes[current];")
        lines.append(f"{self.indent}{self.indent}{self.indent}if (!node) break;")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}// Execute node")
        lines.append(f"{self.indent}{self.indent}{self.indent}context = await this._executeNode(node, context);")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}// Check if end")
        lines.append(f"{self.indent}{self.indent}{self.indent}if (node.type === NodeType.END) break;")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}// Get next")
        lines.append(f"{self.indent}{self.indent}{self.indent}const nextNodes = this.edges[current] || [];")
        lines.append(f"{self.indent}{self.indent}{self.indent}if (nextNodes.length === 0) break;")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}if (nextNodes.length > 1) {{")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}current = await this._makeDecision(node, nextNodes, context);")
        lines.append(f"{self.indent}{self.indent}{self.indent}}} else {{")
        lines.append(f"{self.indent}{self.indent}{self.indent}{self.indent}current = nextNodes[0].target;")
        lines.append(f"{self.indent}{self.indent}{self.indent}}}")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}{self.indent}steps++;")
        lines.append(f"{self.indent}{self.indent}}}")
        lines.append("")
        lines.append(f"{self.indent}{self.indent}return context;")
        lines.append(f"{self.indent}}}")
        lines.append("")

        # Execute node
        lines.append(f"{self.indent}async _executeNode(node, context) {{")
        lines.append(f"{self.indent}{self.indent}console.log(`Executing: ${{node.label}}`);")
        lines.append(f"{self.indent}{self.indent}if (node.action) {{")
        lines.append(f"{self.indent}{self.indent}{self.indent}return await node.action(context);")
        lines.append(f"{self.indent}{self.indent}}}")
        lines.append(f"{self.indent}{self.indent}return context;")
        lines.append(f"{self.indent}}}")
        lines.append("")

        # Make decision
        lines.append(f"{self.indent}async _makeDecision(node, options, context) {{")
        lines.append(f"{self.indent}{self.indent}console.log(`Decision: ${{node.label}}`);")
        lines.append(f"{self.indent}{self.indent}options.forEach(opt => console.log(`  - ${{opt.label}}: ${{opt.target}}`));")
        lines.append(f"{self.indent}{self.indent}return options[0].target;")
        lines.append(f"{self.indent}}}")
        lines.append("}")
        lines.append("")

        # Export
        lines.append(f"module.exports = {{ {class_name}, NodeType }};")

        return "\n".join(lines)

    def generate_json_schema(self, workflow_graph: WorkflowGraph) -> Dict[str, Any]:
        """
        Generate JSON Schema representation of the workflow.

        Args:
            workflow_graph: The workflow graph

        Returns:
            JSON Schema as dictionary
        """
        return {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": "Workflow Definition",
            "type": "object",
            "properties": {
                "nodes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "type": {"enum": ["start", "end", "process", "decision"]},
                            "label": {"type": "string"},
                            "text": {"type": "string"}
                        },
                        "required": ["id", "type"]
                    }
                },
                "edges": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source": {"type": "string"},
                            "target": {"type": "string"},
                            "label": {"type": "string"}
                        },
                        "required": ["source", "target"]
                    }
                }
            },
            "required": ["nodes", "edges"]
        }

    def generate_bpmn(self, workflow_graph: WorkflowGraph) -> str:
        """
        Generate BPMN 2.0 XML from workflow graph.

        Args:
            workflow_graph: The workflow graph

        Returns:
            BPMN XML as string
        """
        lines = []

        lines.append('<?xml version="1.0" encoding="UTF-8"?>')
        lines.append('<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL" id="definitions">')
        lines.append(f'{self.indent}<process id="process" isExecutable="true">')

        # Generate elements
        for node in workflow_graph.nodes:
            if node.type == NodeType.START:
                lines.append(f'{self.indent}{self.indent}<startEvent id="{node.id}" name="{node.label or node.id}"/>')
            elif node.type == NodeType.END:
                lines.append(f'{self.indent}{self.indent}<endEvent id="{node.id}" name="{node.label or node.id}"/>')
            elif node.type == NodeType.DECISION:
                lines.append(f'{self.indent}{self.indent}<exclusiveGateway id="{node.id}" name="{node.label or node.id}"/>')
            else:
                lines.append(f'{self.indent}{self.indent}<task id="{node.id}" name="{node.label or node.id}"/>')

        # Generate sequences
        for edge in workflow_graph.edges:
            label_attr = f' name="{edge.label}"' if edge.label else ""
            lines.append(f'{self.indent}{self.indent}<sequenceFlow id="flow_{edge.source}_{edge.target}" '
                        f'sourceRef="{edge.source}" targetRef="{edge.target}"{label_attr}/>')

        lines.append(f'{self.indent}</process>')
        lines.append('</definitions>')

        return "\n".join(lines)


def generate_code(workflow_graph: WorkflowGraph,
                 language: str = "python") -> str:
    """
    Convenience function to generate code.

    Args:
        workflow_graph: The workflow graph
        language: Target language (python, javascript, bpmn)

    Returns:
        Generated code
    """
    generator = CodeGenerator()

    if language.lower() == "python":
        return generator.generate_python(workflow_graph)
    elif language.lower() in ["javascript", "js", "typescript", "ts"]:
        return generator.generate_javascript(workflow_graph)
    elif language.lower() == "bpmn":
        return generator.generate_bpmn(workflow_graph)
    else:
        raise ValueError(f"Unsupported language: {language}")
