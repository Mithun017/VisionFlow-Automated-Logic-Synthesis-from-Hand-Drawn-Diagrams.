"""
Graph Builder Module

Constructs a directed graph representation of the workflow
from detected shapes, arrows, and text using NetworkX.
"""

import networkx as nx
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import logging

from app.models.schemas import Node, Edge, WorkflowGraph, NodeType
from vision.shape_detector import DetectedShape, ShapeType
from vision.arrow_detector import DetectedArrow
from ocr.handwriting_reader import TextRegion

logger = logging.getLogger(__name__)


@dataclass
class GraphConstructionConfig:
    """Configuration for graph construction."""
    arrow_to_shape_threshold: float = 50.0  # Max distance for arrow-shape connection
    merge_duplicate_nodes: bool = True
    confidence_threshold: float = 0.3


class WorkflowGraphBuilder:
    """
    Builds a directed graph from detected visual elements.

    Pipeline:
    1. Convert shapes to graph nodes
    2. Convert arrows to graph edges
    3. Associate text with nodes
    4. Validate and clean graph
    """

    def __init__(self, config: Optional[GraphConstructionConfig] = None):
        """
        Initialize graph builder.

        Args:
            config: Graph construction configuration
        """
        self.config = config or GraphConstructionConfig()
        self.graph = nx.DiGraph()

    def build_graph(self,
                   shapes: List[DetectedShape],
                   arrows: List[DetectedArrow],
                   text_regions: List[TextRegion]) -> WorkflowGraph:
        """
        Build workflow graph from detected elements.

        Args:
            shapes: List of detected shapes
            arrows: List of detected arrows
            text_regions: List of detected text regions

        Returns:
            WorkflowGraph with nodes and edges
        """
        logger.info("Starting graph construction")

        # Clear existing graph
        self.graph.clear()

        # Step 1: Create nodes from shapes
        nodes = self._create_nodes(shapes)
        logger.debug(f"Created {len(nodes)} nodes from shapes")

        # Step 2: Associate text with nodes
        nodes = self._associate_text_with_nodes(nodes, text_regions)

        # Step 3: Create edges from arrows
        edges = self._create_edges(arrows, nodes)
        logger.debug(f"Created {len(edges)} edges from arrows")

        # Step 4: Build NetworkX graph for validation
        self._build_networkx_graph(nodes, edges)

        # Step 5: Infer missing connections
        edges = self._infer_missing_connections(nodes, edges)

        # Step 6: Assign node types based on content and connections
        nodes = self._refine_node_types(nodes, edges)

        # Convert to Pydantic models
        workflow_nodes = [
            Node(
                id=node['id'],
                type=node['type'],
                label=node.get('label', ''),
                text=node.get('text', ''),
                confidence=node.get('confidence', 0.0),
                bbox=node.get('bbox'),
                metadata=node.get('metadata', {})
            )
            for node in nodes
        ]

        workflow_edges = [
            Edge(
                source=edge['source'],
                target=edge['target'],
                label=edge.get('label'),
                confidence=edge.get('confidence', 0.0)
            )
            for edge in edges
        ]

        logger.info(f"Graph construction complete: {len(workflow_nodes)} nodes, {len(workflow_edges)} edges")

        return WorkflowGraph(nodes=workflow_nodes, edges=workflow_edges)

    def _create_nodes(self, shapes: List[DetectedShape]) -> List[Dict[str, Any]]:
        """Convert detected shapes to graph nodes."""
        nodes = []

        for i, shape in enumerate(shapes):
            # Map shape type to node type
            type_mapping = {
                ShapeType.RECTANGLE: NodeType.PROCESS,
                ShapeType.DIAMOND: NodeType.DECISION,
                ShapeType.CIRCLE: NodeType.START,  # Will refine later
                ShapeType.OVAL: NodeType.START,
                ShapeType.UNKNOWN: NodeType.PROCESS
            }

            node = {
                'id': f"node_{i}",
                'type': type_mapping.get(shape.shape_type, NodeType.PROCESS),
                'label': '',
                'text': '',
                'confidence': shape.confidence,
                'bbox': shape.bbox,
                'center': shape.center,
                'shape_type': shape.shape_type.value,
                'metadata': {
                    'area': shape.area,
                    'aspect_ratio': shape.aspect_ratio
                }
            }

            nodes.append(node)

        return nodes

    def _associate_text_with_nodes(self,
                                    nodes: List[Dict],
                                    text_regions: List[TextRegion]) -> List[Dict]:
        """Associate OCR text with the most appropriate node."""
        for text in text_regions:
            best_node = None
            min_distance = float('inf')
            best_score = 0

            for node in nodes:
                # Calculate distance from text to node center
                distance = np.linalg.norm(
                    np.array(text.center) - np.array(node['center'])
                )

                # Check if text is inside node bbox
                x, y, w, h = node['bbox']
                text_in_node = (x <= text.center[0] <= x + w and
                               y <= text.center[1] <= y + h)

                # Score based on distance and containment
                score = 1.0 / (1.0 + distance / 100.0)
                if text_in_node:
                    score *= 2.0  # Strong preference for text inside node

                if score > best_score:
                    best_score = score
                    best_node = node
                    min_distance = distance

            # Associate text with best node if close enough
            if best_node and min_distance < self.config.arrow_to_shape_threshold * 2:
                if best_node['text']:
                    best_node['text'] += ' ' + text.text
                else:
                    best_node['text'] = text.text

                # Update label (cleaned text)
                best_node['label'] = self._clean_text(best_node['text'])

        return nodes

    def _clean_text(self, text: str) -> str:
        """Clean extracted text for use as a label."""
        if not text:
            return ""

        # Remove extra whitespace
        cleaned = ' '.join(text.split())

        # Capitalize first letter
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]

        return cleaned

    def _create_edges(self,
                     arrows: List[DetectedArrow],
                     nodes: List[Dict]) -> List[Dict]:
        """Convert detected arrows to graph edges."""
        edges = []

        for i, arrow in enumerate(arrows):
            # Find closest nodes to arrow endpoints
            source_node = self._find_closest_node(arrow.start_point, nodes)
            target_node = self._find_closest_node(arrow.end_point, nodes)

            if source_node and target_node and source_node != target_node:
                edge = {
                    'id': f"edge_{i}",
                    'source': source_node['id'],
                    'target': target_node['id'],
                    'label': arrow.label,
                    'confidence': arrow.confidence,
                    'arrow_data': arrow.to_dict()
                }
                edges.append(edge)

        return edges

    def _find_closest_node(self, point: Tuple[int, int],
                          nodes: List[Dict]) -> Optional[Dict]:
        """Find the node closest to a given point."""
        closest = None
        min_distance = self.config.arrow_to_shape_threshold

        for node in nodes:
            distance = np.linalg.norm(
                np.array(point) - np.array(node['center'])
            )

            if distance < min_distance:
                min_distance = distance
                closest = node

        return closest

    def _build_networkx_graph(self, nodes: List[Dict], edges: List[Dict]):
        """Build NetworkX graph for analysis."""
        self.graph.clear()

        # Add nodes
        for node in nodes:
            self.graph.add_node(
                node['id'],
                type=node['type'],
                label=node.get('label', ''),
                **node.get('metadata', {})
            )

        # Add edges
        for edge in edges:
            self.graph.add_edge(
                edge['source'],
                edge['target'],
                label=edge.get('label'),
                confidence=edge.get('confidence', 0.0)
            )

    def _infer_missing_connections(self,
                                    nodes: List[Dict],
                                    edges: List[Dict]) -> List[Dict]:
        """
        Infer missing connections based on spatial relationships.

        If arrows weren't detected, use spatial proximity to infer edges.
        """
        if len(edges) > 0:
            return edges

        logger.warning("No arrows detected, inferring connections from spatial layout")

        # Sort nodes by position (left-to-right, top-to-bottom)
        sorted_nodes = sorted(nodes, key=lambda n: (n['center'][0], n['center'][1]))

        # Connect nodes in sequence
        for i in range(len(sorted_nodes) - 1):
            edge = {
                'id': f"inferred_edge_{i}",
                'source': sorted_nodes[i]['id'],
                'target': sorted_nodes[i + 1]['id'],
                'label': None,
                'confidence': 0.5,
                'inferred': True
            }
            edges.append(edge)

        return edges

    def _refine_node_types(self,
                          nodes: List[Dict],
                          edges: List[Dict]) -> List[Dict]:
        """
        Refine node types based on graph structure.

        - Nodes with no incoming edges: Start
        - Nodes with no outgoing edges: End
        - Nodes with multiple outgoing edges: Decision
        """
        # Build adjacency lists
        outgoing = {node['id']: [] for node in nodes}
        incoming = {node['id']: [] for node in nodes}

        for edge in edges:
            outgoing[edge['source']].append(edge['target'])
            incoming[edge['target']].append(edge['source'])

        for node in nodes:
            node_id = node['id']
            out_count = len(outgoing[node_id])
            in_count = len(incoming[node_id])

            # Refine based on connectivity
            if in_count == 0:
                node['type'] = NodeType.START
            elif out_count == 0:
                node['type'] = NodeType.END
            elif out_count > 1:
                node['type'] = NodeType.DECISION
            elif node['type'] == NodeType.START and in_count > 0:
                # Start node with incoming edges is actually a process
                node['type'] = NodeType.PROCESS

            # Check text content for clues
            text_lower = node.get('text', '').lower()
            if any(word in text_lower for word in ['start', 'begin']):
                node['type'] = NodeType.START
            elif any(word in text_lower for word in ['end', 'finish', 'stop']):
                node['type'] = NodeType.END
            elif any(word in text_lower for word in ['if', 'check', 'decide', '?']):
                node['type'] = NodeType.DECISION

        return nodes

    def get_networkx_graph(self) -> nx.DiGraph:
        """Get the internal NetworkX graph."""
        return self.graph

    def to_dict(self) -> Dict[str, Any]:
        """Convert graph to dictionary representation."""
        return {
            'nodes': [
                {
                    'id': node,
                    **self.graph.nodes[node]
                }
                for node in self.graph.nodes()
            ],
            'edges': [
                {
                    'source': u,
                    'target': v,
                    **data
                }
                for u, v, data in self.graph.edges(data=True)
            ]
        }


def build_workflow_graph(shapes: List[DetectedShape],
                        arrows: List[DetectedArrow],
                        text_regions: List[TextRegion]) -> WorkflowGraph:
    """
    Convenience function to build workflow graph.

    Args:
        shapes: Detected shapes
        arrows: Detected arrows
        text_regions: Detected text regions

    Returns:
        WorkflowGraph
    """
    builder = WorkflowGraphBuilder()
    return builder.build_graph(shapes, arrows, text_regions)
