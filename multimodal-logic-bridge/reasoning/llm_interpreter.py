"""
LLM Reasoning Module

Interprets workflow graphs using Large Language Models to generate
natural language explanations, insights, and recommendations.
"""

import os
import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from app.models.schemas import WorkflowGraph, NodeType

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for LLM client."""
    provider: str = os.getenv("LLM_PROVIDER", "google")  # google, openai, anthropic, local
    model: str = os.getenv("LLM_MODEL", "gemini-1.5-pro")
    api_key: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 2000
    base_url: Optional[str] = None  # For local models


class LLMInterpreter:
    """
    Interprets workflow graphs using LLM for intelligent analysis.

    Capabilities:
    - Generate natural language summaries
    - Explain workflow logic
    - Identify potential improvements
    - Answer questions about the workflow
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize LLM interpreter.

        Args:
            config: LLM configuration
        """
        self.config = config or LLMConfig()
        
        # Determine provider automatically if not specified
        if not os.getenv("LLM_PROVIDER"):
            if os.getenv("GOOGLE_API_KEY"):
                self.config.provider = "google"
                self.config.model = os.getenv("GOOGLE_MODEL", "gemini-1.5-pro")
            elif os.getenv("OPENAI_API_KEY"):
                self.config.provider = "openai"
                self.config.model = os.getenv("OPENAI_MODEL", "gpt-4")
            elif os.getenv("ANTHROPIC_API_KEY"):
                self.config.provider = "anthropic"
                self.config.model = os.getenv("ANTHROPIC_MODEL", "claude-3-opus-20240229")

        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize the LLM client based on configuration."""
        if self.config.provider == "google":
            try:
                import google.generativeai as genai
                api_key = self.config.api_key or os.getenv("GOOGLE_API_KEY")
                if not api_key:
                    raise ValueError("GOOGLE_API_KEY not found in environment")
                genai.configure(api_key=api_key)
                self.client = genai.GenerativeModel(self.config.model)
                logger.info(f"Initialized Google Gemini client with model {self.config.model}")
            except ImportError:
                logger.error("google-generativeai package not installed. Install with: pip install google-generativeai")
                raise
            except Exception as e:
                logger.error(f"Failed to initialize Gemini: {e}")
                raise

        elif self.config.provider == "openai":
            try:
                import openai
                self.client = openai.OpenAI(
                    api_key=self.config.api_key or os.getenv("OPENAI_API_KEY"),
                    base_url=self.config.base_url
                )
                logger.info("Initialized OpenAI client")
            except ImportError:
                logger.error("OpenAI package not installed. Install with: pip install openai")
                raise

        elif self.config.provider == "anthropic":
            try:
                import anthropic
                self.client = anthropic.Anthropic(
                    api_key=self.config.api_key or os.getenv("ANTHROPIC_API_KEY")
                )
                logger.info("Initialized Anthropic client")
            except ImportError:
                logger.error("Anthropic package not installed. Install with: pip install anthropic")
                raise

        elif self.config.provider == "local":
            logger.info("Using local LLM - ensure local server is running")

        else:
            raise ValueError(f"Unknown LLM provider: {self.config.provider}")

    def generate_summary(self, workflow_graph: WorkflowGraph) -> str:
        """
        Generate a natural language summary of the workflow.

        Args:
            workflow_graph: The workflow graph to summarize

        Returns:
            Human-readable summary
        """
        prompt = self._build_summary_prompt(workflow_graph)
        return self._call_llm(prompt)

    def explain_step(self, workflow_graph: WorkflowGraph,
                   node_id: str) -> str:
        """
        Explain a specific step in the workflow.

        Args:
            workflow_graph: The workflow graph
            node_id: ID of the node to explain

        Returns:
            Explanation of the step
        """
        prompt = self._build_explanation_prompt(workflow_graph, node_id)
        return self._call_llm(prompt)

    def suggest_improvements(self, workflow_graph: WorkflowGraph,
                            validation_report: Optional[Dict] = None) -> List[str]:
        """
        Suggest improvements for the workflow.

        Args:
            workflow_graph: The workflow graph
            validation_report: Optional validation issues

        Returns:
            List of improvement suggestions
        """
        prompt = self._build_improvement_prompt(workflow_graph, validation_report)
        response = self._call_llm(prompt)

        # Parse suggestions from response
        suggestions = [s.strip() for s in response.split('\n') if s.strip()]
        return suggestions

    def answer_question(self, workflow_graph: WorkflowGraph,
                       question: str) -> str:
        """
        Answer a question about the workflow.

        Args:
            workflow_graph: The workflow graph
            question: User's question

        Returns:
            Answer to the question
        """
        prompt = self._build_qa_prompt(workflow_graph, question)
        return self._call_llm(prompt)

    def _build_summary_prompt(self, workflow_graph: WorkflowGraph) -> str:
        """Build prompt for workflow summary."""
        workflow_json = self._graph_to_json(workflow_graph)

        prompt = f"""You are a workflow analysis expert. Analyze the following workflow and provide a clear, concise summary.

Workflow Data:
{json.dumps(workflow_json, indent=2)}

Provide a summary that includes:
1. What the workflow does (main purpose)
2. The key steps involved
3. Any decision points or branches
4. The overall flow from start to finish

Keep the summary professional and suitable for an executive audience (2-3 paragraphs)."""

        return prompt

    def _build_explanation_prompt(self, workflow_graph: WorkflowGraph,
                                  node_id: str) -> str:
        """Build prompt for step explanation."""
        node = next((n for n in workflow_graph.nodes if n.id == node_id), None)
        if not node:
            return f"Node {node_id} not found."

        workflow_json = self._graph_to_json(workflow_graph)

        prompt = f"""Explain the following step in the workflow:

Step: {node.label or node.id}
Type: {node.type}
Text: {node.text or 'N/A'}

Full Workflow Context:
{json.dumps(workflow_json, indent=2)}

Explain:
1. What this step does
2. When it is executed
3. What happens after this step
4. Any conditions or decisions involved"""

        return prompt

    def _build_improvement_prompt(self, workflow_graph: WorkflowGraph,
                                 validation_report: Optional[Dict]) -> str:
        """Build prompt for improvement suggestions."""
        workflow_json = self._graph_to_json(workflow_graph)

        validation_info = ""
        if validation_report:
            validation_info = f"""
Validation Issues:
- Errors: {validation_report.get('errors', [])}
- Warnings: {validation_report.get('warnings', [])}
- Suggestions: {validation_report.get('suggestions', [])}
"""

        prompt = f"""Analyze the following workflow and suggest improvements.

Workflow Data:
{json.dumps(workflow_json, indent=2)}
{validation_info}

Suggest specific improvements for:
1. Clarity and readability
2. Efficiency
3. Error handling
4. Completeness

Provide 3-5 actionable suggestions, one per line."""

        return prompt

    def _build_qa_prompt(self, workflow_graph: WorkflowGraph,
                        question: str) -> str:
        """Build prompt for question answering."""
        workflow_json = self._graph_to_json(workflow_graph)

        prompt = f"""You are a workflow analysis assistant. Answer the following question based on the workflow data.

Workflow Data:
{json.dumps(workflow_json, indent=2)}

Question: {question}

Provide a clear, accurate answer based on the workflow structure."""

        return prompt

    def _graph_to_json(self, workflow_graph: WorkflowGraph) -> Dict[str, Any]:
        """Convert workflow graph to JSON representation."""
        return {
            "nodes": [
                {
                    "id": n.id,
                    "type": n.type.value,
                    "label": n.label,
                    "text": n.text
                }
                for n in workflow_graph.nodes
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "label": e.label
                }
                for e in workflow_graph.edges
            ]
        }

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM with the given prompt."""
        if self.config.provider == "google":
            return self._call_gemini(prompt)
        elif self.config.provider == "openai":
            return self._call_openai(prompt)
        elif self.config.provider == "anthropic":
            return self._call_anthropic(prompt)
        elif self.config.provider == "local":
            return self._call_local(prompt)
        else:
            raise ValueError(f"Unknown provider: {self.config.provider}")

    def _call_gemini(self, prompt: str) -> str:
        """Call Google Gemini API."""
        try:
            response = self.client.generate_content(
                prompt,
                generation_config={
                    "temperature": self.config.temperature,
                    "max_output_tokens": self.config.max_tokens,
                }
            )
            return response.text
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return f"Error calling Gemini: {str(e)}"

    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": "You are a workflow analysis expert."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            return f"Error calling LLM: {str(e)}"

    def _call_anthropic(self, prompt: str) -> str:
        """Call Anthropic API."""
        try:
            response = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            return f"Error calling LLM: {str(e)}"

    def _call_local(self, prompt: str) -> str:
        """Call local LLM server."""
        import requests

        try:
            response = requests.post(
                self.config.base_url or "http://localhost:8000/v1/chat/completions",
                json={
                    "model": self.config.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"Local LLM error: {e}")
            return f"Error calling local LLM: {str(e)}"


class FallbackInterpreter:
    """
    Fallback interpreter that doesn't require LLM API.

    Uses rule-based analysis for when LLM is unavailable.
    """

    def generate_summary(self, workflow_graph: WorkflowGraph) -> str:
        """Generate a basic summary without LLM."""
        node_count = len(workflow_graph.nodes)
        edge_count = len(workflow_graph.edges)

        start_nodes = [n for n in workflow_graph.nodes if n.type == NodeType.START]
        end_nodes = [n for n in workflow_graph.nodes if n.type == NodeType.END]
        decision_nodes = [n for n in workflow_graph.nodes if n.type == NodeType.DECISION]

        summary = f"""This workflow contains {node_count} steps connected by {edge_count} transitions.

"""

        if start_nodes:
            summary += f"Starting point: {start_nodes[0].label or 'Start'}\n"

        if end_nodes:
            summary += f"Ending point: {end_nodes[0].label or 'End'}\n"

        if decision_nodes:
            summary += f"\nDecision points: {len(decision_nodes)}\n"
            for d in decision_nodes:
                summary += f"  - {d.label or d.id}\n"

        summary += "\nWorkflow steps:\n"
        for node in workflow_graph.nodes:
            if node.type not in [NodeType.START, NodeType.END]:
                summary += f"  - {node.label or node.id}\n"

        return summary

    def explain_step(self, workflow_graph: WorkflowGraph,
                    node_id: str) -> str:
        """Explain a step without LLM."""
        node = next((n for n in workflow_graph.nodes if n.id == node_id), None)
        if not node:
            return f"Node {node_id} not found."

        incoming = [e for e in workflow_graph.edges if e.target == node_id]
        outgoing = [e for e in workflow_graph.edges if e.source == node_id]

        explanation = f"Step: {node.label or node.id}\n"
        explanation += f"Type: {node.type.value}\n\n"

        if incoming:
            explanation += "Preceded by:\n"
            for e in incoming:
                source = next((n for n in workflow_graph.nodes if n.id == e.source), None)
                explanation += f"  - {source.label or e.source}\n"

        if outgoing:
            explanation += "\nFollowed by:\n"
            for e in outgoing:
                target = next((n for n in workflow_graph.nodes if n.id == e.target), None)
                label = f" ({e.label})" if e.label else ""
                explanation += f"  - {target.label or e.target}{label}\n"

        return explanation

    def suggest_improvements(self, workflow_graph: WorkflowGraph,
                            validation_report: Optional[Dict] = None) -> List[str]:
        """Suggest improvements without LLM."""
        suggestions = []

        if validation_report:
            if validation_report.get('errors'):
                suggestions.append("Address validation errors before deploying the workflow.")
            if validation_report.get('warnings'):
                suggestions.append("Review and resolve validation warnings.")

        # Check for unlabeled edges
        unlabeled = [e for e in workflow_graph.edges if not e.label]
        if unlabeled:
            suggestions.append(f"Add labels to {len(unlabeled)} unlabeled connections for clarity.")

        # Check for nodes without text
        untexted = [n for n in workflow_graph.nodes if not n.text]
        if untexted:
            suggestions.append(f"Add descriptive text to {len(untexted)} nodes.")

        return suggestions or ["No specific improvements identified."]


def interpret_workflow(workflow_graph: WorkflowGraph,
                      use_llm: bool = True,
                      config: Optional[LLMConfig] = None) -> Dict[str, Any]:
    """
    Convenience function to interpret a workflow.

    Args:
        workflow_graph: The workflow graph
        use_llm: Whether to use LLM or fallback
        config: LLM configuration

    Returns:
        Dictionary with summary, explanation, and suggestions
    """
    if use_llm:
        try:
            interpreter = LLMInterpreter(config)
        except Exception as e:
            logger.warning(f"Failed to initialize LLM interpreter: {e}. Using fallback.")
            interpreter = FallbackInterpreter()
    else:
        interpreter = FallbackInterpreter()

    return {
        'summary': interpreter.generate_summary(workflow_graph),
        'suggestions': interpreter.suggest_improvements(workflow_graph)
    }
