"""
Processing Pipeline

Orchestrates the complete workflow extraction pipeline:
1. Image preprocessing
2. Shape detection
3. Arrow detection
4. OCR text extraction
5. Graph construction
6. Validation
7. LLM interpretation
8. Output generation
"""

import time
import logging
from typing import Optional, Dict, Any
import numpy as np

from app.models.schemas import (
    ProcessingResult, ProcessingStatus, WorkflowGraph,
    Node, Edge, ValidationReport
)
from vision.preprocess import ImagePreprocessor
from vision.shape_detector import ShapeDetector
from vision.arrow_detector import ArrowDetector
from ocr.handwriting_reader import HandwritingOCR
from graph_engine.graph_builder import WorkflowGraphBuilder
from graph_engine.workflow_validator import WorkflowValidator
from reasoning.llm_interpreter import LLMInterpreter, FallbackInterpreter
from outputs.summary_generator import SummaryGenerator
from outputs.code_generator import CodeGenerator

logger = logging.getLogger(__name__)


class ProcessingPipeline:
    """
    Main processing pipeline for whiteboard workflow extraction.

    Coordinates all components to transform an image into a structured workflow.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the processing pipeline.

        Args:
            config: Pipeline configuration
        """
        self.config = config or {}

        # Initialize components
        self.preprocessor = ImagePreprocessor(self.config.get('preprocessing'))
        self.shape_detector = ShapeDetector(self.config.get('shape_detection'))
        self.arrow_detector = ArrowDetector(self.config.get('arrow_detection'))
        self.ocr = HandwritingOCR(
            backend=self.config.get('ocr_backend', 'easyocr'),
            config=self.config.get('ocr')
        )
        self.graph_builder = WorkflowGraphBuilder(self.config.get('graph'))
        self.validator = WorkflowValidator()
        self.summary_generator = SummaryGenerator()
        self.code_generator = CodeGenerator()

        # Try to initialize LLM, fall back if not available
        try:
            self.llm_interpreter = LLMInterpreter(self.config.get('llm'))
            self.llm_available = True
        except Exception as e:
            logger.warning(f"LLM not available: {e}. Using fallback interpreter.")
            self.llm_interpreter = FallbackInterpreter()
            self.llm_available = False

    async def process(self, image: np.ndarray,
                     use_llm: bool = True) -> ProcessingResult:
        """
        Process an image through the complete pipeline.

        Args:
            image: Input image (numpy array)
            use_llm: Whether to use LLM for interpretation

        Returns:
            ProcessingResult with all outputs
        """
        start_time = time.time()
        logger.info("Starting processing pipeline")

        try:
            # Step 1: Preprocessing
            logger.info("Step 1: Image preprocessing")
            preprocessed = self.preprocessor.preprocess(image)

            # Step 2: Shape Detection
            logger.info("Step 2: Shape detection")
            shapes = self.shape_detector.detect(
                preprocessed['denoised'],
                preprocessed['binary']
            )
            logger.info(f"Detected {len(shapes)} shapes")

            # Step 3: Arrow Detection
            logger.info("Step 3: Arrow detection")
            arrows = self.arrow_detector.detect(
                preprocessed['denoised'],
                preprocessed['edges'],
                shapes
            )
            logger.info(f"Detected {len(arrows)} arrows")

            # Step 4: OCR Text Extraction
            logger.info("Step 4: OCR text extraction")
            text_regions = self.ocr.extract_text(
                preprocessed['enhanced'],
                regions=[s.bbox for s in shapes]
            )
            logger.info(f"Extracted {len(text_regions)} text regions")

            # Step 5: Graph Construction
            logger.info("Step 5: Graph construction")
            workflow_graph = self.graph_builder.build_graph(
                shapes, arrows, text_regions
            )
            logger.info(f"Built graph with {len(workflow_graph.nodes)} nodes and {len(workflow_graph.edges)} edges")

            # Step 6: Validation
            logger.info("Step 6: Workflow validation")
            validation_report = self.validator.validate(workflow_graph)
            logger.info(f"Validation: {len(validation_report.errors)} errors, {len(validation_report.warnings)} warnings")

            # Step 7: LLM Interpretation (optional)
            summary = None
            if use_llm and self.llm_available:
                logger.info("Step 7: LLM interpretation")
                try:
                    summary = self.llm_interpreter.generate_summary(workflow_graph)
                except Exception as e:
                    logger.warning(f"LLM interpretation failed: {e}")
                    summary = self.llm_interpreter.generate_summary(workflow_graph)
            else:
                summary = self.llm_interpreter.generate_summary(workflow_graph)

            # Step 8: Generate outputs
            logger.info("Step 8: Output generation")
            task_list = self.summary_generator.generate_task_list(workflow_graph)
            python_code = self.code_generator.generate_python(workflow_graph)

            processing_time = time.time() - start_time
            logger.info(f"Pipeline completed in {processing_time:.2f}s")

            return ProcessingResult(
                status=ProcessingStatus.COMPLETED,
                workflow_graph=workflow_graph,
                summary=summary,
                task_list=[t['description'] for t in task_list],
                json_output=workflow_graph.dict(),
                python_code=python_code,
                validation_report=validation_report.dict(),
                processing_time=processing_time
            )

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            processing_time = time.time() - start_time

            return ProcessingResult(
                status=ProcessingStatus.ERROR,
                error_message=str(e),
                processing_time=processing_time
            )

    async def process_step_by_step(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Process image step by step, returning intermediate results.

        Useful for debugging and visualization.

        Args:
            image: Input image

        Returns:
            Dictionary with results from each step
        """
        results = {}

        # Step 1: Preprocessing
        results['preprocessing'] = self.preprocessor.preprocess(image)

        # Step 2: Shape Detection
        shapes = self.shape_detector.detect(
            results['preprocessing']['denoised'],
            results['preprocessing']['binary']
        )
        results['shapes'] = [s.to_dict() for s in shapes]

        # Step 3: Arrow Detection
        arrows = self.arrow_detector.detect(
            results['preprocessing']['denoised'],
            results['preprocessing']['edges'],
            shapes
        )
        results['arrows'] = [a.to_dict() for a in arrows]

        # Step 4: OCR
        text_regions = self.ocr.extract_text(
            results['preprocessing']['enhanced'],
            regions=[s.bbox for s in shapes]
        )
        results['text'] = [t.to_dict() for t in text_regions]

        # Step 5: Graph
        workflow_graph = self.graph_builder.build_graph(
            shapes, arrows, text_regions
        )
        results['graph'] = workflow_graph.dict()

        return results

    def get_status(self) -> Dict[str, Any]:
        """
        Get pipeline status and component information.

        Returns:
            Status dictionary
        """
        return {
            "pipeline": "ready",
            "components": {
                "preprocessor": "loaded",
                "shape_detector": "loaded",
                "arrow_detector": "loaded",
                "ocr": "loaded",
                "graph_builder": "loaded",
                "validator": "loaded",
                "llm_interpreter": "loaded" if self.llm_available else "fallback"
            },
            "llm_available": self.llm_available
        }
