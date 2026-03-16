"""
Demo Script for Multimodal Logic Bridge

This script demonstrates the complete pipeline with a sample image.
"""

import asyncio
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import pipeline
from app.pipelines.processing_pipeline import ProcessingPipeline


def create_sample_image():
    """
    Create a sample whiteboard image for demonstration.
    Returns a numpy array representing the image.
    """
    # Create white background
    image = np.ones((600, 800, 3), dtype=np.uint8) * 255

    # Draw shapes
    # Start (circle)
    cv2.circle(image, (100, 300), 40, (0, 0, 0), 3)
    cv2.putText(image, "Start", (70, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Process 1 (rectangle)
    cv2.rectangle(image, (200, 260), (400, 340), (0, 0, 0), 3)
    cv2.putText(image, "Check", (270, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(image, "Email", (270, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Decision (diamond)
    pts = np.array([[500, 220], [600, 300], [500, 380], [400, 300]], np.int32)
    cv2.polylines(image, [pts], True, (0, 0, 0), 3)
    cv2.putText(image, "Urgent?", (460, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    # Process 2 - Reply (rectangle)
    cv2.rectangle(image, (650, 150), (750, 230), (0, 0, 0), 3)
    cv2.putText(image, "Reply", (670, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    # Process 3 - Archive (rectangle)
    cv2.rectangle(image, (650, 370), (750, 450), (0, 0, 0), 3)
    cv2.putText(image, "Archive", (660, 415), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    # End (circle)
    cv2.circle(image, (500, 500), 40, (0, 0, 0), 3)
    cv2.putText(image, "End", (485, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Draw arrows
    # Start -> Process 1
    cv2.arrowedLine(image, (140, 300), (200, 300), (0, 0, 0), 2, tipLength=0.05)

    # Process 1 -> Decision
    cv2.arrowedLine(image, (400, 300), (450, 300), (0, 0, 0), 2, tipLength=0.05)

    # Decision -> Reply (Yes)
    cv2.arrowedLine(image, (550, 250), (650, 190), (0, 0, 0), 2, tipLength=0.05)
    cv2.putText(image, "Yes", (590, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Decision -> Archive (No)
    cv2.arrowedLine(image, (550, 350), (650, 410), (0, 0, 0), 2, tipLength=0.05)
    cv2.putText(image, "No", (590, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Reply -> End
    cv2.arrowedLine(image, (700, 230), (540, 460), (0, 0, 0), 2, tipLength=0.05)

    # Archive -> End
    cv2.arrowedLine(image, (700, 370), (540, 480), (0, 0, 0), 2, tipLength=0.05)

    return image


async def main():
    """Run the demo."""
    print("=" * 60)
    print("Multimodal Logic Bridge - Demo")
    print("=" * 60)
    print()

    # Create sample image
    print("Creating sample whiteboard image...")
    image = create_sample_image()

    # Save sample image
    output_dir = Path("data/demo")
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = output_dir / "sample_workflow.png"
    cv2.imwrite(str(sample_path), image)
    print(f"Sample image saved to: {sample_path}")
    print()

    # Initialize pipeline
    print("Initializing processing pipeline...")
    pipeline = ProcessingPipeline()
    print("Pipeline ready!")
    print()

    # Process image
    print("Processing image...")
    print("-" * 60)

    try:
        result = await pipeline.process(image, use_llm=False)

        if result.status == "completed":
            print("✓ Processing completed successfully!")
            print()

            # Display results
            if result.workflow_graph:
                print("Workflow Graph:")
                print(f"  Nodes: {len(result.workflow_graph.nodes)}")
                print(f"  Edges: {len(result.workflow_graph.edges)}")
                print()

                print("Nodes:")
                for node in result.workflow_graph.nodes:
                    print(f"  - {node.id}: {node.type.value} - '{node.label}'")
                print()

                print("Edges:")
                for edge in result.workflow_graph.edges:
                    label = f" ({edge.label})" if edge.label else ""
                    print(f"  - {edge.source} -> {edge.target}{label}")
                print()

            if result.summary:
                print("Summary:")
                print(result.summary)
                print()

            if result.task_list:
                print("Task List:")
                for i, task in enumerate(result.task_list, 1):
                    print(f"  {i}. {task}")
                print()

            if result.validation_report:
                report = result.validation_report
                print("Validation Report:")
                print(f"  Valid: {report.get('is_valid', False)}")
                if report.get('errors'):
                    print(f"  Errors: {len(report['errors'])}")
                if report.get('warnings'):
                    print(f"  Warnings: {len(report['warnings'])}")
                print()

            if result.python_code:
                print("Generated Python Code:")
                print("-" * 60)
                # Print first 50 lines
                lines = result.python_code.split('\n')[:50]
                for line in lines:
                    print(line)
                print("...")
                print("-" * 60)

            # Save results
            results_file = output_dir / "results.json"
            import json
            with open(results_file, 'w') as f:
                json.dump(result.dict(), f, indent=2, default=str)
            print(f"\nResults saved to: {results_file}")

        else:
            print(f"✗ Processing failed: {result.error_message}")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()

    print()
    print("=" * 60)
    print("Demo completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
