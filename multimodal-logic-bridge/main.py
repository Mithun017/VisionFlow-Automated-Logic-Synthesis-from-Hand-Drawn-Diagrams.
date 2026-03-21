"""
Multimodal Logic Bridge: Whiteboard-to-Workflow AI

Main entry point for the FastAPI application.
"""

import os
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv

# Load environment variables FIRST before other imports
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

from app.api.routes import router as api_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Runs startup and shutdown logic.
    """
    # Startup
    logger.info("Starting up Multimodal Logic Bridge API")
    logger.info(f"Environment: {os.getenv('ENVIRONMENT', 'development')}")

    # Check for required dependencies
    try:
        import cv2
        logger.info(f"OpenCV version: {cv2.__version__}")
    except ImportError:
        logger.warning("OpenCV not installed")

    try:
        import numpy
        logger.info(f"NumPy version: {numpy.__version__}")
    except ImportError:
        logger.warning("NumPy not installed")

    try:
        import networkx
        logger.info(f"NetworkX version: {networkx.__version__}")
    except ImportError:
        logger.warning("NetworkX not installed")

    try:
        import easyocr
        logger.info("EasyOCR available")
    except ImportError:
        logger.warning("EasyOCR not installed - OCR functionality limited")

    try:
        import openai
        logger.info("OpenAI SDK available")
    except ImportError:
        logger.warning("OpenAI SDK not installed - LLM features will use fallback")

    yield

    # Shutdown
    logger.info("Shutting down Multimodal Logic Bridge API")


# Create FastAPI application
app = FastAPI(
    title="Multimodal Logic Bridge",
    description="""
    Whiteboard-to-Workflow AI System

    Converts whiteboard flowchart photos into structured digital outputs:
    - Workflow summaries
    - Task lists
    - JSON structures
    - Executable Python code
    """,
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router)

# Mount static files (for frontend)
try:
    app.mount("/static", StaticFiles(directory="frontend/build/static"), name="static")
except RuntimeError:
    logger.warning("Frontend build directory not found")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint - serves frontend or API info."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Multimodal Logic Bridge</title>
        <style>
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 40px 20px;
                line-height: 1.6;
            }
            h1 { color: #333; }
            .endpoint {
                background: #f5f5f5;
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
            }
            .method {
                display: inline-block;
                padding: 3px 8px;
                border-radius: 3px;
                font-size: 12px;
                font-weight: bold;
                margin-right: 10px;
            }
            .post { background: #49cc90; color: white; }
            .get { background: #61affe; color: white; }
            code {
                background: #f0f0f0;
                padding: 2px 6px;
                border-radius: 3px;
                font-family: monospace;
            }
        </style>
    </head>
    <body>
        <h1>🧠 Multimodal Logic Bridge</h1>
        <p>Whiteboard-to-Workflow AI System is running!</p>

        <h2>API Endpoints</h2>

        <div class="endpoint">
            <span class="method post">POST</span>
            <code>/api/v1/process</code>
            <p>Upload an image file to extract workflow</p>
        </div>

        <div class="endpoint">
            <span class="method post">POST</span>
            <code>/api/v1/process-base64</code>
            <p>Process a base64-encoded image</p>
        </div>

        <div class="endpoint">
            <span class="method get">GET</span>
            <code>/api/v1/workflow/{id}/summary</code>
            <p>Get workflow summary</p>
        </div>

        <div class="endpoint">
            <span class="method get">GET</span>
            <code>/api/v1/workflow/{id}/validate</code>
            <p>Validate workflow</p>
        </div>

        <div class="endpoint">
            <span class="method get">GET</span>
            <code>/api/v1/health</code>
            <p>Health check</p>
        </div>

        <p><a href="/docs">📚 API Documentation (Swagger UI)</a></p>
        <p><a href="/redoc">📖 API Documentation (ReDoc)</a></p>
    </body>
    </html>
    """


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "service": "multimodal-logic-bridge"
    }


if __name__ == "__main__":
    import uvicorn
    # Use port from environment or fallback to 8001
    port = int(os.getenv("API_PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)
