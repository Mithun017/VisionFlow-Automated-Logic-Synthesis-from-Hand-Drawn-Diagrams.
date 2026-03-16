"""
Tests for API Endpoints
"""

import pytest
from fastapi.testclient import TestClient

from main import app


client = TestClient(app)


class TestHealthEndpoints:
    """Test health check endpoints."""

    def test_health_check(self):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_root_endpoint(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        assert "Multimodal Logic Bridge" in response.text


class TestAPIEndpoints:
    """Test API functionality."""

    def test_models_endpoint(self):
        """Test models listing endpoint."""
        response = client.get("/api/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert "shape_detector" in data
        assert "ocr" in data

    def test_health_api_endpoint(self):
        """Test API health endpoint."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


class TestProcessingEndpoints:
    """Test processing endpoints."""

    def test_process_without_image(self):
        """Test process endpoint without image."""
        response = client.post("/api/v1/process")
        assert response.status_code == 422  # Validation error


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
