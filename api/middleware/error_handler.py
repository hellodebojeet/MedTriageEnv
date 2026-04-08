"""
Centralized error handling middleware for MedTriage API.
Follows backend-patterns skill recommendations for error handling.
"""
import traceback
from typing import Union
from fastapi import Request, Response, HTTPException
from fastapi.responses import JSONResponse
from pydantic import ValidationError
import logging

logger = logging.getLogger(__name__)

class MedTriageAPIError(Exception):
    """Base exception for MedTriage API errors."""
    def __init__(self, status_code: int, message: str, details: dict = None):
        self.status_code = status_code
        self.message = message
        self.details = details or {}
        super().__init__(self.message)

class ValidationError(MedTriageAPIError):
    """Raised when input validation fails."""
    def __init__(self, message: str, details: dict = None):
        super().__init__(400, message, details)

class AuthenticationError(MedTriageAPIError):
    """Raised when authentication fails."""
    def __init__(self, message: str = "Authentication failed"):
        super().__init__(401, message)

class AuthorizationError(MedTriageAPIError):
    """Raised when authorization fails."""
    def __init__(self, message: str = "Insufficient permissions"):
        super().__init__(403, message)

class NotFoundError(MedTriageAPIError):
    """Raised when a resource is not found."""
    def __init__(self, message: str = "Resource not found"):
        super().__init__(404, message)

class RateLimitError(MedTriageAPIError):
    """Raised when rate limit is exceeded."""
    def __init__(self, message: str = "Rate limit exceeded"):
        super().__init__(429, message)

async def error_handling_middleware(request: Request, call_next):
    """
    Centralized error handling middleware.
    Catches exceptions and returns appropriate JSON responses.
    """
    try:
        response = await call_next(request)
        return response
    except MedTriageAPIError as exc:
        # Handle known API errors
        logger.warning(f"API Error: {exc.message}", extra={
            "status_code": exc.status_code,
            "details": exc.details,
            "path": request.url.path,
            "method": request.method
        })
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": exc.message,
                "details": exc.details
            }
        )
    except ValidationError as exc:
        # Handle Pydantic validation errors
        logger.warning(f"Validation Error: {exc}", extra={
            "path": request.url.path,
            "method": request.method
        })
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": "Validation failed",
                "details": exc.errors() if hasattr(exc, 'errors') else str(exc)
            }
        )
    except HTTPException as exc:
        # Handle FastAPI HTTP exceptions
        logger.warning(f"HTTP Exception: {exc.detail}", extra={
            "status_code": exc.status_code,
            "path": request.url.path,
            "method": request.method
        })
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": exc.detail
            }
        )
    except Exception as exc:
        # Handle unexpected errors
        logger.error(f"Unexpected Error: {exc}", extra={
            "traceback": traceback.format_exc(),
            "path": request.url.path,
            "method": request.method
        })
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Internal server error",
                "details": "An unexpected error occurred"
            }
        )

def setup_error_handling(app):
    """
    Setup error handling for the FastAPI application.
    """
    app.middleware("http")(error_handling_middleware)
