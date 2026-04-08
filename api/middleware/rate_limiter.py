"""
Rate limiting middleware for MedTriage API.
Follows backend-patterns skill recommendations for rate limiting.
"""
import time
from typing import Dict
from fastapi import Request, Response, HTTPException
from fastapi.responses import JSONResponse
import logging

logger = logging.getLogger(__name__)

class RateLimiter:
    """Simple in-memory rate limiter."""
    def __init__(self):
        self.requests: Dict[str, list] = {}
    
    async def is_allowed(self, key: str, max_requests: int, window_seconds: int) -> bool:
        """Check if a request is allowed based on rate limit."""
        now = time.time()
        window_start = now - window_seconds
        
        # Initialize or clean old requests for this key
        if key not in self.requests:
            self.requests[key] = []
        
        # Remove requests outside the window
        self.requests[key] = [req_time for req_time in self.requests[key] if req_time > window_start]
        
        # Check if limit exceeded
        if len(self.requests[key]) >= max_requests:
            return False
        
        # Add current request
        self.requests[key].append(now)
        return True

# Global rate limiter instance
rate_limiter = RateLimiter()

async def rate_limit_middleware(request: Request, call_next):
    """
    Rate limiting middleware.
    Limits requests per IP address.
    """
    # Skip rate limiting for health checks and docs
    if request.url.path in ["/health", "/docs", "/redoc", "/openapi.json"]:
        return await call_next(request)
    
    # Get client IP (considering proxies)
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        ip = forwarded.split(",")[0].strip()
    else:
        ip = request.client.host if request.client else "unknown"
    
    # Apply rate limit: 100 requests per minute per IP
    if not await rate_limiter.is_allowed(ip, 100, 60):
        logger.warning(f"Rate limit exceeded for IP: {ip}", extra={
            "ip": ip,
            "path": request.url.path,
            "method": request.method
        })
        return JSONResponse(
            status_code=429,
            content={
                "success": False,
                "error": "Rate limit exceeded",
                "details": "Too many requests. Please try again later."
            }
        )
    
    response = await call_next(request)
    return response

def setup_rate_limiting(app):
    """
    Setup rate limiting for the FastAPI application.
    """
    app.middleware("http")(rate_limit_middleware)
