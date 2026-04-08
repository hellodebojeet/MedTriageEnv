#!/usr/bin/env python3
"""
Startup script for the MedTriage API server.
This script sets up the Python path correctly to resolve import issues.
"""

import sys
import os
from pathlib import Path

# Add the medtriageenv directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

# Set environment variables
os.environ['MEDTRIAGE_API_KEY'] = 'dev-key'

# Import and run the server
from api.server import run_server

if __name__ == "__main__":
    print("Starting MedTriage API server...")
    print("API Key: dev-key")
    print("Server will be available at: http://localhost:8000")
    print("API Documentation: http://localhost:8000/docs")
    run_server(host="0.0.0.0", port=8000, reload=True)
