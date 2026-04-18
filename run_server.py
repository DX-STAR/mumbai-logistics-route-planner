import os
import sys

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Starting Mumbai Route Planner server...")
print("Python path:", sys.path[0])
print("Current directory:", os.getcwd())

try:
    import uvicorn
    from api.server import app
    
    # Run with explicit settings
    print("Starting server on http://0.0.0.0:8011")
    print("Press Ctrl+C to stop")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8011,
        log_level="info",
        access_log=True
    )
    
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all dependencies are installed:")
    print("pip install fastapi uvicorn")
    
except Exception as e:
    print(f"Server error: {e}")
    print("Check if port 8011 is available")
