"""
Crop Yield AI - Quick Server Launcher
Runs the FastAPI web application on localhost:8000 and automatically opens the browser.
"""

import sys
import webbrowser
import uvicorn

if __name__ == "__main__":
    print("=" * 65)
    print("  Starting Crop Yield Prediction AI Platform")
    print("  URL: http://127.0.0.1:8000")
    print("  API Docs: http://127.0.0.1:8000/docs")
    print("=" * 65)
    
    # Optionally open the browser automatically
    try:
        webbrowser.open("http://127.0.0.1:8000")
    except Exception:
        pass

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
