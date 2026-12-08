import os
import sys

# Ensure project root is on sys.path so `main` resolves in serverless environments
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
