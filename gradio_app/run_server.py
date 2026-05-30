"""
Gradio Server Launcher
======================

Run: python -m gradio_app.run_server

Launches Gradio interface yang connect ke FastAPI /voice-chat endpoint.
"""

import os
import sys
import argparse
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gradio_app.interface import launch


def main():
    parser = argparse.ArgumentParser(
        description="Launch Gradio frontend untuk voice-chat system"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host address (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port number (default: 7860)"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create public share link"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )
    
    args = parser.parse_args()
    
    print("""
╔════════════════════════════════════════════════════════════════╗
║        🎤 Multilingual Voice Chat - Gradio Frontend            ║
║                  /voice-chat Endpoint Client                   ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    print(f"🚀 Starting Gradio server...")
    print(f"   Host: {args.host}")
    print(f"   Port: {args.port}")
    print(f"   URL:  http://localhost:{args.port}")
    print(f"   Backend: http://localhost:8000")
    print()
    
    if args.debug:
        print("🐛 Debug mode enabled")
    
    try:
        launch(host=args.host, port=args.port, share=args.share)
    except KeyboardInterrupt:
        print("\n\n⛔ Server stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
