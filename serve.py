#!/usr/bin/env python3
"""CLI script to launch the SECOM prediction web service."""

import argparse

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="SECOM Prediction Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    print(f"Starting SECOM Prediction Server at http://{args.host}:{args.port}")
    uvicorn.run("src.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
