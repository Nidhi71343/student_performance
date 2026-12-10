"""Launch the prediction API with a Windows-safe, guarded entry point."""

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the student academic-failure prediction API.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address; use 0.0.0.0 inside containers")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    uvicorn.run("api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()