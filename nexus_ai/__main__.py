"""Command-line entry point for Nexus AI."""

import argparse

from . import __version__
from .demo import run_demo


def main() -> None:
    parser = argparse.ArgumentParser(prog="nexus-ai", description="Local-first AI workflow graph foundation")
    parser.add_argument("command", nargs="?", choices=["demo"], default="demo")
    parser.add_argument("--version", action="version", version=f"Nexus AI {__version__}")
    args = parser.parse_args()
    if args.command == "demo":
        print(run_demo())


if __name__ == "__main__":
    main()
