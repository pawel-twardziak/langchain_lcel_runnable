#!/usr/bin/env python3
"""
Test runner for runnable.py LCEL examples.
Provides options for different types of testing.
"""

import subprocess
import sys
import os
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(description="Run tests for LCEL examples")
    parser.add_argument(
        "--unit-only",
        action="store_true",
        help="Run only unit tests (no script execution tests)"
    )
    parser.add_argument(
        "--integration-only",
        action="store_true",
        help="Run only integration tests (script execution tests)"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run fast tests only (skip slow tests)"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output"
    )
    parser.add_argument(
        "--mode",
        help="Test specific mode only"
    )

    args = parser.parse_args()

    # Set up test environment
    script_dir = Path(__file__).parent
    os.chdir(script_dir)

    # Build pytest command
    cmd = [sys.executable, "-m", "pytest"]

    if args.verbose:
        cmd.append("-v")

    if args.unit_only:
        cmd.extend(["-m", "not integration"])
    elif args.integration_only:
        cmd.extend(["-m", "integration"])

    if args.fast:
        cmd.extend(["-m", "not slow"])

    if args.mode:
        cmd.extend(["-k", f"test_mode_execution and {args.mode}"])

    cmd.append("test_runnable.py")

    print(f"Running: {' '.join(cmd)}")
    print("-" * 50)

    # Run tests
    try:
        result = subprocess.run(cmd, check=False)
        return result.returncode
    except KeyboardInterrupt:
        print("\nTests interrupted by user")
        return 1
    except Exception as e:
        print(f"Error running tests: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)