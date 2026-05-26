"""Module entry point so ``python -m vrty`` invokes the CLI."""

import sys

from vrty.cli import main

if __name__ == "__main__":
    sys.exit(main())
