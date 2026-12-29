"""Enable running the demo with ``python -m pyscf_demo``."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
