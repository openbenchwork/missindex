"""Allow ``python -m missindex``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
