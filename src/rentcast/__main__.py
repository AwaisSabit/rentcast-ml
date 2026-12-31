"""Allow ``python -m rentcast`` as an alias for the ``rentcast`` command."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
