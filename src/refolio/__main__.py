"""``python -m refolio`` — same entry point as the ``refolio`` console script."""

from __future__ import annotations

from refolio.service.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
