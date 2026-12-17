"""Allow ``python -m vet_ai_tutor.sync`` to run the sync CLI."""
import sys

from vet_ai_tutor.sync.cli import main

if __name__ == "__main__":
    sys.exit(main())
