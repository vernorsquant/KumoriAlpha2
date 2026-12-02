"""python -m kumori <command> --spec settings.toml   (see kumori/cli.py; campaign.py is the usual way in)"""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
