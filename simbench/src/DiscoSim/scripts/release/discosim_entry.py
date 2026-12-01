"""Entry point of the DiscoSim release bundle (PyInstaller): DiscoSim(.exe) = GUI, discosim-cli(.exe) = CLI.
All logic lives in discosim/cli.py (also used by the `discosim` script and `python -m discosim`)."""
import sys

from discosim.cli import main

if __name__ == "__main__":
    sys.exit(main())
