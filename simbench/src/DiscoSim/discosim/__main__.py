"""python -m discosim <command>: the DiscoSim CLI (discosim/cli.py). The GUI: `python -m discosim gui`, `discosim-gui`
or `python main.py`. (Before 0.16 this module started the GUI directly.)"""
import sys

from discosim.cli import main

if __name__ == "__main__":          # guard: GUI sensor processes are spawned and re-import the main module
    sys.exit(main())
