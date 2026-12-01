"""DiscoSim entry point.

    python main.py                                   # GUI with configs/simulation_config.yaml
    python main.py --config configs/my_setup.yaml    # any YAML / JSON simulation config
    python main.py --selftest outputs/inspect/selftest.png   # automated GUI test (16 checks)
Same as `discosim-gui` or `python -m discosim gui`."""
from discosim.gui.main_window import main

if __name__ == "__main__":          # guard: sensor processes are spawned and re-import this module
    main()
