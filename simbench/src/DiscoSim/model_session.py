"""External real-time model session (separate from the simulator GUI).

    python model_session.py                                   # configs/model_config.yaml, simulator on localhost:5556
    python model_session.py --config configs/examples/model_config_onnx.yaml --host 192.168.1.20
    python model_session.py --headless --csv outputs/decisions.csv
Start DiscoSim first (or after: the session keeps trying). See discosim/har/session_app.py."""
from discosim.har.session_app import main

if __name__ == "__main__":
    main()
