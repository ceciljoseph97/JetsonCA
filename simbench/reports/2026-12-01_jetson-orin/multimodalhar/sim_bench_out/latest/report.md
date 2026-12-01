# Multimodal HAR x DiscoSim benchmark bench_20261201_190545: **FAIL**

Scene `None`, radars `None` @ None Hz, camera None (NOT rendered: None), seed None; None s simulated (None) in None s wall.

**PyInstallerImportError at stage `boot`**: Failed to load dynlib/dll '/home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal/ifxradarsdk/lib/libsdk_base.so'. Most likely this dynlib/dll was not found when the application was frozen.

```
Traceback (most recent call last):
  File "pyimod03_ctypes.py", line 53, in __init__
  File "ctypes/__init__.py", line 374, in __init__
OSError: /home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal/ifxradarsdk/lib/libsdk_base.so: cannot open shared object file: No such file or directory

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "sim_bench.py", line 571, in main_crossattention
  File "<frozen importlib._bootstrap>", line 1027, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1006, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 688, in _load_unlocked
  File "pyimod02_importers.py", line 457, in exec_module
  File "gui_app.py", line 52, in <module>
    from radar_utils import (
  File "<frozen importlib._bootstrap>", line 1027, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1006, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 688, in _load_unlocked
  File "pyimod02_importers.py", line 457, in exec_module
  File "radar_utils.py", line 22, in <module>
    from ifxradarsdk.common.exceptions import ErrorFrameAcquisitionFailed
  File "<frozen importlib._bootstrap>", line 1027, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1006, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 688, in _load_unlocked
  File "pyimod02_importers.py", line 457, in exec_module
  File "ifxradarsdk/__init__.py", line 8, in <module>
  File "<frozen importlib._bootstrap>", line 1027, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1006, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 688, in _load_unlocked
  File "pyimod02_importers.py", line 457, in exec_module
  File "ifxradarsdk/common/sdk_base.py", line 97, in <module>
  File "ifxradarsdk/common/sdk_base.py", line 69, in __load_cdll
  File "ifxradarsdk/common/cdll_helper.py", line 60, in load_library
  File "pyimod03_ctypes.py", line 55, in __init__
pyimod03_ctypes.install.<locals>.PyInstallerImportError: Failed to load dynlib/dll '/home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal/ifxradarsdk/lib/libsdk_base.so'. Most likely this dynlib/dll was not found when the application was frozen.

```

Environment: {'python': '3.10.20', 'os': 'Linux-5.15.148-tegra-aarch64-with-glibc2.35', 'cpu_count': 6, 'ci': False, 'commit': None, 'pipeline': None, 'torch': '2.10.0', 'cuda': True, 'gpu': 'Orin', 'tk': 'tkinter'}
Roots: {'repo': '/home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal', 'discosim': '/home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal'}
