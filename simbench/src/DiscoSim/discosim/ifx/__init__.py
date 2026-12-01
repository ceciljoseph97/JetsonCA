"""Infineon 60 GHz FMCW radar gesture data set in DiscoSim.

S. Seifi, T. Sukianto, C. Carbonelli, "60 GHz FMCW Radar Gesture Dataset", IEEE DataPort 2024, doi:10.21227/s12w-cc46,
CC BY 4.0. BGT60TR13C, 58.5-62.5 GHz, 64 samples @ 2 MHz, 32 chirps @ 300 us, 33.3 Hz; 21,000 recordings of
100 frames (raw ADC, 3 RX x 32 chirps x 64 samples); Push, SwipeLeft, SwipeRight, SwipeUp, SwipeDown; 8 people,
6 rooms (person u1 in all 6, u2-u8 in the meeting room). Radar only (no camera).

  dataset.py   names, radar settings, the recording setup (distance 0.6-1.0 m, -30 / 0 / +30 deg, radar 0.95-1.35 m high)
  takes.py     one simulated take: person placement, gesture timing / tempo, body + radar + camera
  process.py   raw frames -> the gestureEdge 32 x 32 range-Doppler tensors (vendored live BGT DSP), shared by real + sim
Tools: python -m discosim.tools.ifx_clips (simulated takes with radar + RGB + depth + thermal), ifx_real (real recordings
in the same layout), ifx_verify (one sample per gesture, real and simulated, for Crossattention/explore_dataset.py).
"""
