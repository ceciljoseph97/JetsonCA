# Scripts (run from the repository root)

| script | what |
| --- | --- |
| `analysis/compare_real_sim.py` | real vs simulated walking: RD frames, range-time, Doppler-time (needs ../Crossattention/data) |
| `analysis/noise_stats.py` | background / noise statistics of clips (`python scripts/analysis/noise_stats.py <clip dirs>`) |
| `probes/probe_chirp.py` | reads the exact BGT60TR13C chirp sequences from the Infineon SDK (device attached) |
| `probes/probe_env.py` | Sionna RT / Mitsuba environment probe |
