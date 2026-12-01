import json, sys
sys.path.insert(0, "../Crossattention")      # radar_bgt.PROFILES; run from the repository root with the device attached
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwMetrics, FmcwElementType, FmcwSequenceChirp
from radar_bgt import PROFILES
out = {}
for name, p in PROFILES.items():
    m = FmcwMetrics(range_resolution_m=p["range_resolution_m"], max_range_m=p["max_range_m"],
                    max_speed_m_s=p["max_speed_m_s"], speed_resolution_m_s=p["speed_resolution_m_s"],
                    center_frequency_Hz=60_750_000_000)
    loop = DeviceFmcw.create_sequence_element(FmcwElementType.IFX_SEQ_LOOP)
    chirp = DeviceFmcw.create_sequence_element(FmcwElementType.IFX_SEQ_CHIRP)
    loop.contents.loop.sub_sequence = chirp
    DeviceFmcw.sequence_from_metrics(m, loop.contents)
    c = chirp.contents.chirp
    out[name] = dict(num_chirps=loop.contents.loop.num_repetitions, rep_time_s=loop.contents.loop.repetition_time_s,
                     num_samples=c.num_samples, f0=c.start_frequency_Hz, f1=c.end_frequency_Hz, sample_rate=c.sample_rate_Hz,
                     profile_sample_rate=p["sample_rate_Hz"])
print(json.dumps(out, indent=1))
