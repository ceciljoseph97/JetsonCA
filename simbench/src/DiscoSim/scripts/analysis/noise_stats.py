"""Background level vs target range, real vs sim (channel 0, frames 1+)."""
import sys, glob, numpy as np
def binned(files):
    out = {"near(<10)": [], "mid(10-20)": [], "far(>20)": []}
    for f in files:
        x = np.load(f)[1:, 0]
        for fr in x:
            pk = np.unravel_index(fr.argmax(), fr.shape)[0]
            bg = np.median(fr)
            k = "near(<10)" if pk < 10 else ("mid(10-20)" if pk <= 20 else "far(>20)")
            out[k].append((bg, fr.mean()))
    return {k: (len(v), round(float(np.mean([a for a, _ in v])), 3) if v else None, round(float(np.mean([b for _, b in v])), 3) if v else None) for k, v in out.items()}
for d in sys.argv[1:]:
    print(d, binned(sorted(glob.glob(f"{d}/radar1/*.npy"))), "| radar2:" , binned(sorted(glob.glob(f"{d}/radar2/*.npy"))) if "walking/" not in d else "")
