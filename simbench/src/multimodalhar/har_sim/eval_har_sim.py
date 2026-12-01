"""Evaluate the simulated-HAR cross-attention model (har_sim_model.py) on a fixed data set and gate it: the CI test of
the model in artifacts/<name>/ (model_card.json there or in har_sim/ holds the people it never trained on, the reference
numbers and the gates).

    python har_sim/eval_har_sim.py --data <eval set>                              # simulated: held-out people, every clock / scene in the set
    python har_sim/eval_har_sim.py --data <eval set> --real-data <real set>       # + real recordings, zero-shot and fine-tuned
    python har_sim/eval_har_sim.py --smoke                                        # no data: load the checkpoints, forward random inputs
    options: --checkpoint artifacts/har_sim_v3_Cdet_s2/best_har_sim.pt  --fine-tuned .../real_finetuned.pt  --out har_sim_out
             --gate (exit 1 below model_card gates)  --require (exit 1, not 77, when the data is missing)  --all-people  --device cpu|cuda

Simulated set: <data>/<clock>/<activity>/<character>@<scene>/{radar1,radar2,camera,depth,thermal,meta,person_boxes}/NN.* (DiscoSim
har_clips layout; pack_eval_set.py builds the CI set). Only the checkpoint's held-out people are scored unless --all-people.
Real set: collect_multimodal.py layout <label>/<session>/...; the fine-tuned model is scored without the clips it was tuned on
(train_har_sim.real_eval: seed / n from the model card). Report: <out>/report.json + report.md (macro-F1, accuracy, per class,
confusion, each stream removed, one sensor type only, ms per clip, difference to the reference numbers).
Exit codes: 0 ok, 1 gate failed / error, 77 data missing (CI: allowed to fail = skipped)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]          # har_sim_model / train_har_sim here, model.py / pcen.py at the repo root

import numpy as np  # noqa: E402

SKIP = 77


def card_for(ckpt):
    for p in (Path(ckpt).parent / "model_card.json", HERE / "model_card.json"):
        if p.is_file():
            c = json.loads(p.read_text())
            if c.get("name") in (None, Path(ckpt).parent.name):
                return c, p
    return {}, None


def load_model(ckpt, weights=None, device="cpu"):
    """checkpoint (state_dict + config) -> model in eval mode; weights: other state_dict file with the same architecture"""
    import torch
    from har_sim_model import MultiSensorCrossAttentionNet
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]; arch = cfg.get("arch", {})
    model = MultiSensorCrossAttentionNet(len(cfg["classes"]), streams=cfg["streams"], modality_dropout=cfg.get("modality_dropout", 0.5),
                                         max_len=max(64, cfg["seq_len"]), enable_human_head=False, gate=arch.get("gate", "pre"),
                                         pool=arch.get("pool", "mean"), radar_dropout=arch.get("radar_dropout", "group"),
                                         age_embed=arch.get("age_embed", False), optical_encoder=arch.get("optical_encoder", "conv"),
                                         optical_pretrained=False)      # weights come from the checkpoint: no ImageNet download
    sd = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"] if weights else ck["state_dict"]
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), cfg


def smoke(a, out):
    """no data: every checkpoint loads strictly and gives finite logits with all / some / no optical streams present"""
    import torch
    res = {}
    for tag, w in (("sim", None), ("fine_tuned", a.fine_tuned if Path(a.fine_tuned).is_file() else None)):
        if tag == "fine_tuned" and w is None:
            continue
        model, cfg = load_model(a.checkpoint, w, a.device); S, T, B = cfg["image_size"], cfg["seq_len"], 2
        x = {}
        for s in cfg["streams"]:
            x[s] = torch.rand(B, T, 3, 32, 32) if s.startswith("radar") else torch.rand(B, T, 3 if s == "rgb" else 1, S, S)
            x[f"age_{s}"] = torch.zeros(B, T); x[f"has_{s}"] = torch.ones(B, dtype=torch.bool)
        x = {k: v.to(a.device) for k, v in x.items()}
        cases = {"all": set(), "radar only": {s for s in cfg["streams"] if not s.startswith("radar")},
                 "no radar1": {"radar1"}, "radar2 absent (real rig)": {"radar2", "depth", "thermal"}}
        r = {}
        with torch.no_grad():
            for name, drop in cases.items():
                pres = {s: torch.full((B,), s not in drop, dtype=torch.bool, device=a.device) for s in cfg["streams"]}
                t0 = time.time(); lo = model(x, pres)["logits"]; ms = (time.time() - t0) * 1e3 / B
                ok = tuple(lo.shape) == (B, len(cfg["classes"])) and bool(torch.isfinite(lo).all())
                r[name] = {"ok": ok, "ms_per_clip": round(ms, 1)}
                if not ok:
                    raise SystemExit(f"smoke {tag}/{name}: logits {tuple(lo.shape)} finite={bool(torch.isfinite(lo).all())}")
        res[tag] = {"parameters_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "cases": r}
        print(f"smoke {tag}: {res[tag]['parameters_M']} M parameters; " + ", ".join(f"{k} {v['ms_per_clip']} ms/clip" for k, v in r.items()), flush=True)
    (out / "smoke.json").write_text(json.dumps(res, indent=1))
    return 0


def sim_eval(a, model, cfg, card, out):
    import torch
    from torch.utils.data import DataLoader
    import train_har_sim as T
    clocks = a.clocks.split(",") if a.clocks else sorted(p.name for p in Path(a.data).iterdir() if p.is_dir() and p.name in ("sync", "async"))
    items = T.discover(a.data, clocks)
    held = {c for c, v in cfg.get("split", {}).items() if v == "test"}
    if not a.all_people:
        seen = sorted({it["character"] for it in items} - held)
        if seen:
            print(f"note: skipping {len(seen)} people the model trained / validated on: {', '.join(seen[:6])}{' ...' if len(seen) > 6 else ''}")
        items = [it for it in items if it["character"] in held]
    if not items:
        return None
    classes, streams = cfg["classes"], cfg["streams"]; arch = cfg.get("arch", {})
    unknown = sorted({it["activity"] for it in items} - set(classes))
    if unknown:
        raise SystemExit(f"activities in the data the model does not know: {unknown}")
    crop = a.crop or arch.get("crop", "none")
    mk = lambda its: DataLoader(T.SimHarDataset(its, classes, streams, cfg["seq_len"], cfg["image_size"], False, 0, crop,
                                                arch.get("crop_margin", 1.25), cfg.get("rgb_mode", "color")),
                                batch_size=a.batch_size, shuffle=False, num_workers=a.workers, collate_fn=T.collate)
    groups = {"radar only": tuple(x for x in streams if not x.startswith("radar")),
              **{f"{x} only": tuple(y for y in streams if y != x) for x in streams if not x.startswith("radar")}}
    rep = {}
    scenes = sorted({it["scene"] for it in items})
    for sc in scenes:
        for ck in clocks:
            te = [it for it in items if it["scene"] == sc and it["clock"] == ck]
            if not te:
                continue
            dl = mk(te); t0 = time.time(); y, p = T.evaluate(model, dl, a.device, streams); dt = time.time() - t0
            f, per = T.macro_f1(y, p, len(classes))
            r = {"macro_f1": f, "acc": float((y == p).mean()), "n": int(len(y)), "people": sorted({it["character"] for it in te}),
                 "per_class_f1": dict(zip(classes, per)) if len(per) == len(classes) else {},
                 "confusion": {classes[i]: {classes[j]: int(((y == i) & (p == j)).sum()) for j in range(len(classes)) if ((y == i) & (p == j)).any()}
                               for i in range(len(classes)) if (y == i).any()},
                 "ms_per_clip": round(dt * 1e3 / max(1, len(y)), 1), "without": {}, "only": {}}
            for s_ in streams + (["radar1+radar2"] if {"radar1", "radar2"} <= set(streams) else []):
                r["without"][s_] = T.macro_f1(*T.evaluate(model, dl, a.device, streams, tuple(s_.split("+"))), len(classes))[0]
            for g, drop in groups.items():
                if len(drop) < len(streams):
                    r["only"][g] = T.macro_f1(*T.evaluate(model, dl, a.device, streams, drop), len(classes))[0]
            key = f"{sc}|{ck}"; rep[key] = r
            refv = card.get("reference", {}).get("sim", {}).get(key)
            print(f"sim {key}: macro-F1 {f:.3f} acc {r['acc']:.3f} ({r['n']} clips, {len(r['people'])} people, {r['ms_per_clip']} ms/clip)"
                  + (f"  reference {refv['macro_f1']:.3f} ({f - refv['macro_f1']:+.3f})" if refv else "")
                  + f"\n    without: " + ", ".join(f"{k} {v:.3f}" for k, v in r["without"].items())
                  + f"\n    only:    " + ", ".join(f"{k} {v:.3f}" for k, v in r["only"].items()), flush=True)
    return rep


def real_eval(a, cfg, card, out):
    """zero-shot (simulation-only model) and fine-tuned model on real recordings, both on the clips not used for fine-tuning"""
    from torch.utils.data import DataLoader
    import train_har_sim as T
    rc = card.get("reference", {}).get("real", {})
    mapping = dict(kv.split("=") for kv in (a.real_map or rc.get("map", "walking=walk_slow,waving=wave")).split(",") if "=" in kv)
    items = T.discover_real(a.real_data, mapping)
    if not items:
        return None
    seed = rc.get("ft_seed", 0) if a.ft_seed is None else a.ft_seed; n_ft = rc.get("ft_n_per_class", 4) if a.ft_n is None else a.ft_n
    rng = random.Random(seed); by = {}
    for it in items:
        by.setdefault(it["activity"], []).append(it)
    te, ft = [], []
    for c, its in by.items():                                            # identical to train_har_sim.real_eval
        its = sorted(its, key=lambda x: (x["dir"], x["stem"])); rng.shuffle(its); k = min(n_ft, max(0, len(its) - 1))
        ft += its[:k]; te += its[k:]
    classes, streams = cfg["classes"], cfg["streams"]; arch = cfg.get("arch", {})
    crop = a.crop or arch.get("crop", "none")
    mk = lambda its: DataLoader(T.SimHarDataset(its, classes, streams, cfg["seq_len"], cfg["image_size"], False, 0, crop,
                                                arch.get("crop_margin", 1.25), cfg.get("rgb_mode", "color")),
                                batch_size=a.batch_size, shuffle=False, num_workers=a.workers, collate_fn=T.collate)
    labs = sorted(by); idx = [classes.index(c) for c in labs]; dl = mk(te)
    res = {"labels": {c: len(v) for c, v in by.items()}, "test_clips": len(te), "excluded_ft_clips": len(ft), "ft_seed": seed, "ft_n": n_ft}
    for tag, w in (("zero_shot", None), ("fine_tuned", a.fine_tuned if Path(a.fine_tuned).is_file() else None)):
        if tag == "fine_tuned" and w is None:
            continue
        model, _ = load_model(a.checkpoint, w, a.device); r = {}
        sets = {"all sensors": (), "radar only": tuple(s for s in streams if not s.startswith("radar")),
                "rgb only": tuple(s for s in streams if s != "rgb")}
        for name, drop in sets.items():
            y, p = T.evaluate(model, dl, a.device, streams, drop)
            r[name] = {"acc": float((y == p).mean()),
                       "confusion": {classes[i]: {classes[j]: int(((y == i) & (p == j)).sum()) for j in range(len(classes)) if ((y == i) & (p == j)).any()}
                                     for i in idx}}
        res[tag] = r; refk = f"{tag}_acc"
        print(f"real {tag}: acc {r['all sensors']['acc']:.3f}" + (f" (reference {rc[refk]:.3f})" if refk in rc else "")
              + f", radar only {r['radar only']['acc']:.3f}, rgb only {r['rgb only']['acc']:.3f}  {r['all sensors']['confusion']}", flush=True)
    return res


def gates(card, rep):
    g = card.get("gates", {}); fails = []
    for key, r in (rep.get("sim") or {}).items():
        if r["macro_f1"] < g.get("sim_min_macro_f1", 0):
            fails.append(f"sim {key}: macro-F1 {r['macro_f1']:.3f} < {g['sim_min_macro_f1']}")
        if "radar only" in r["only"] and r["only"]["radar only"] < g.get("sim_min_radar_only", 0):
            fails.append(f"sim {key}: radar only {r['only']['radar only']:.3f} < {g['sim_min_radar_only']}")
        refv = card.get("reference", {}).get("sim", {}).get(key)
        if refv and r["n"] == refv.get("n") and refv["macro_f1"] - r["macro_f1"] > g.get("sim_max_drop_vs_reference", 1):
            fails.append(f"sim {key}: {r['macro_f1']:.3f} is {refv['macro_f1'] - r['macro_f1']:.3f} below the reference {refv['macro_f1']:.3f}")
    ft = (rep.get("real") or {}).get("fine_tuned")
    if ft and ft["all sensors"]["acc"] < g.get("real_min_fine_tuned_acc", 0):
        fails.append(f"real fine-tuned: acc {ft['all sensors']['acc']:.3f} < {g['real_min_fine_tuned_acc']}")
    return fails


def markdown(rep, card):
    L = [f"# HAR sim model: {card.get('name', '?')}", "", rep.get("checkpoint", ""), ""]
    if rep.get("sim"):
        L += ["| scene / clock | macro-F1 | reference | acc | clips | radar only | without radar1 | RGB / depth / thermal only | ms / clip |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for k, r in rep["sim"].items():
            refv = card.get("reference", {}).get("sim", {}).get(k, {}); o = r["only"]
            L.append(f"| {k} | {r['macro_f1']:.3f} | {refv.get('macro_f1', '-')} | {r['acc']:.3f} | {r['n']} | {o.get('radar only', float('nan')):.3f} | "
                     f"{r['without'].get('radar1', float('nan')):.3f} | {o.get('rgb only', float('nan')):.2f} / {o.get('depth only', float('nan')):.2f} / "
                     f"{o.get('thermal only', float('nan')):.2f} | {r['ms_per_clip']} |")
    if rep.get("real"):
        R = rep["real"]; L += ["", f"Real recordings {R['labels']}: {R['test_clips']} test clips ({R['excluded_ft_clips']} fine-tuning clips excluded)", "",
                               "| model | all sensors | radar only | RGB only |", "| --- | --- | --- | --- |"]
        for t in ("zero_shot", "fine_tuned"):
            if t in R:
                L.append(f"| {t} | {R[t]['all sensors']['acc']:.3f} | {R[t]['radar only']['acc']:.3f} | {R[t]['rgb only']['acc']:.3f} |")
    if rep.get("gate_failures") is not None:
        L += ["", "Gates: " + ("passed" if not rep["gate_failures"] else "FAILED: " + "; ".join(rep["gate_failures"]))]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=str(ROOT / "artifacts" / "har_sim_v3_Cdet_s2" / "best_har_sim.pt"))
    ap.add_argument("--fine-tuned", default=str(ROOT / "artifacts" / "har_sim_v3_Cdet_s2" / "real_finetuned.pt"))
    ap.add_argument("--data", type=Path, help="simulated evaluation set (har_clips layout)")
    ap.add_argument("--real-data", type=Path, help="real recordings (collect_multimodal.py layout)")
    ap.add_argument("--real-map", default=None); ap.add_argument("--ft-seed", type=int, default=None); ap.add_argument("--ft-n", type=int, default=None)
    ap.add_argument("--clocks", default=None, help="default: every clock folder in the set")
    ap.add_argument("--crop", choices=["none", "gt", "detector"], default=None, help="default: what the model was trained with")
    ap.add_argument("--all-people", action="store_true", help="also score people the model trained on (not a fair test)")
    ap.add_argument("--out", type=Path, default=ROOT / "har_sim_out"); ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=8); ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--gate", action="store_true"); ap.add_argument("--require", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    import torch
    a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu"); a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    if a.smoke:
        return smoke(a, a.out)
    card, card_path = card_for(a.checkpoint)
    missing = [str(p) for p in (a.data, a.real_data) if p is not None and not Path(p).is_dir()]
    if (a.data is None and a.real_data is None) or missing:
        print(f"no evaluation data ({', '.join(missing) or 'give --data and / or --real-data'})", file=sys.stderr)
        return 1 if a.require else SKIP
    model, cfg = load_model(a.checkpoint, None, a.device)
    print(f"model {a.checkpoint} ({sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, streams {cfg['streams']}, "
          f"crop {a.crop or cfg.get('arch', {}).get('crop')}); card {card_path}; device {a.device}", flush=True)
    rep = {"checkpoint": str(a.checkpoint), "card": card.get("name"), "device": str(a.device), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if a.data is not None:
        rep["sim"] = sim_eval(a, model, cfg, card, a.out)
        if rep["sim"] is None:
            print(f"no held-out clips under {a.data}", file=sys.stderr); return 1 if a.require else SKIP
    if a.real_data is not None:
        rep["real"] = real_eval(a, cfg, card, a.out)
        if rep["real"] is None:
            print(f"no real clips under {a.real_data}", file=sys.stderr); return 1 if a.require else SKIP
    rep["gate_failures"] = gates(card, rep) if a.gate else None
    (a.out / "report.json").write_text(json.dumps(rep, indent=1)); (a.out / "report.md").write_text(markdown(rep, card))
    metrics = []                                                          # GitLab metrics report (merge request widget)
    for k, r in (rep.get("sim") or {}).items():
        key = k.replace("|", "_")
        metrics += [f"har_sim_{key}_macro_f1 {r['macro_f1']:.4f}", f"har_sim_{key}_radar_only {r['only'].get('radar only', float('nan')):.4f}",
                    f"har_sim_{key}_without_radar1 {r['without'].get('radar1', float('nan')):.4f}", f"har_sim_{key}_ms_per_clip {r['ms_per_clip']}"]
    for t in ("zero_shot", "fine_tuned"):
        if (rep.get("real") or {}).get(t):
            metrics.append(f"har_real_{t}_acc {rep['real'][t]['all sensors']['acc']:.4f}")
    (a.out / "metrics.txt").write_text("\n".join(metrics) + "\n")
    print(f"report: {a.out / 'report.md'}")
    if a.gate and rep["gate_failures"]:
        print("GATES FAILED:\n  " + "\n  ".join(rep["gate_failures"]), file=sys.stderr); return 1
    if a.gate:
        print("gates passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
