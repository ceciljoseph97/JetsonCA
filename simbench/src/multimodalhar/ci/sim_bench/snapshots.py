"""Screenshots of a HAR benchmark run: the scene, what the GUI shows (camera + radar panels), what it decides.

Every `every_s` simulated seconds one PNG (screenshots/shot_XXXX.png):

  +--------------------------+----------------------+----------------------+
  | GUI camera panel         | top view: room,      | side view: person,   |
  | (the simulated webcam    | radars + FOV, range  | radars, camera       |
  |  frame the GUI shows)    | gate, camera, person |                      |
  +--------------------------+----------------------+----------------------+
  | GUI radar panel (radar1 | radar2, the GUI's    | ground truth, GUI    |
  | own render_radar_panel)                         | output, detect, gates|
  +-------------------------------------------------+----------------------+

At the end: run.gif, contact_sheet.png, index.html. Snapshot time is excluded from the profile numbers.
"""
from __future__ import annotations

import html
import math
import time
from pathlib import Path

import numpy as np

GT_COLOR = {"walking": "#2f7ed8", "still": "#d99a00", "empty": "#777777"}


class Snapshotter:
    def __init__(self, src, out_dir, every_s=2.0, log=print):
        import matplotlib
        matplotlib.use("Agg")
        self.src = src; self.dir = Path(out_dir) / "screenshots"; self.dir.mkdir(parents=True, exist_ok=True)
        self.every = max(1, int(round(every_s * src.fps))); self.log = log
        self.shots = []; self.ms = []; self.worker = None; self.rec = None
        e, cfg = src.eng, src.cfg
        self.radars = [(r.name, np.asarray(r.position, float), np.asarray(r.look_at, float), float(getattr(r, "fov_deg", 80.0))) for r in cfg.radars[:2]]
        self.cam = (np.asarray(cfg.camera.position, float), np.asarray(cfg.camera.look_at, float), float(getattr(cfg.camera, "hfov_deg", 64.0)))
        c = np.mean([p for _, p, _, _ in self.radars], 0)
        self.view = (c[0] - 2.2, c[0] + 2.2, c[1] - 0.6, c[1] + 3.2)
        self.objs = []
        for o in e.env.objects:
            if o.bounds is None:
                continue
            lo, hi = np.asarray(o.bounds[0], float), np.asarray(o.bounds[1], float)
            if o.room in ("floor", "ceiling"):
                continue
            if hi[0] < self.view[0] - 1 or lo[0] > self.view[1] + 1 or hi[1] < self.view[2] - 1 or lo[1] > self.view[3] + 1:
                continue
            self.objs.append((lo, hi, getattr(o, "name", "")))

    def due(self, k):
        return k >= 0 and k % self.every == 0

    def take(self, k):
        a = time.perf_counter()
        try:
            self._take(k)
        except Exception as ex:
            self.log(f"   screenshot {k} failed: {type(ex).__name__}: {ex}")
        self.ms.append((time.perf_counter() - a) * 1e3)

    def _top(self, ax, v, kind):
        import matplotlib.patches as mp
        x0, x1, y0, y1 = self.view
        for lo, hi, name in self.objs:
            ax.add_patch(mp.Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], color="#8899aa" if "wall" in name else "#b8a58a", alpha=0.6, lw=0))
        for name, p, la, fov in self.radars:
            d = la[:2] - p[:2]; h = math.degrees(math.atan2(d[1], d[0]))
            ax.add_patch(mp.Wedge(p[:2], 2.5, h - fov / 2, h + fov / 2, width=2.2, color="r", alpha=0.07, lw=0))   # range gate 0.3-2.5 m
            ax.plot(*p[:2], "r^", ms=6)
        cp, cl, hf = self.cam; d = cl[:2] - cp[:2]; h = math.degrees(math.atan2(d[1], d[0]))
        ax.add_patch(mp.Wedge(cp[:2], 3.0, h - hf / 2, h + hf / 2, fill=False, ec="C0", lw=0.8, ls="--"))
        ax.plot(*cp[:2], "C0s", ms=5)
        if kind != "empty":
            ax.scatter(v[::4, 0], v[::4, 1], s=0.6, c=GT_COLOR.get(kind, "k"))
        else:
            ax.text(0.5, 0.55, "empty room", transform=ax.transAxes, ha="center", fontsize=11, color="0.4")
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.tick_params(labelsize=6)
        ax.set_title("top view (red: radar FOV inside the 0.3-2.5 m range gate, blue: camera)", fontsize=8)

    def _side(self, ax, v, kind):
        x0, x1, y0, y1 = self.view
        for name, p, la, fov in self.radars:
            ax.plot(p[1], p[2], "r^", ms=6)
        cp = self.cam[0]; ax.plot(cp[1], cp[2], "C0s", ms=5)
        if kind != "empty":
            ax.scatter(v[::4, 1], v[::4, 2], s=0.5, c=GT_COLOR.get(kind, "k"))
        ax.axhline(0, c="0.5", lw=0.8); ax.set_xlim(y0, y1); ax.set_ylim(-0.05, 2.0); ax.set_aspect("equal"); ax.tick_params(labelsize=6)
        ax.set_xlabel("distance along the sensors' view (m)", fontsize=7); ax.set_title("side view", fontsize=8)

    def _take(self, k):
        import matplotlib.pyplot as plt
        last = self.src.last
        if last is None:
            return
        kk, t, v, raws, img, kind = last
        st = self.worker.get_state() if self.worker is not None else {}
        row = self.rec.rows[-1] if (self.rec is not None and self.rec.rows) else None
        pred = row["prediction"] if row else "-"
        exp = "walking" if kind == "walking" else "no activity"
        ok = row is not None and row["inferred"] and ((pred == "walking") == (kind == "walking"))
        fig = plt.figure(figsize=(14, 7.6), dpi=80)
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.85], hspace=0.3, wspace=0.16)
        ax = fig.add_subplot(gs[0, 0])
        cam = st.get("camera_rgb") if st else None
        if img is not None:                              # the frame the GUI received (its camera panel shows the same)
            ax.imshow(img); ax.set_title("camera frame given to the GUI (DiscoSim render)", fontsize=8)
        elif cam is not None and np.asarray(cam).ndim == 3 and np.asarray(cam).std() > 0:
            ax.imshow(np.asarray(cam)); ax.set_title("GUI camera panel", fontsize=8)
        else:
            ax.set_facecolor("#20242a")
            ax.text(0.5, 0.5, "camera not rendered\n(no OpenGL / pyvista)\nGUI runs radar-only", ha="center", va="center", color="w", transform=ax.transAxes)
            ax.set_title("camera", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        self._top(fig.add_subplot(gs[0, 1]), v, kind)
        self._side(fig.add_subplot(gs[0, 2]), v, kind)
        ax = fig.add_subplot(gs[1, :2]); rgb = st.get("radar_rgb") if st else None
        if rgb is not None and np.asarray(rgb).ndim == 3 and min(np.asarray(rgb).shape[:2]) > 8 and np.asarray(rgb).std() > 0:
            ax.imshow(np.asarray(rgb)); ax.set_title("GUI radar panel (radar1 | radar2, GUI render_radar_panel)", fontsize=8)
        else:
            from discosim.sensors.radar.bgt_dsp import DopplerAlgo, do_preprocessing        # sim-only: quick maps of the raw cubes
            ims = []
            for raw in raws:
                al = DopplerAlgo({"num_chirps_per_frame": raw.shape[1], "num_samples_per_chirp": raw.shape[2]}, raw.shape[0])
                ims.append(do_preprocessing([al.compute_doppler_map(raw[i], i) for i in range(raw.shape[0])]).max(0))
            ax.imshow(np.concatenate([ims[0], np.full((ims[0].shape[0], 2), np.nan), ims[1]], 1), cmap="magma", aspect="auto")
            ax.set_title("radar range-Doppler (radar1 | radar2; sim-only quick view, no MTI history)", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        sub = gs[1, 2].subgridspec(2, 1, height_ratios=[1, 1.2], hspace=0.4)
        ax = fig.add_subplot(sub[0])
        if row is not None:
            thr = self.worker.detect_threshold
            vals = [row["detect"], row["human"], row["conf"] if pred == "walking" else 0.0]
            ax.barh([0, 1, 2], vals, color=["C3", "C2", "C0"]); ax.axvline(thr, c="C3", ls="--", lw=0.8)
            ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["detect", "human", "walking"], fontsize=8); ax.set_xlim(0, 1); ax.invert_yaxis()
            ax.tick_params(labelsize=7); ax.set_title(f"GUI output: {pred}", fontsize=9, color="C2" if ok else ("C3" if row["inferred"] else "k"))
        else:
            ax.axis("off"); ax.set_title("network: off (--sim-only)" if self.worker is None else "warming up", fontsize=9)
        tx = fig.add_subplot(sub[1]); tx.axis("off")
        W = getattr(self.worker, "window_len", 30) if self.worker is not None else 30
        lines = [f"ground truth: {kind}  (expect {exp})" + ("" if kk >= W else f"\ncalibrating {kk + 1}/{W} frames (not scored)")]
        if row is not None:
            lines += [f"gate {'open' if row['gate'] else 'closed'}  motion {'ok' if row['motion_ok'] else 'off'}",
                      f"reliance audio {row['reliance'].get('audio', 0):.2f}",
                      f"range {row['range_m']:.2f} m  {'in' if row['in_range'] else 'out of'} gate",
                      f"reliance cam {row['reliance'].get('camera', 0):.2f} radar {row['reliance'].get('radar', 0):.2f}",
                      f"status: {row['status'][:30]}"]
        tx.text(0, 1, "\n".join(lines), transform=tx.transAxes, va="top", fontsize=8.5, family="monospace")
        fig.suptitle(f"t = {t:6.1f} s   frame {kk}   ground truth: {kind}   GUI: {pred}", fontsize=11, color="C2" if ok else "k", y=0.985)
        p = self.dir / f"shot_{len(self.shots):04d}.png"; fig.savefig(p); plt.close(fig)
        self.shots.append({"file": f"screenshots/{p.name}", "t": round(t, 2), "k": int(kk), "gt": kind, "pred": pred,
                           "ok": bool(ok), "scored": bool(row is not None and row["inferred"])})

    def finish(self, od, gif_speed=4.0):
        od = Path(od); out = {"count": len(self.shots), "every_frames": self.every, "render_ms": round(float(np.mean(self.ms)), 1) if self.ms else None}
        if not self.shots:
            return out
        from PIL import Image
        frames = []
        for s in self.shots:
            im = Image.open(od / s["file"]).convert("RGB"); w, h = im.size; frames.append(im.resize((760, int(760 * h / w))))
        dur = int(1000 * self.every / self.src.fps / max(gif_speed, 0.1))
        frames[0].save(od / "run.gif", save_all=True, append_images=frames[1:], duration=max(dur, 80), loop=0, optimize=True)
        pick = np.linspace(0, len(frames) - 1, min(20, len(frames))).round().astype(int)
        cols = 4; rows = int(np.ceil(len(pick) / cols)); tw = 400; th = int(tw * frames[0].size[1] / frames[0].size[0])
        sheet = Image.new("RGB", (cols * tw, rows * th), "white")
        for n, i in enumerate(pick):
            sheet.paste(frames[i].resize((tw, th)), ((n % cols) * tw, (n // cols) * th))
        sheet.save(od / "contact_sheet.png"); out.update(gif="run.gif", contact_sheet="contact_sheet.png", index="index.html")
        return out


def write_index(od, rep, shots):
    od = Path(od); e = html.escape
    def d(path):
        x = rep
        for k in path.split("."):
            x = x.get(k) if isinstance(x, dict) else None
        return x
    def q(st):
        return f"{st.get('p50')} / {st.get('p95')}" if isinstance(st, dict) and st.get("n") else "-"
    color = {"pass": "#1a7f37", "fail": "#cf222e", "skip": "#9a6700"}.get(rep.get("status"), "#444")
    rows = [("status", rep.get("status")), ("activity accuracy (steady / all)", f"{d('har.activity_acc_steady')} / {d('har.activity_acc_all')}"),
            ("presence accuracy (steady / all)", f"{d('har.presence_acc_steady')} / {d('har.presence_acc_all')}"),
            ("per class (activity, presence)", ", ".join(f"{c}: {v['activity_acc']}, {v['presence_acc']}" for c, v in (d("har.per_class") or {}).items())),
            ("camera", "rendered" if d("camera.rendered") else f"not rendered ({d('camera.note')})"),
            ("inference in loop p50 / p95 ms", q(d("model_loop.latency_ms"))), ("sim frame p50 / p95 ms", q(d("sim_profile.frame_ms"))),
            ("real-time factor (sim / end-to-end)", f"{d('sim_profile.rtf_sim_only')} / {d('sim_profile.rtf_end_to_end')}"),
            ("simulated / wall s", f"{d('sim_profile.sim_s')} / {d('sim_profile.wall_s')}")]
    H = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>HAR sim bench {e(rep.get('run_id', ''))}</title><style>"
         "body{font-family:system-ui,sans-serif;margin:24px;max-width:1500px;color:#222}table{border-collapse:collapse}td{padding:3px 12px;border-bottom:1px solid #eee}"
         ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:10px}.g figure{margin:0}.g img{width:100%;border:1px solid #ddd}"
         ".g figcaption{font-size:12px;color:#555}.ok{color:#1a7f37}.bad{color:#cf222e}pre{background:#f6f8fa;padding:12px;overflow:auto;font-size:12px}</style></head><body>",
         f"<h1>Multimodal HAR × DiscoSim <span style='color:{color}'>{e(str(rep.get('status', '')).upper())}</span></h1>",
         f"<p>{e(rep.get('run_id', ''))} · commit {e(str(d('env.commit')))} · checkpoint {e(str(d('model.checkpoint')))} · {e(str(d('sim.segments')))}</p>",
         "<table>" + "".join(f"<tr><td>{e(k)}</td><td><b>{e(str(v))}</b></td></tr>" for k, v in rows) + "</table>"]
    mp = rep.get("memory_perf") or {}
    if mp:
        sim, mod = mp.get("simulator") or {}, mp.get("model") or {}
        mr = [("RSS added when loaded (MB)", sim.get("rss_build_mb"), mod.get("rss_load_mb", "-")),
              ("RSS added by the first frames (MB)", sim.get("rss_working_set_mb"), "-"),
              ("data held (MB)", d("memory_perf.simulator.data_footprint.total_mb"), f"{mod.get('params_mb', '-')} params + {mod.get('buffers_mb', '-')} buffers"),
              ("working memory per step (MB)", f"heap peak {d('memory_perf.simulator.frame_memory.frame_peak_heap_mb')}",
               f"RSS +{mod.get('rss_growth_during_inference_mb', '-')}, GPU act. {mod.get('gpu_peak_activation_mb', '-')}"),
              ("wall ms p50 / p95", q(sim.get("frame_wall_ms")), q(mod.get("infer_wall_ms_loop"))),
              ("CPU ms p50 / p95", q(sim.get("frame_cpu_ms")), q(mod.get("infer_cpu_ms_loop"))),
              ("camera render ms p50 / p95", q(sim.get("camera_render_ms")), "-"), ("CPU cores busy", sim.get("cpu_cores_busy"), mod.get("cpu_cores_busy", "-"))]
        H.append("<h2>Memory &amp; performance: simulator vs model</h2><table><tr><td></td><td><b>simulator</b></td><td><b>model</b></td></tr>" +
                 "".join(f"<tr><td>{e(a)}</td><td>{e(str(b))}</td><td>{e(str(c))}</td></tr>" for a, b, c in mr) + "</table>"
                 f"<p>process RSS peak {e(str(d('memory_perf.process.rss_peak_mb')))} MB</p>")
    if (od / "run.gif").exists():
        H.append("<h2>Run (sped up)</h2><img src='run.gif' style='max-width:100%'>")
    for f, t in (("timeline.png", "Ground truth vs GUI output, presence, gates"), ("memory.png", "Memory and CPU over the run"), ("latency.png", "Latency")):
        if (od / f).exists():
            H.append(f"<h2>{t}</h2><img src='{f}' style='max-width:100%'>")
    if shots:
        H.append("<h2>Screenshots</h2><div class='g'>")
        for s in shots:
            cls = "" if not s["scored"] else ("ok" if s["ok"] else "bad")
            H.append(f"<figure><a href='{s['file']}'><img src='{s['file']}' loading='lazy'></a><figcaption class='{cls}'>t={s['t']} s · GT {e(s['gt'])} · GUI {e(str(s['pred']))}</figcaption></figure>")
        H.append("</div>")
    if (od / "report.md").exists():
        H.append("<h2>Report</h2><pre>" + e((od / "report.md").read_text(encoding="utf-8")) + "</pre>")
    H.append("</body></html>")
    (od / "index.html").write_text("\n".join(H), encoding="utf-8")
