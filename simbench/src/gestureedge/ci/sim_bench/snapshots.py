"""Screenshots of a benchmark run: what the simulated operator does, what the gestureEdge GUI shows, what it predicts.

Every `every_s` simulated seconds one PNG (screenshots/shot_XXXX.png):

  +----------------------+----------------------+----------------------+
  | camera view          | side view (x-z)      | top view (x-y)       |
  | (DiscoSim RGB render | table, radar stand,  | operator, radars,    |
  |  or pinhole sketch)  | body, right hand     | beams                |
  +----------------------+----------------------+----------------------+
  | gestureEdge GUI radar panel (Worker state)  | ground truth, DSP,   |
  | = the image the live GUI draws               | network probs, ms    |
  +---------------------------------------------+----------------------+

At the end: run.gif (all shots, sped up), contact_sheet.png and index.html (gallery + plots + report).
The camera render needs DiscoSim's OpenGL renderer (pyvista); without it (headless CI) the camera panel is a pinhole
projection of the body mesh - no OpenGL needed. Snapshot time is excluded from the profile numbers.
"""
from __future__ import annotations

import html
import time
from pathlib import Path

import numpy as np


class Snapshotter:
    def __init__(self, src, out_dir, every_s=2.0, view="auto", log=print):
        import matplotlib
        matplotlib.use("Agg")
        self.src = src; self.dir = Path(out_dir) / "screenshots"; self.dir.mkdir(parents=True, exist_ok=True)
        self.every = max(1, int(round(every_s * src.fps))); self.view = view; self.log = log
        self.shots = []; self.ms = []; self.worker = None; self.rec = None
        self.camera_ok = view in ("auto", "camera"); self.camera_note = None
        eng, cfg = src.eng, src.cfg
        self.objs = [(np.asarray(o.bounds[0], float), np.asarray(o.bounds[1], float), getattr(o, "name", ""))
                     for o in eng.env.objects if o.bounds is not None and o.room is None]
        try:
            from discosim.tools.gesture_clips import hand_mask
            self.hand = hand_mask(eng.avatar)
        except Exception:
            self.hand = None
        self.radars = [(r.name, np.asarray(r.position, float), np.asarray(r.look_at, float)) for r in cfg.radars[:2]]
        self.cam = cfg.camera

    # ------------------------------------------------------------------ hooks
    def due(self, k):
        return k >= 0 and k % self.every == 0

    def take(self, k, allow_camera=True):
        a = time.perf_counter()
        try:
            self._take(k, allow_camera)
        except Exception as ex:
            self.log(f"   screenshot {k} failed: {type(ex).__name__}: {ex}")
        self.ms.append((time.perf_counter() - a) * 1e3)
        return self.ms[-1]

    # ------------------------------------------------------------------ one shot
    def _camera(self, v, allow):
        if not (self.camera_ok and allow):
            return None
        try:
            img = np.asarray(self.src.eng.render_camera(verts=v, kind="rgb"))
            if img.ndim == 3 and img.std() > 1.0:
                return img.astype(np.uint8)
            raise RuntimeError("flat image")
        except Exception as ex:
            self.camera_ok = False
            self.camera_note = f"camera render unavailable ({type(ex).__name__}: {str(ex)[:80]}); pinhole sketch used"
            if self.view == "camera":
                self.log("   " + self.camera_note)
            return None

    def _pinhole(self, ax, v):
        c = self.cam; pos = np.asarray(c.position, float); f = np.asarray(c.look_at, float) - pos; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f); K = c.intrinsics()
        def proj(P):
            d = P - pos; z = d @ f; ok = z > 0.05
            return K["cx"] + K["fx"] * (d[ok] @ r) / z[ok], K["cy"] - K["fy"] * (d[ok] @ u) / z[ok], z[ok], ok
        for lo, hi, name in self.objs:                         # boxes as their 8 corners -> filled hull
            P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            x, y, _, ok = proj(P)
            if ok.sum() >= 3:
                ax.fill([x.min(), x.max(), x.max(), x.min()], [y.min(), y.min(), y.max(), y.max()], color="#b8a58a" if "table" in name else "#8899aa", alpha=0.5, lw=0)
        x, y, z, ok = proj(v[::2])
        ax.scatter(x, y, c=z, cmap="Greys_r", s=0.6, vmin=0.2, vmax=1.6)
        if self.hand is not None:
            x, y, _, _ = proj(v[self.hand])
            ax.scatter(x, y, c="C1", s=0.8)
        ax.set_xlim(0, c.width); ax.set_ylim(c.height, 0); ax.set_aspect("equal")
        ax.set_facecolor("#20242a")

    def _ortho(self, ax, v, i, j, top=False):
        for lo, hi, name in self.objs:
            ax.add_patch(__import__("matplotlib").patches.Rectangle((lo[i], lo[j]), hi[i] - lo[i], hi[j] - lo[j],
                         color="#b8a58a" if "table" in name else "#8899aa", alpha=0.6, lw=0))
        ax.scatter(v[::3, i], v[::3, j], s=0.4, c="0.35")
        if self.hand is not None:
            ax.scatter(v[self.hand, i], v[self.hand, j], s=0.6, c="C1")
        for name, p, la in self.radars:
            d = la - p; d = d / np.linalg.norm(d) * 0.35
            ax.plot([p[i], p[i] + d[i]], [p[j], p[j] + d[j]], "r-", lw=0.8, alpha=0.6)
            ax.plot(p[i], p[j], "r^" if not top else "rs", ms=5)
            if top:
                ax.annotate(name, (p[i], p[j]), fontsize=6, xytext=(-28, 2), textcoords="offset points")
        if top:
            ax.set_xlim(-0.2, 1.5); ax.set_ylim(-0.7, 0.7); ax.set_xlabel("x (m)", fontsize=7); ax.set_ylabel("y (m)", fontsize=7)
        else:
            ax.set_xlim(-0.2, 1.5); ax.set_ylim(0.0, 1.7); ax.set_xlabel("x (m)", fontsize=7); ax.set_ylabel("z (m)", fontsize=7)
        ax.set_aspect("equal"); ax.tick_params(labelsize=6)

    def _take(self, k, allow_camera):
        import matplotlib.pyplot as plt
        last = getattr(self.src, "last", None)
        if last is None:
            return
        kk, t, v, maps = last
        gt = self.src.label_at(t)
        st = self.worker.get() if hasattr(self.worker, "get") else {}
        inf = self.rec.infer[-1] if (self.rec is not None and self.rec.infer) else None
        dsp = self.rec.dsp[-1] if (self.rec is not None and self.rec.dsp) else None
        stroke = next((tk for tk in self.src.takes if tk.s0 <= t <= tk.s1), None)

        fig = plt.figure(figsize=(13.5, 7.2), dpi=80)
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], hspace=0.28, wspace=0.18)
        ax = fig.add_subplot(gs[0, 0]); img = self._camera(v, allow_camera)
        if img is not None:
            ax.imshow(img); ax.set_title("camera (DiscoSim render)", fontsize=9)
        else:
            self._pinhole(ax, v); ax.set_title("camera view (pinhole sketch of the body mesh)", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax = fig.add_subplot(gs[0, 1]); self._ortho(ax, v, 0, 2); ax.set_title("side view (orange = right hand)", fontsize=9)
        ax = fig.add_subplot(gs[0, 2]); self._ortho(ax, v, 0, 1, top=True); ax.set_title("top view", fontsize=9)

        ax = fig.add_subplot(gs[1, :2])
        rgb = st.get("radar_rgb")
        if rgb is not None and np.asarray(rgb).ndim == 3 and np.asarray(rgb).shape[0] > 10 and np.asarray(rgb).std() > 0:
            ax.imshow(np.asarray(rgb)); ax.set_title("gestureEdge GUI radar panel (Worker state, radar1 | radar2)", fontsize=9)
        else:
            ax.imshow(np.concatenate([maps[0].max(0), np.full((32, 2), np.nan), maps[1].max(0)], 1), cmap="magma", aspect="auto")
            ax.set_title("range-Doppler maps fed to the GUI (radar1 | radar2, max over RX)", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

        sub = gs[1, 2].subgridspec(2, 1, height_ratios=[1.3, 1], hspace=0.35)
        ax = fig.add_subplot(sub[0]); labels = list(self.rec.labels) if self.rec is not None else []
        if inf is not None and labels:
            p = np.asarray(inf["probs"]); cols = ["C2" if l == inf["raw"] else "C0" for l in labels]
            ax.barh(range(len(labels)), p, color=cols); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlim(0, 1); ax.invert_yaxis(); ax.tick_params(labelsize=7)
            ax.set_title(f"network: {inf['raw']}  ({inf['ms']:.1f} ms)", fontsize=9)
        else:
            ax.axis("off")
            ax.set_title("network: off (--sim-only)" if self.worker is None else f"network: window filling {st.get('window_fill', 0)}/{st.get('window', '?')}", fontsize=9)
        lines = [f"ground truth: {gt}" + ("  (stroke)" if stroke else ""),
                 f"drive DSP: {dsp['pred'] if dsp else '-'}",
                 f"GUI prediction: {st.get('prediction', '-')}",
                 f"reliance r1/r2: {inf['rel1']:.2f} / {inf['rel2']:.2f}" if inf else "",
                 f"status: {str(st.get('status', '-'))[:28]}"]
        tx = fig.add_subplot(sub[1]); tx.axis("off")
        tx.text(0.0, 1.0, "\n".join(l for l in lines if l), transform=tx.transAxes, fontsize=8.5, va="top", family="monospace")
        ok = inf is not None and stroke is not None and _norm(inf["raw"]) in (_norm(gt), _norm(gt).replace("palm ", ""))
        fig.suptitle(f"t = {t:6.1f} s   frame {kk}   ground truth: {gt}   network: {inf['raw'] if inf else '-'}   DSP: {dsp['pred'] if dsp else '-'}",
                     fontsize=11, color="C2" if ok else "k", x=0.5, y=0.985)
        p = self.dir / f"shot_{len(self.shots):04d}.png"
        fig.savefig(p); plt.close(fig)
        self.shots.append({"file": f"screenshots/{p.name}", "t": round(t, 2), "k": int(kk), "gt": gt, "net": inf["raw"] if inf else None,
                           "dsp": dsp["pred"] if dsp else None, "stroke": stroke is not None})

    # ------------------------------------------------------------------ end of run
    def finish(self, od, gif_speed=4.0):
        od = Path(od); out = {"count": len(self.shots), "every_frames": self.every, "render_ms": None, "camera": self.camera_ok and self.view != "sketch",
                              "note": self.camera_note}
        if self.ms:
            out["render_ms"] = round(float(np.mean(self.ms)), 1)
        if not self.shots:
            return out
        from PIL import Image
        frames = []
        for s in self.shots:
            im = Image.open(od / s["file"]).convert("RGB"); w, h = im.size
            frames.append(im.resize((720, int(720 * h / w))))
        dur = int(1000 * self.every / self.src.fps / max(gif_speed, 0.1))
        frames[0].save(od / "run.gif", save_all=True, append_images=frames[1:], duration=max(dur, 80), loop=0, optimize=True)
        pick = np.linspace(0, len(frames) - 1, min(20, len(frames))).round().astype(int)
        cols = 4; rows = int(np.ceil(len(pick) / cols)); tw, th = 400, int(400 * frames[0].size[1] / frames[0].size[0])
        sheet = Image.new("RGB", (cols * tw, rows * th), "white")
        for n, i in enumerate(pick):
            sheet.paste(frames[i].resize((tw, th)), ((n % cols) * tw, (n // cols) * th))
        sheet.save(od / "contact_sheet.png")
        out.update(gif="run.gif", contact_sheet="contact_sheet.png", index="index.html")
        return out


def _norm(s):
    return str(s).strip().lower().replace("-", " ").replace("_", " ")


def write_index(od, rep, shots):
    """index.html: status, key numbers, GIF, plots, screenshot gallery, full report."""
    od = Path(od); e = html.escape
    def d(path):
        x = rep
        for k in path.split("."):
            x = x.get(k) if isinstance(x, dict) else None
        return x
    rows = [("status", rep.get("status")), ("network take accuracy", d("gesture.net_take_acc")), ("drive DSP take accuracy", d("gesture.dsp_take_acc")),
            ("inference in loop p50 / p95 ms", f"{d('model_loop.latency_ms.p50')} / {d('model_loop.latency_ms.p95')}"),
            ("sim frame p50 ms", d("sim_profile.frame_ms.p50")), ("real-time factor (sim / end-to-end)", f"{d('sim_profile.rtf_sim_only')} / {d('sim_profile.rtf_end_to_end')}"),
            ("simulated / wall s", f"{d('sim_profile.sim_s')} / {d('sim_profile.wall_s')}")]
    color = {"pass": "#1a7f37", "fail": "#cf222e", "skip": "#9a6700"}.get(rep.get("status"), "#444")
    H = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>sim bench {e(rep.get('run_id', ''))}</title><style>"
         "body{font-family:system-ui,sans-serif;margin:24px;max-width:1500px;color:#222}"
         "table{border-collapse:collapse}td{padding:3px 12px;border-bottom:1px solid #eee}"
         ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:10px}"
         ".g figure{margin:0}.g img{width:100%;border:1px solid #ddd}.g figcaption{font-size:12px;color:#555}"
         ".ok{color:#1a7f37}.bad{color:#cf222e}pre{background:#f6f8fa;padding:12px;overflow:auto;font-size:12px}</style></head><body>",
         f"<h1>gestureEdge × DiscoSim <span style='color:{color}'>{e(str(rep.get('status', '')).upper())}</span></h1>",
         f"<p>{e(rep.get('run_id', ''))} · commit {e(str(d('env.commit')))} · {e(str(d('sim.takes')))} takes of {e(str(d('sim.classes')))}</p>",
         "<table>" + "".join(f"<tr><td>{e(k)}</td><td><b>{e(str(v))}</b></td></tr>" for k, v in rows) + "</table>"]
    if (od / "run.gif").exists():
        H.append("<h2>Run (sped up)</h2><img src='run.gif' style='max-width:100%'>")
    mp = rep.get("memory_perf") or {}
    if mp:
        sim, mod = mp.get("simulator") or {}, mp.get("model") or {}
        def q(st):
            return f"{st.get('p50')} / {st.get('p95')}" if isinstance(st, dict) and st.get("n") else "-"
        mrows = [("RSS added when loaded (MB)", sim.get("rss_build_mb"), mod.get("rss_load_mb", "-")),
                 ("RSS added by the first frames (MB)", sim.get("rss_working_set_mb"), "-"),
                 ("data held (MB)", d("memory_perf.simulator.data_footprint.total_mb"), f"{mod.get('params_mb', '-')} params + {mod.get('buffers_mb', '-')} buffers"),
                 ("working memory per step (MB)", f"heap peak {d('memory_perf.simulator.frame_memory.frame_peak_heap_mb')}",
                  f"RSS +{mod.get('rss_growth_during_inference_mb', '-')}, GPU act. {mod.get('gpu_peak_activation_mb', '-')}"),
                 ("wall ms p50 / p95", q(sim.get("frame_wall_ms")), q(mod.get("infer_wall_ms_loop"))),
                 ("CPU ms p50 / p95", q(sim.get("frame_cpu_ms")), q(mod.get("infer_cpu_ms_loop"))),
                 ("CPU cores busy", sim.get("cpu_cores_busy"), mod.get("cpu_cores_busy", "-"))]
        H.append("<h2>Memory &amp; performance: simulator vs model</h2><table><tr><td></td><td><b>simulator</b></td><td><b>model</b></td></tr>" +
                 "".join(f"<tr><td>{e(a)}</td><td>{e(str(b))}</td><td>{e(str(c))}</td></tr>" for a, b, c in mrows) + "</table>"
                 f"<p>process RSS peak {e(str(d('memory_perf.process.rss_peak_mb')))} MB</p>")
    for f, t in (("memory.png", "Memory and CPU over the run"), ("timeline.png", "Ground truth vs predictions"), ("latency.png", "Latency")):
        if (od / f).exists():
            H.append(f"<h2>{t}</h2><img src='{f}' style='max-width:100%'>")
    if shots:
        H.append("<h2>Screenshots</h2><div class='g'>")
        for s in shots:
            ok = s["net"] is not None and _norm(s["net"]) in (_norm(s["gt"]), _norm(s["gt"]).replace("palm ", ""))
            cls = "" if not s["stroke"] else ("ok" if ok else "bad")
            H.append(f"<figure><a href='{s['file']}'><img src='{s['file']}' loading='lazy'></a><figcaption class='{cls}'>t={s['t']} s · GT {e(s['gt'])}"
                     f" · net {e(str(s['net']))} · DSP {e(str(s['dsp']))}</figcaption></figure>")
        H.append("</div>")
    if (od / "report.md").exists():
        H.append("<h2>Report</h2><pre>" + e((od / "report.md").read_text(encoding="utf-8")) + "</pre>")
    H.append("</body></html>")
    (od / "index.html").write_text("\n".join(H), encoding="utf-8")
