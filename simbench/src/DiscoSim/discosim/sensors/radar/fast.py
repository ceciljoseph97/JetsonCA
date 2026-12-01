"""Fast FMCW radar model for live use (tens of Hz): every visible surface facet of the avatar and the room is a
point reflector (Lambertian-like RCS, fixed random phase per facet for coherent speckle), visibility from an
angular z-buffer seen from the radar, Doppler from the facet velocity. Same IF signal model, leakage and noise
model as sim_radar.py (Sionna RT), so both feed the identical DSP."""
from __future__ import annotations
import math
import numpy as np
try:
    import torch
except ImportError:                    # numpy fallback for _synth (CPU, no torch installed)
    torch = None

from discosim.core.config import RadarConfig, C0
from discosim.sensors.radar.dsp import radar_frame_axes

K_B, T0 = 1.380649e-23, 290.0


def room_facets(room: dict, step=0.15, skip=("floor_hidden",)):
    """Sample the inward faces of the room boxes into small facets: centroids, normals, areas."""
    C, N, A = [], [], []
    for name, r in room.items():
        lo, hi = np.array(r["lo"], float), np.array(r["hi"], float)
        for ax in range(3):
            for side, nsign in ((lo, -1.0), (hi, 1.0)):
                o = [i for i in range(3) if i != ax]
                g0 = np.arange(lo[o[0]] + step / 2, hi[o[0]], step); g1 = np.arange(lo[o[1]] + step / 2, hi[o[1]], step)
                if len(g0) == 0 or len(g1) == 0: continue
                G0, G1 = np.meshgrid(g0, g1, indexing="ij")
                P = np.zeros((G0.size, 3)); P[:, o[0]] = G0.ravel(); P[:, o[1]] = G1.ravel(); P[:, ax] = side[ax]
                n = np.zeros(3); n[ax] = nsign
                C.append(P); N.append(np.tile(n, (len(P), 1))); A.append(np.full(len(P), step * step))
    return np.concatenate(C), np.concatenate(N), np.concatenate(A)


class FastRadar:
    def __init__(self, cfg: RadarConfig, tris: np.ndarray, static=None, seed=0, kappa_body=1.0, kappa_room=0.25,
                 vis_bin_deg=1.5, device=None, planes=None, occluders=None):
        """static: (centroids, normals, areas, kappas) from Environment.radar_facets(), or a legacy room dict of boxes."""
        self.cfg = cfg; self.tris = tris
        self.dev = device or ("cuda" if torch is not None and torch.cuda.is_available() else "cpu")
        rng = np.random.default_rng(seed)
        self.phase_body = rng.uniform(0, 2 * np.pi, len(tris))
        if isinstance(static, dict):
            self.rc, self.rn, self.ra = room_facets(static); self.rk = np.full(len(self.rc), kappa_room)
        elif static is not None:
            self.rc, self.rn, self.ra, self.rk = static
        else:
            self.rc = np.zeros((0, 3)); self.rn = np.zeros((0, 3)); self.ra = np.zeros(0); self.rk = np.zeros(0)
        self.phase_room = rng.uniform(0, 2 * np.pi, len(self.rc))
        self.kb, self.kr = kappa_body, kappa_room
        self.vis_bin = math.radians(vis_bin_deg)
        self.static_cached = True     # room reflections precomputed once (no occlusion of the room by the body)
        self.planes = planes or []    # [(name, point, normal)] for first-order multipath
        self.set_occluders(occluders)
        self._static = None
        self.rng = np.random.default_rng(seed + 1); self._noise_prev = None

    def set_occluders(self, occluders):
        """Slabs between radar and body (walls, door leaves, boxes): [(name, center, size, yaw_deg, material)].
        Body paths crossing a slab are scaled by its two-way field transmission (env/geometry.TRANSMISSION)."""
        from discosim.env.geometry import TRANSMISSION
        self.occ = []
        for name, c, size, yaw, mat in (occluders or []):
            a = math.radians(yaw); Rm = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
            self.occ.append((np.asarray(c, float), Rm, np.asarray(size, float) / 2, TRANSMISSION.get(mat, 0.3), name))

    def transmission(self, pos, pts):
        """Two-way field transmission from the radar at pos to each point (product over the slabs the segment crosses)."""
        T = np.ones(len(pts))
        if not self.occ or not len(pts): return T
        for c, Rm, h, tr, _ in self.occ:
            a = (pos - c) @ Rm; b = (pts - c) @ Rm; d = b - a                  # segment in the slab frame
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-h - a) / d; t2 = (h - a) / d
            lo = np.where(np.abs(d) < 1e-12, np.where(np.abs(a) <= h, -np.inf, np.inf), np.minimum(t1, t2))
            hi = np.where(np.abs(d) < 1e-12, np.where(np.abs(a) <= h, np.inf, -np.inf), np.maximum(t1, t2))
            tmin = lo.max(1); tmax = hi.min(1)
            hit = (tmin < tmax) & (tmax > 1e-6) & (tmin < 1 - 1e-3)
            T[hit] *= tr * tr
        return T

    def _facets(self, verts, vel):
        v0, v1, v2 = verts[self.tris[:, 0]], verts[self.tris[:, 1]], verts[self.tris[:, 2]]
        cen = (v0 + v1 + v2) / 3; cr = np.cross(v1 - v0, v2 - v0)
        area = 0.5 * np.linalg.norm(cr, axis=1); n = cr / np.maximum(2 * area[:, None], 1e-12)
        fv = (vel[self.tris[:, 0]] + vel[self.tris[:, 1]] + vel[self.tris[:, 2]]) / 3
        return cen, n, area, fv

    def _static_cube(self):
        """Room-only IF cube (no body), computed once per configuration: walls do not move."""
        if getattr(self, "_static", None) is None:
            tris, ph = self.tris, self.phase_body
            self.tris = np.zeros((0, 3), np.int64); self.phase_body = np.zeros(0)
            sc = self.scatterers(np.zeros((1, 3)), np.zeros((1, 3)), include_room=True)
            self.tris, self.phase_body = tris, ph
            self._static = self._synth(sc["tau"], sc["a"], sc["fd"]) if sc is not None else 0.0
        return self._static

    def scatterers(self, verts, vel, include_room=None):
        """-> per visible facet: range R, unit dir u (radar->facet), complex amplitude a (incl. pattern), Doppler fd, moving flag."""
        cfg = self.cfg; lam = cfg.wavelength_m
        pos, f, r, u = radar_frame_axes(cfg)
        cen, n, area, fv = self._facets(verts, vel)
        room = self.static_cached is False if include_room is None else include_room
        rc, rn, ra, rp, rk = ((self.rc, self.rn, self.ra, self.phase_room, self.rk) if room
                              else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0)))
        C = np.concatenate([cen, rc]); Nn = np.concatenate([n, rn]); A = np.concatenate([area, ra])
        V = np.concatenate([fv, np.zeros_like(rc)]); PH = np.concatenate([self.phase_body, rp])
        K = np.concatenate([self.kb if np.ndim(self.kb) else np.full(len(cen), self.kb), rk])   # kb: scalar or per body facet
        d = C - pos; R = np.linalg.norm(d, axis=1); ud = d / R[:, None]
        cos_inc = -(Nn * ud).sum(1)                                     # facing the radar
        cos_bore = ud @ f
        keep = (cos_inc > 0.02) & (cos_bore > math.cos(math.radians(85))) & (R > 0.1)
        # angular z-buffer: nearest facet per (az, el) bin is visible (+5 cm thickness tolerance)
        az = np.arctan2(ud @ r, cos_bore); el = np.arcsin(np.clip(ud @ u, -1, 1))
        bi = np.floor(az / self.vis_bin).astype(np.int64) * 100003 + np.floor(el / self.vis_bin).astype(np.int64)
        idx = np.nonzero(keep)[0]
        if len(idx) == 0:
            return None
        order = idx[np.lexsort((R[idx], bi[idx]))]
        _, first = np.unique(bi[order], return_index=True)
        rmin = np.repeat(R[order][first], np.diff(np.r_[first, len(order)]))
        vis = order[R[order] <= rmin + 0.05]
        R, ud, cos_inc, cos_b = R[vis], ud[vis], cos_inc[vis], cos_bore[vis]
        sigma = K[vis] * A[vis] * cos_inc ** 2
        n_exp = cfg.beam_exponent; G = 2 * (n_exp + 1) * np.clip(cos_b, 0, 1) ** n_exp
        amp = np.sqrt(G * G * lam ** 2 * sigma / ((4 * math.pi) ** 3 * R ** 4))
        if self.occ:                                                      # walls / doors / boxes between radar and body
            mv = vis < len(cen)
            if mv.any(): amp[mv] = amp[mv] * self.transmission(pos, C[vis][mv])
        fd = -2 * (V[vis] * ud).sum(1) / lam                         # + approaching (Sionna convention)
        rx = np.array(cfg.rx_layout)
        off = rx[:, 0:1] * r[None] + rx[:, 1:2] * u[None]               # (nrx, 3) world offsets
        steer = np.exp(1j * 2 * math.pi / lam * (ud @ off.T)).T           # (nrx, P)
        if getattr(cfg, "rx_phase_rad", None):                             # fixed channel phase offsets (IF phase + phi)
            steer = steer * np.exp(-1j * np.asarray(cfg.rx_phase_rad, float))[:, None]
        a = amp[None] * np.exp(1j * PH[vis])[None] * steer
        out = {"tau": 2 * R / C0, "a": a, "fd": fd, "moving": vis < len(cen), "R": R,
               "pos": C[vis], "normal": Nn[vis], "amp": amp, "kind": np.zeros(len(vis), np.int8)}
        moving = vis < len(cen)
        if cfg.multipath and self.planes and moving.any():
            out = self._multipath(out, moving, sigma[moving], V[vis][moving], pos, f, r, u, off, n_exp, lam)
        return out

    def _multipath(self, out, mv, sigma, vel, pos, f, r, u, off, n_exp, lam):
        """First-order bounce radar -> body -> plane -> radar (and reverse), image method, reflection amplitude gamma."""
        cfg = self.cfg; Cb = out["pos"][mv]; Nb = out["normal"][mv]; R1 = out["R"][mv]
        u1 = (Cb - pos) / R1[:, None]
        taus, As, fds, poss, kinds, Rs, amps, nrms, bounce = [], [], [], [], [], [], [], [], []
        for k, (name, p0, n) in enumerate(self.planes):
            if name not in cfg.multipath_planes: continue
            if (pos - p0) @ n <= 0: continue                                    # radar behind this plane
            Cm = Cb - 2 * ((Cb - p0) @ n)[:, None] * n[None]                    # body mirrored in the plane
            d2 = Cm - pos; L2 = np.linalg.norm(d2, axis=1); um = d2 / L2[:, None]
            cos2 = np.clip(-(Nb * (Cb - (pos - 2 * ((pos - p0) @ n) * n)) / L2[:, None]).sum(1), 0, 1)
            cos1 = np.clip(-(Nb * u1).sum(1), 0, 1)
            g1 = 2 * (n_exp + 1) * np.clip(u1 @ f, 0, 1) ** n_exp; g2 = 2 * (n_exp + 1) * np.clip(um @ f, 0, 1) ** n_exp
            sig = sigma / np.maximum(cos1 ** 2, 1e-6) * cos1 * cos2              # bistatic Lambertian
            amp = cfg.multipath_gamma * np.sqrt(g1 * g2 * lam ** 2 * np.maximum(sig, 0) / ((4 * math.pi) ** 3 * R1 ** 2 * L2 ** 2))
            ok = amp > 0
            if not ok.any(): continue
            L = R1 + L2; img = pos - 2 * ((pos - p0) @ n) * n; u2 = (Cb - img) / L2[:, None]
            fd = -((vel * u1).sum(1) + (vel * u2).sum(1)) / lam
            t_hit = ((p0 - pos) @ n) / np.maximum(um @ n, 1e-9); q = pos + um * t_hit[:, None]
            # both path orders (radar->body->plane->radar and reverse) share delay and Doppler: one scatterer whose
            # RX response is the sum of the direct-arrival and plane-arrival steering vectors
            steer = (np.exp(1j * 2 * math.pi / lam * (u1 @ off.T)) + np.exp(1j * 2 * math.pi / lam * (um @ off.T))).T
            ph = np.exp(1j * 2 * math.pi * (k + 1) * 0.37)
            As.append((amp * ph)[None] * steer); taus.append(L / C0); fds.append(fd)
            poss += [Cb]; kinds += [np.full(len(Cb), k + 1, np.int8)]; Rs += [L / 2]
            amps += [amp]; nrms += [Nb]; bounce += [q]
        if not taus: return out
        out["tau"] = np.concatenate([out["tau"], *taus]); out["a"] = np.concatenate([out["a"], *As], 1); out["fd"] = np.concatenate([out["fd"], *fds])
        out["moving"] = np.concatenate([out["moving"], np.ones(sum(len(t) for t in taus), bool)])
        out["R"] = np.concatenate([out["R"], *Rs]); out["pos"] = np.concatenate([out["pos"], *poss]); out["amp"] = np.concatenate([out["amp"], *amps])
        out["normal"] = np.concatenate([out["normal"], *nrms]); out["kind"] = np.concatenate([out["kind"], *kinds])
        out["bounce"] = np.concatenate([np.full((len(out["kind"]) - len(np.concatenate(bounce)), 3), np.nan), *bounce])
        return out

    def _synth(self, tau, a, fd):
        cfg = self.cfg
        S = cfg.slope_hz_s
        if torch is None:                                             # same maths in numpy (float64)
            tn = np.arange(cfg.num_samples) / cfg.sample_rate_hz; tm = np.arange(cfg.num_chirps) * cfg.chirp_period_tx_s
            pt_w = 10 ** (cfg.tx_power_dbm / 10) * 1e-3; carrier = np.mod(2 * np.pi * cfg.f0_hz * tau, 2 * np.pi)
            U = np.exp(1j * 2 * np.pi * (S * tau - fd)[:, None] * tn[None]); Vm = np.exp(-1j * 2 * np.pi * np.asarray(fd)[:, None] * tm[None])
            c = np.sqrt(2 * pt_w) * np.abs(a) * np.exp(1j * (carrier[None] - np.angle(a)))
            Y = np.stack([(ck[:, None] * Vm).T @ U for ck in c])
            return Y if cfg.complex_if else Y.real.astype(np.float64)
        tn = torch.arange(cfg.num_samples, device=self.dev, dtype=torch.float32) / cfg.sample_rate_hz
        tm = torch.arange(cfg.num_chirps, device=self.dev, dtype=torch.float32) * cfg.chirp_period_tx_s
        pt_w = 10 ** (cfg.tx_power_dbm / 10) * 1e-3
        carrier = np.mod(2 * np.pi * cfg.f0_hz * tau, 2 * np.pi)
        fb = torch.as_tensor(S * tau - fd, dtype=torch.float32, device=self.dev)
        fdt = torch.as_tensor(fd, dtype=torch.float32, device=self.dev)
        x = 2 * np.pi * fb[:, None] * tn[None]; U = torch.complex(torch.cos(x), torch.sin(x))
        y = -2 * np.pi * fdt[:, None] * tm[None]; Vm = torch.complex(torch.cos(y), torch.sin(y))
        c = np.sqrt(2 * pt_w) * np.abs(a) * np.exp(1j * (carrier[None] - np.angle(a)))
        Ct = torch.as_tensor(c, dtype=torch.complex64, device=self.dev)
        Y = torch.einsum("kp,pm,pn->kmn", Ct, Vm, U)
        return Y.cpu().numpy() if cfg.complex_if else Y.real.cpu().numpy()

    def frame(self, verts, vel):
        cfg = self.cfg; nrx = len(cfg.rx_layout)
        sc = self.scatterers(verts, vel)
        if sc is None:
            sc = {"tau": np.zeros(0), "a": np.zeros((nrx, 0), complex), "fd": np.zeros(0), "moving": np.zeros(0, bool), "R": np.zeros(0),
                  "pos": np.zeros((0, 3)), "normal": np.zeros((0, 3)), "amp": np.zeros(0), "kind": np.zeros(0, np.int8)}
        dyn = self._synth(sc["tau"], sc["a"], sc["fd"]) if len(sc["tau"]) else np.zeros((nrx, cfg.num_chirps, cfg.num_samples),
                                                                                           complex if cfg.complex_if else float)
        mov = sc["moving"]
        pw = (lambda y: float(np.mean(np.abs(y) ** 2)) / 2) if cfg.complex_if else (lambda y: float(np.mean(y ** 2)))   # real-part power
        p_dyn = pw(self._synth(sc["tau"][mov], sc["a"][:, mov], sc["fd"][mov])) if mov.any() and not mov.all() else pw(dyn)
        leak = 10 ** (cfg.leak_db / 20)
        lk = np.full((nrx, 1), leak, complex)
        if getattr(cfg, "rx_phase_rad", None): lk = lk * np.exp(-1j * np.asarray(cfg.rx_phase_rad, float))[:, None]
        out = dyn + self._synth(np.array([2 * 0.03 / C0]), lk, np.zeros(1))
        if self.static_cached:
            g = cfg.clutter_scale * (1.0 + cfg.clutter_flicker * self.rng.normal()) if cfg.clutter_flicker > 0 else cfg.clutter_scale
            out = out + g * self._static_cube()
        if getattr(cfg, "chirp_jitter", 0.0) > 0:                       # slow-time AR(1) amplitude jitter (before the noise floor)
            rho = float(getattr(cfg, "chirp_jitter_rho", 0.9)); e = np.empty(cfg.num_chirps); w = self.rng.normal(0, 1, cfg.num_chirps)
            e[0] = w[0]
            for c in range(1, cfg.num_chirps): e[c] = rho * e[c - 1] + math.sqrt(1 - rho * rho) * w[c]
            nper = out.shape[1] // cfg.num_chirps if out.shape[1] != cfg.num_chirps else 1
            out = out * (1.0 + cfg.chirp_jitter * np.repeat(e, nper)[:out.shape[1]])[None, :, None]
        noise_w = K_B * T0 * (cfg.sample_rate_hz / 2) * 10 ** (cfg.nf_db / 10) + p_dyn * 10 ** (-cfg.snr_cap_db / 10)
        n = self.rng.normal(0, 1, out.shape) + (1j * self.rng.normal(0, 1, out.shape) if cfg.complex_if else 0)
        rho = float(getattr(cfg, "noise_frame_rho", 0.0))
        if rho > 0 and self._noise_prev is not None and self._noise_prev.shape == n.shape:
            n = rho * self._noise_prev + math.sqrt(1 - rho * rho) * n                # unit variance kept
        self._noise_prev = n
        out = out + math.sqrt(noise_w) * n                            # complex IF: I and Q each carry the real-IF noise power
        return (out.astype(np.complex64) if cfg.complex_if else out.astype(np.float32)), sc
