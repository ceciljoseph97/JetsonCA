"""glTF 2.0 reading with numpy only: .glb and .gltf (+ external .bin / images), node hierarchy,
static meshes with PBR materials (for environment models) and raw accessors (for the skinned avatar).
World convention after conversion: z up, metres (P_YUP maps glTF y-up -> z-up like Blender's importer)."""
from __future__ import annotations
import json, struct
from pathlib import Path
import numpy as np

CTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
P_YUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def _q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class GLTF:
    def __init__(self, path):
        self.path = Path(path); b = self.path.read_bytes()
        if b[:4] == b"glTF":
            n = struct.unpack("<I", b[12:16])[0]
            self.j = json.loads(b[20:20 + n]); off = 20 + n
            ln = struct.unpack("<I", b[off:off + 4])[0]
            self.buffers = [b[off + 8: off + 8 + ln]]
        else:
            self.j = json.loads(b.decode("utf8"))
            self.buffers = [(self.path.parent / bf["uri"]).read_bytes() for bf in self.j.get("buffers", [])]
        self.bin = self.buffers[0] if self.buffers else b""

    def acc(self, i):
        a = self.j["accessors"][i]; bv = self.j["bufferViews"][a["bufferView"]]
        buf = self.buffers[bv.get("buffer", 0)]
        dt = CTYPES[a["componentType"]]; nc = NCOMP[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0); isz = np.dtype(dt).itemsize * nc
        if stride and stride != isz:
            raw = np.frombuffer(buf, np.uint8, count=stride * a["count"], offset=start).reshape(a["count"], stride)[:, :isz]
            arr = raw.copy().view(dt).reshape(a["count"], nc)
        else:
            arr = np.frombuffer(buf, dt, count=a["count"] * nc, offset=start).reshape(a["count"], nc).copy()
        if a.get("normalized"):
            arr = arr.astype(np.float32) / np.iinfo(dt).max
        return arr

    def image_bytes(self, i=0):
        im = self.j["images"][i]
        if "uri" in im:
            p = self.path.parent / im["uri"]
            return p.read_bytes(), ("image/png" if p.suffix.lower() == ".png" else "image/jpeg")
        bv = self.j["bufferViews"][im["bufferView"]]; s = bv.get("byteOffset", 0)
        return self.buffers[bv.get("buffer", 0)][s:s + bv["byteLength"]], im.get("mimeType", "image/jpeg")

    def image_file(self, i, cache_dir):
        im = self.j["images"][i]
        if "uri" in im:
            return self.path.parent / im["uri"]
        data, mime = self.image_bytes(i)
        out = Path(cache_dir) / f"{self.path.stem}_img{i}{'.png' if 'png' in mime else '.jpg'}"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(data)
        return out

    def node_local(self, n):
        nd = self.j["nodes"][n]
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        if "scale" in nd: M = np.diag([*nd["scale"], 1.0]) @ M
        if "rotation" in nd: R = np.eye(4); R[:3, :3] = _q2m(nd["rotation"]); M = R @ M
        if "translation" in nd: T = np.eye(4); T[:3, 3] = nd["translation"]; M = T @ M
        return M

    def world_matrices(self):
        parent = {}
        for i, nd in enumerate(self.j["nodes"]):
            for c in nd.get("children", []): parent[c] = i
        W = {}
        def get(i):
            if i not in W:
                W[i] = (get(parent[i]) if i in parent else np.eye(4)) @ self.node_local(i)
            return W[i]
        for i in range(len(self.j["nodes"])): get(i)
        return W, parent

    def static_meshes(self, cache_dir):
        """Every mesh primitive in world space (z-up, metres): dicts V, F, uv, material (PBR + texture files)."""
        W, _ = self.world_matrices(); out = []
        for ni, nd in enumerate(self.j["nodes"]):
            if "mesh" not in nd or "skin" in nd: continue
            M = W[ni]
            for prim in self.j["meshes"][nd["mesh"]]["primitives"]:
                at = prim["attributes"]
                V = self.acc(at["POSITION"]).astype(float)
                V = (np.c_[V, np.ones(len(V))] @ M.T)[:, :3] @ P_YUP.T
                F = (self.acc(prim["indices"]).reshape(-1, 3) if "indices" in prim
                     else np.arange(len(V)).reshape(-1, 3)).astype(np.int64)
                uv = self.acc(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else None
                mat = {"base_color": [0.8, 0.8, 0.8, 1.0], "metallic": 0.0, "roughness": 0.7,
                       "texture": None, "normal_texture": None, "orm_texture": None, "name": ""}
                if "material" in prim:
                    m = self.j["materials"][prim["material"]]; pbr = m.get("pbrMetallicRoughness", {})
                    mat["base_color"] = pbr.get("baseColorFactor", mat["base_color"])
                    mat["metallic"] = pbr.get("metallicFactor", 1.0 if "metallicRoughnessTexture" in pbr else 0.0)
                    mat["roughness"] = pbr.get("roughnessFactor", 1.0)
                    tex = lambda key, src: (self.image_file(self.j["textures"][src[key]["index"]]["source"], cache_dir)
                                            if key in src else None)
                    mat["texture"] = tex("baseColorTexture", pbr); mat["orm_texture"] = tex("metallicRoughnessTexture", pbr)
                    mat["normal_texture"] = tex("normalTexture", m); mat["name"] = m.get("name", "")
                out.append({"V": V, "F": F, "uv": uv, "material": mat, "node": nd.get("name", str(ni))})
        return out


GLB = GLTF      # name used by the avatar
