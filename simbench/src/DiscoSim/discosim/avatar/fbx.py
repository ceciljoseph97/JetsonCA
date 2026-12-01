"""Minimal binary FBX reader (7.x): node tree, objects, connections. Pure python + numpy + zlib."""
from __future__ import annotations
import struct, zlib
import numpy as np

_ARR = {b"f": np.float32, b"d": np.float64, b"l": np.int64, b"i": np.int32, b"b": np.int8}


class Node:
    __slots__ = ("name", "props", "kids")
    def __init__(self, name, props, kids): self.name, self.props, self.kids = name, props, kids
    def find(self, name): return next((k for k in self.kids if k.name == name), None)
    def all(self, name): return [k for k in self.kids if k.name == name]
    def __repr__(self): return f"Node({self.name}, {len(self.props)} props, {len(self.kids)} kids)"


def _props(buf, off, n):
    out = []
    for _ in range(n):
        t = buf[off:off + 1]; off += 1
        if t == b"Y": out.append(struct.unpack_from("<h", buf, off)[0]); off += 2
        elif t == b"C": out.append(bool(buf[off])); off += 1
        elif t == b"I": out.append(struct.unpack_from("<i", buf, off)[0]); off += 4
        elif t == b"F": out.append(struct.unpack_from("<f", buf, off)[0]); off += 4
        elif t == b"D": out.append(struct.unpack_from("<d", buf, off)[0]); off += 8
        elif t == b"L": out.append(struct.unpack_from("<q", buf, off)[0]); off += 8
        elif t in _ARR:
            ln, enc, cl = struct.unpack_from("<III", buf, off); off += 12
            raw = buf[off:off + cl]; off += cl
            if enc == 1: raw = zlib.decompress(raw)
            out.append(np.frombuffer(raw, _ARR[t], ln).copy())
        elif t in (b"S", b"R"):
            ln = struct.unpack_from("<I", buf, off)[0]; off += 4
            s = bytes(buf[off:off + ln]); off += ln
            out.append(s.decode("utf-8", "replace") if t == b"S" else s)
        else: raise ValueError(f"FBX: unknown property type {t!r} at {off}")
    return out


def load(path):
    buf = memoryview(open(path, "rb").read())
    if bytes(buf[:18]) != b"Kaydara FBX Binary": raise ValueError("not a binary FBX (ASCII FBX unsupported)")
    ver = struct.unpack_from("<I", buf, 23)[0]
    wide = ver >= 7500; hdr = 25 if wide else 13

    def node(off):
        if wide: end, n, plen = struct.unpack_from("<QQQ", buf, off); off += 24
        else: end, n, plen = struct.unpack_from("<III", buf, off); off += 12
        if end == 0: return None, off
        nl = buf[off]; off += 1
        name = bytes(buf[off:off + nl]).decode(); off += nl
        props = _props(buf, off, n); off += plen
        kids = []
        while off < end - hdr:
            k, off2 = node(off)
            if k is None: off = off2; break
            kids.append(k); off = off2
        return Node(name, props, kids), end

    roots, off = [], 27
    while off < len(buf) - hdr:
        k, off2 = node(off)
        if k is None: break
        roots.append(k); off = off2
    return Node("root", [ver], roots)


def props70(node):
    """Properties70 -> {name: values}"""
    p = node.find("Properties70"); d = {}
    if p is None: return d
    for k in p.all("P"): d[k.props[0]] = k.props[4:]
    return d


class Scene:
    """objects by id, class, name; connections child->parents and parent->children."""
    def __init__(self, path):
        self.root = load(path); self.version = self.root.props[0]
        objs = self.root.find("Objects")
        self.obj = {o.props[0]: o for o in objs.kids}
        self.parents, self.children = {}, {}
        for c in self.root.find("Connections").all("C"):
            if c.props[0] == "OO" or c.props[0] == "OP":
                ch, par = c.props[1], c.props[2]
                self.parents.setdefault(ch, []).append(par); self.children.setdefault(par, []).append(ch)
        gs = props70(self.root.find("GlobalSettings")) if self.root.find("GlobalSettings") else {}
        self.unit_cm = float(gs.get("UnitScaleFactor", [1.0])[0])
        self.up_axis = int(gs.get("UpAxis", [1])[0]); self.up_sign = int(gs.get("UpAxisSign", [1])[0])
        self.front_axis = int(gs.get("FrontAxis", [2])[0]); self.front_sign = int(gs.get("FrontAxisSign", [1])[0])
        self.coord_axis = int(gs.get("CoordAxis", [0])[0]); self.coord_sign = int(gs.get("CoordAxisSign", [1])[0])

    @staticmethod
    def name(o): return o.props[1].split("\x00")[0]
    @staticmethod
    def cls(o): return o.props[2] if len(o.props) > 2 else ""
    def kids_of(self, oid, kind=None):
        return [self.obj[c] for c in self.children.get(oid, []) if c in self.obj and (kind is None or self.obj[c].name == kind)]
    def parents_of(self, oid, kind=None):
        return [self.obj[c] for c in self.parents.get(oid, []) if c in self.obj and (kind is None or self.obj[c].name == kind)]
