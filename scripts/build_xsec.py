#!/usr/bin/env python3
"""断面図ビューア用データ作成 (GitHub Actions 用)

AIFS-single (ECMWF open data) / AIGFS (NOAA NOMADS) の
  1000/925/850/700/600hPa の 気温・比湿・ジオポテンシャル高度,
  2m気温, (2m湿度/露点), 6時間降水量
を日本周辺(22-48N, 122-148E, 0.25度)に切り出し、量子化して
out/<model>.bin.gz と out/meta.json に書き出す。
"""

import datetime as dt
import gzip
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import eccodes
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------------------------------------------------------------- 設定
OUT_DIR = os.getenv("OUT_DIR", "out")
LEVELS = (1000, 925, 850, 700, 600)
LAT_TOP, LAT_BOT, LON_W, LON_E, D = 48.0, 22.0, 122.0, 148.0, 0.25
NY = int(round((LAT_TOP - LAT_BOT) / D)) + 1
NX = int(round((LON_E - LON_W) / D)) + 1
MAX_STEP = int(os.getenv("MAX_STEP", "144"))
STEPS = list(range(0, MAX_STEP + 1, 6))

NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"
N_WORKERS = int(os.getenv("N_WORKERS", "4"))
NOAA_MIN_INTERVAL = float(os.getenv("NOAA_MIN_INTERVAL", "0.6"))
NOAA_MERGE_GAP = 4 * 1024 * 1024

UTC = dt.timezone.utc
FMT = "%Y-%m-%dT%H:%M:%SZ"
START = time.monotonic()


def log(msg):
    print(f"[{time.monotonic() - START:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- HTTP (NOMADS レート制限対策)
S = requests.Session()
S.mount("https://", HTTPAdapter(
    max_retries=Retry(total=4, connect=4, read=2, backoff_factor=1.5,
                      status_forcelist=[500, 502, 504], allowed_methods=["GET", "HEAD"]),
    pool_connections=16, pool_maxsize=16))
S.headers.update({"User-Agent": "AIXsecBuilder/1.0"})

_rl_lock = threading.Lock()
_rl_next = 0.0


def nomads_request(method, url, **kw):
    """全スレッド共通で間隔制限。302/403/429/503 は制限中とみなし待つ。"""
    global _rl_next
    for attempt in range(6):
        with _rl_lock:
            now = time.monotonic()
            wait = max(0.0, _rl_next - now)
            _rl_next = max(now, _rl_next) + NOAA_MIN_INTERVAL
        if wait:
            time.sleep(wait)
        r = S.request(method, url, allow_redirects=False, **kw)
        if r.status_code in (200, 206, 404):
            return r
        if r.status_code in (301, 302, 303, 307, 308, 403, 429, 503):
            pause = min(90, 10 * 2 ** attempt)
            log(f"[NOAA] throttled HTTP {r.status_code}, pause {pause}s")
            with _rl_lock:
                _rl_next = max(_rl_next, time.monotonic() + pause)
            continue
        return r
    raise RuntimeError(f"NOMADS throttled too long: {url}")


# ---------------------------------------------------------------- GRIB 検証・デコード
def grib_messages(data):
    pos, total = 0, len(data)
    while pos < total:
        if total - pos < 16 or data[pos:pos + 4] != b"GRIB":
            raise ValueError(f"Invalid GRIB at pos={pos}")
        if data[pos + 7] == 2:
            n = int.from_bytes(data[pos + 8:pos + 16], "big")
        elif data[pos + 7] == 1:
            n = int.from_bytes(data[pos + 4:pos + 7], "big")
        else:
            raise ValueError("Unsupported GRIB edition")
        if n < 12 or pos + n > total or data[pos + n - 4:pos + n] != b"7777":
            raise ValueError(f"Invalid GRIB message length at pos={pos}")
        yield data[pos:pos + n]
        pos += n


def gget(gid, name, default=None):
    try:
        return eccodes.codes_get(gid, name)
    except Exception:
        return default


_grid_cache = {}


def grid_index(gid):
    """全球格子 -> 対象領域の (flat index, 行, 列)。格子の幾何をキーに1回だけ計算。"""
    key = tuple(gget(gid, k) for k in (
        "Ni", "Nj", "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees", "longitudeOfLastGridPointInDegrees",
        "iScansNegatively", "jScansPositively"))
    if key not in _grid_cache:
        lats = eccodes.codes_get_array(gid, "latitudes")
        lons = eccodes.codes_get_array(gid, "longitudes") % 360.0
        eps = 1e-6
        m = ((lats <= LAT_TOP + eps) & (lats >= LAT_BOT - eps)
             & (lons >= LON_W - eps) & (lons <= LON_E + eps))
        sel = np.flatnonzero(m)
        iy = np.rint((LAT_TOP - lats[sel]) / D).astype(int)
        ix = np.rint((lons[sel] - LON_W) / D).astype(int)
        _grid_cache[key] = (sel, iy, ix)
    return _grid_cache[key]


def classify(gid):
    """-> (変数名, ジオポテンシャル[m2/s2]か) / None
    t{lv} q{lv} h{lv}: 等圧面 / t2 d2 r2: 2m気温・露点・相対湿度 / pr: 降水量"""
    lt = gget(gid, "typeOfLevel", "")
    sn = gget(gid, "shortName", "")
    pc, pn = gget(gid, "parameterCategory"), gget(gid, "parameterNumber")
    lev = gget(gid, "level")
    if lt == "isobaricInhPa":
        if lev not in LEVELS:
            return None
        kind = {(0, 0): "t", (1, 0): "q", (3, 5): "h", (3, 4): "h"}.get((pc, pn))
        gp = (pc, pn) == (3, 4)
        if kind is None:
            kind = {"t": "t", "q": "q", "gh": "h", "z": "h"}.get(sn)
            gp = sn == "z"
        return (f"{kind}{lev}", gp) if kind else None
    if lt == "heightAboveGround" and lev == 2:
        k = ({(0, 0): "t2", (0, 6): "d2", (1, 1): "r2"}.get((pc, pn))
             or {"2t": "t2", "2d": "d2", "2r": "r2"}.get(sn))
        return (k, False) if k else None
    if lt == "surface" and ((pc, pn) == (1, 8) or sn == "tp"):
        return ("pr", False)
    return None


def decode_fields(data):
    """GRIB bytes -> [(var, startStep, endStep, 2D配列(NY,NX))]"""
    out = []
    for msg in grib_messages(data):
        gid = eccodes.codes_new_from_message(msg)
        try:
            c = classify(gid)
            if c is None:
                continue
            var, gp = c
            sel, iy, ix = grid_index(gid)
            vals = eccodes.codes_get_values(gid)
            f = np.full((NY, NX), np.nan)
            f[iy, ix] = vals[sel]
            if gp:
                f /= 9.80665
            if var == "pr" and gget(gid, "units", "") == "m":
                f *= 1000.0
            out.append((var, gget(gid, "startStep", 0), gget(gid, "endStep", 0), f))
        finally:
            eccodes.codes_release(gid)
    return out


# ---------------------------------------------------------------- 物理
def rh_from_q(q, T, p_hpa):
    q = np.maximum(q, 0.0)
    e = q * p_hpa / (0.622 + 0.378 * q)
    tc = T - 273.15
    es = 6.112 * np.exp(17.62 * tc / (243.12 + tc))
    return np.clip(100 * e / es, 0, 100)


def rh_from_td(T, Td):
    f = lambda t: np.exp(17.62 * t / (243.12 + t))
    return np.clip(100 * f(Td - 273.15) / f(T - 273.15), 0, 100)


# ---------------------------------------------------------------- 量子化・書き出し
def i16(a, scale):
    x = np.round(a * scale)
    bad = ~np.isfinite(a)
    x = np.clip(np.nan_to_num(x), -32767, 32767)
    x[bad] = -32768
    return x.astype("<i2").tobytes()


def u8(a):
    bad = ~np.isfinite(a)
    x = np.clip(np.nan_to_num(np.round(a)), 0, 100)
    x[bad] = 255
    return x.astype("u1").tobytes()


def u16(a, scale):
    bad = ~np.isfinite(a)
    x = np.clip(np.nan_to_num(np.round(a * scale)), 0, 65534)
    x[bad] = 65535
    return x.astype("<u2").tobytes()


def pack_blocks(by_step):
    """by_step: {step: {var: 2D}} -> bytes。1ステップ=
    T(i16 0.01C) Z(i16 m) T2(i16) PR(u16 0.1mm) RH(u8) RH2(u8)  の順。"""
    nan2 = np.full((NY, NX), np.nan)
    p = np.array(LEVELS, float)[:, None, None]
    out = []
    for s in STEPS:
        F = by_step.get(s, {})
        g = lambda v: F.get(v, nan2)
        T = np.stack([g(f"t{lv}") for lv in LEVELS])
        Q = np.stack([g(f"q{lv}") for lv in LEVELS])
        Z = np.stack([g(f"h{lv}") for lv in LEVELS])
        RH = rh_from_q(np.where(np.isfinite(Q), Q, np.nan), T, p)
        t2 = g("t2")
        if "r2" in F:
            rh2 = F["r2"]
        elif "d2" in F:
            rh2 = rh_from_td(t2, F["d2"])
        else:
            rh2 = nan2
        pr = np.zeros((NY, NX)) if s == 0 else g("pr")
        out += [i16(T - 273.15, 100), i16(Z, 1), i16(t2 - 273.15, 100), u16(pr, 10),
                u8(RH), u8(rh2)]
    blob = b"".join(out)
    per = len(blob) // len(STEPS)
    assert per % 2 == 0, "block size must be even"
    return blob, per


# ---------------------------------------------------------------- AIGFS (NOMADS)
def noaa_url(init, f, kind):
    ymd, hh = init.strftime("%Y%m%d"), init.strftime("%H")
    return (f"{NOMADS}/aigfs/prod/aigfs.{ymd}/{hh}/model/atmos/grib2/"
            f"aigfs.t{hh}z.{kind}.f{f:03d}.grib2")


def noaa_get(url, kind):
    """.idx から必要レコードだけRange取得 (pres: TMP/SPFH/HGT の対象等圧面, sfc: 2m気温/湿度/降水)"""
    levels = {f"{lv} mb" for lv in LEVELS}

    def wanted(l):
        if len(l) < 5:
            return False
        if kind == "sfc":
            return ((l[3] in ("TMP", "DPT", "RH") and l[4] == "2 m above ground")
                    or (l[3] == "APCP" and l[4] == "surface"))
        return l[3] in ("TMP", "SPFH", "HGT") and l[4] in levels

    r = nomads_request("GET", url + ".idx", timeout=(20, 60))
    if r.status_code != 200:
        raise RuntimeError(f"idx HTTP {r.status_code}: {url}")
    lines = [x.split(":") for x in r.text.splitlines() if x.strip()]
    gap = 0 if kind == "sfc" else NOAA_MERGE_GAP
    ranges = []
    for i, l in enumerate(lines):
        if not wanted(l):
            continue
        start = int(l[1])
        end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else None
        if ranges and ranges[-1][1] is not None and start - ranges[-1][1] - 1 <= gap:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
    if not ranges:
        names = sorted({f"{l[3]}:{l[4]}" for l in lines if len(l) >= 5})[:40]
        raise RuntimeError(f"必要レコードがidxにありません({kind}) {url} 例={names}")
    chunks = []
    for a, b in ranges:
        rv = f"bytes={a}-{b}" if b is not None else f"bytes={a}-"
        g = nomads_request("GET", url, headers={"Range": rv, "Accept-Encoding": "identity"},
                           timeout=(30, 180))
        if g.status_code != 206 or not g.content.startswith(b"GRIB"):
            raise RuntimeError(f"Range failed HTTP {g.status_code}: {url}")
        chunks.append(g.content)
    data = b"".join(chunks)
    list(grib_messages(data))          # 構造検証
    return data


def noaa_latest():
    now = dt.datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    base = now.replace(hour=now.hour // 6 * 6)
    for k in range(8):
        init = base - dt.timedelta(hours=6 * k)
        try:
            codes = [nomads_request("HEAD", noaa_url(init, MAX_STEP, kd), timeout=(15, 30)).status_code
                     for kd in ("pres", "sfc")]
        except Exception:
            codes = [-1]
        log(f"[AIGFS] check {init:%Y-%m-%d %H}Z: {codes}")
        if all(c == 200 for c in codes):
            return init
    return None


def run_aigfs(init):
    def one(f):
        out = {}
        for kind in ("pres", "sfc"):
            for var, a, e, fld in decode_fields(noaa_get(noaa_url(init, f, kind), kind)):
                if var == "pr" and e - a != 6:      # APCP は6時間区間値
                    continue
                out[var] = fld
        log(f"[AIGFS] f{f:03d} done ({sorted(out)[:3]}... {len(out)} vars)")
        return f, out

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        return dict(ex.map(one, STEPS))


# ---------------------------------------------------------------- AIFS-single (ECMWF open data)
def ecmwf_client():
    from ecmwf.opendata import Client
    return Client(source=os.getenv("ECMWF_SOURCE", "ecmwf"))


def aifs_latest():
    t = ecmwf_client().latest(model="aifs-single", stream="oper", type="fc",
                              step=MAX_STEP, param="2t")
    return t.replace(tzinfo=UTC)


def run_aifs(init):
    cl = ecmwf_client()
    common = dict(date=init.strftime("%Y%m%d"), time=init.hour, step=STEPS,
                  model="aifs-single", stream="oper", type="fc")
    by, tp = {}, {}
    with tempfile.TemporaryDirectory() as d:
        p_pl, p_sf = os.path.join(d, "pl.grib2"), os.path.join(d, "sfc.grib2")
        try:
            cl.retrieve(**common, levtype="pl", levelist=list(LEVELS), param=["t", "q", "gh"], target=p_pl)
        except Exception as e:
            log(f"[AIFS] gh取得失敗({e!r}) -> z で再取得")
            cl.retrieve(**common, levtype="pl", levelist=list(LEVELS), param=["t", "q", "z"], target=p_pl)
        cl.retrieve(**common, levtype="sfc", param=["2t", "2d", "tp"], target=p_sf)
        for p in (p_pl, p_sf):
            with open(p, "rb") as f:
                for var, a, e, fld in decode_fields(f.read()):
                    if var == "pr":
                        tp[e] = fld                      # 0hからの積算
                    else:
                        by.setdefault(e, {})[var] = fld
    for e in STEPS[1:]:
        if e in tp and (e - 6 in tp or e - 6 == 0):
            prev = tp.get(e - 6, 0.0)
            by.setdefault(e, {})["pr"] = np.maximum(tp[e] - prev, 0.0)
    return by


# ---------------------------------------------------------------- メイン
MODELS = {
    "aifs": ("AIFS-single", aifs_latest, run_aifs),
    "aigfs": ("AIGFS", noaa_latest, run_aigfs),
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta_path = os.path.join(OUT_DIR, "meta.json")
    meta = {"models": {}}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    meta.setdefault("models", {})
    changed = False

    for key, (label, latest, run) in MODELS.items():
        try:
            log(f"===== {label} =====")
            init = latest()
            if not init:
                log(f"[{key}] 利用可能な予報なし")
                continue
            old = meta["models"].get(key, {})
            if old.get("init") == init.strftime(FMT) and os.path.exists(
                    os.path.join(OUT_DIR, old.get("file", "x"))):
                log(f"[{key}] 最新 ({init:%Y-%m-%d %H}Z) のためスキップ")
                continue
            log(f"[{key}] 取得開始 {init:%Y-%m-%d %H}Z")
            by = run(init)
            blob, per = pack_blocks(by)
            fname = f"{key}.bin.gz"
            with open(os.path.join(OUT_DIR, fname), "wb") as f:
                f.write(gzip.compress(blob, 6))
            meta["models"][key] = {"label": label, "init": init.strftime(FMT), "steps": STEPS,
                                   "file": fname, "block_bytes": per}
            changed = True
            log(f"[{key}] 完了 raw={len(blob) / 1e6:.1f}MB")
        except Exception as e:
            log(f"[{key}] FAILED: {e!r}")

    if changed:
        meta["grid"] = {"lat_top": LAT_TOP, "lat_bot": LAT_BOT, "lon_w": LON_W, "lon_e": LON_E,
                        "d": D, "ny": NY, "nx": NX, "levels": list(LEVELS)}
        meta["generated"] = dt.datetime.now(UTC).strftime(FMT)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, separators=(",", ":"))
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"changed={'true' if changed else 'false'}\n")


if __name__ == "__main__":
    main()
