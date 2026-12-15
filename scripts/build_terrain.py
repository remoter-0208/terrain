#!/usr/bin/env python3
"""ERA5 地表ジオポテンシャルから地形高度[m]を作る (1回だけ実行すればよい)
環境変数 CDSAPI_URL / CDSAPI_KEY が必要 (https://cds.climate.copernicus.eu/)。
出力: docs/xsec/data/terrain.bin  (int16 little-endian, shape=(ny,nx), 北→南, 西→東)
"""
import os

import cdsapi
import numpy as np
import xarray as xr

LAT_TOP, LAT_BOT, LON_W, LON_E, D = 48.0, 22.0, 122.0, 148.0, 0.25
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "xsec", "data", "terrain.bin")

cdsapi.Client().retrieve(
    "reanalysis-era5-single-levels",
    {"product_type": "reanalysis", "variable": "geopotential",
     "year": "2020", "month": "01", "day": "01", "time": "00:00",
     "area": [LAT_TOP + 1, LON_W - 1, LAT_BOT - 1, LON_E + 1],
     "data_format": "netcdf", "download_format": "unarchived"},
    "era5_z.nc")

z = xr.open_dataset("era5_z.nc")["z"].squeeze(drop=True)
z = z.sortby("latitude").sortby("longitude")
lats = np.arange(LAT_TOP, LAT_BOT - 1e-6, -D)
lons = np.arange(LON_W, LON_E + 1e-6, D)
h = np.maximum(z.interp(latitude=lats, longitude=lons).values / 9.80665, 0.0)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.round(h).astype("<i2").tofile(OUT)
print("terrain:", h.shape, "max", float(h.max()), "m ->", OUT)
