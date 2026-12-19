"""BPI Challenge 2012 (XES.GZ) veri indirici ve akış tabanlı XML ayrıştırıcı.

Kullanım:
    python -m src.data_loader
"""
from __future__ import annotations

import argparse
import gzip
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from . import config as C


def download_xes(force: bool = False) -> None:
    if C.RAW_XES_GZ.exists() and C.RAW_XES_GZ.stat().st_size > 1_000_000 and not force:
        print(f"XES dosyası zaten mevcut: {C.RAW_XES_GZ.name} ({C.RAW_XES_GZ.stat().st_size / 1e6:.1f} MB)")
        return
    print("BPI Challenge 2012 indiriliyor...")
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ProcessMiningProject/1.0)"}
    last_exc = None
    for url in C.BPI_2012_URLS:
        for attempt in range(1, 4):
            try:
                with requests.get(url, headers=headers, stream=True, timeout=180, allow_redirects=True) as r:
                    r.raise_for_status()
                    tmp = C.RAW_XES_GZ.with_suffix(".part")
                    total = 0
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=262_144):
                            if chunk:
                                f.write(chunk)
                                total += len(chunk)
                    if total < 500_000:
                        raise RuntimeError(f"Dosya beklenenden küçük ({total} bayt)")
                    tmp.replace(C.RAW_XES_GZ)
                    print(f"İndirme tamamlandı: {total / 1e6:.2f} MB → {C.RAW_XES_GZ.name}")
                    return
            except Exception as exc:
                last_exc = exc
                wait = 2 ** attempt
                print(f"  ! İstek başarısız ({exc}); {wait} sn sonra tekrar denenecek...")
                time.sleep(wait)
    raise RuntimeError(f"Tüm kaynaklar başarısız oldu: {last_exc}")


def parse_xes_to_csv(only_complete: bool = True) -> pd.DataFrame:
    """XES.GZ dosyasını düşük bellekli `iterparse` ile ayrıştırıp temiz CSV'ye dönüştürür."""
    print("XES olay kaydı ayrıştırılıyor...")
    t0 = time.time()
    rows = []
    case_id = None
    amount_req = None

    with gzip.open(C.RAW_XES_GZ, "rb") as fh:
        context = ET.iterparse(fh, events=("start", "end"))
        in_event = False
        ev: dict = {}
        for action, elem in context:
            tag = elem.tag.rsplit("}", 1)[-1]
            if action == "start":
                if tag == "trace":
                    case_id = None
                    amount_req = None
                elif tag == "event":
                    in_event = True
                    ev = {}
            else:
                if tag == "event":
                    in_event = False
                    lc = ev.get("lifecycle:transition", "COMPLETE")
                    if (not only_complete) or (lc == "COMPLETE"):
                        act = ev.get("concept:name", "")
                        rows.append((
                            case_id,
                            act,
                            C.ACTIVITY_TR.get(act, act),
                            act.split("_", 1)[0] if "_" in act else "OTHER",
                            lc,
                            ev.get("time:timestamp"),
                            ev.get("org:resource", "SYSTEM"),
                            amount_req,
                        ))
                    elem.clear()
                elif tag in ("string", "date", "int", "float"):
                    k = elem.attrib.get("key")
                    v = elem.attrib.get("value")
                    if in_event:
                        ev[k] = v
                    else:
                        if k == "concept:name":
                            case_id = v
                        elif k == "AMOUNT_REQ":
                            try:
                                amount_req = float(v)
                            except (TypeError, ValueError):
                                amount_req = None
                elif tag == "trace":
                    elem.clear()

    df = pd.DataFrame(
        rows,
        columns=[
            "case_id", "activity", "activity_tr", "subprocess",
            "lifecycle", "timestamp", "resource", "amount_req",
        ],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df = df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    df.to_csv(C.EVENTS_CSV, index=False)
    print(
        f"Ayrıştırma tamamlandı ({time.time() - t0:.1f} sn): "
        f"{len(df):,} olay, {df['case_id'].nunique():,} kredi başvurusu → {C.EVENTS_CSV.name}"
    )
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="Ham XES dosyasını yeniden indir")
    args = ap.parse_args()
    download_xes(args.force)
    parse_xes_to_csv(only_complete=True)


if __name__ == "__main__":
    main()
