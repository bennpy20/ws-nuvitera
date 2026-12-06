"""
fuseki_tools.py - alat bantu Apache Jena Fuseki untuk Tahap 3 (hanya pustaka standar Python + pandas)

Perintah:
  ping                      cek server Fuseki hidup
  upload                    unggah T-Box, A-Box, dan tautan owl:sameAs ke graf bernama (PUT = aman diulang)
  count                     hitung triples per graf
  query <berkas.rq>         jalankan satu kueri SPARQL (lokal atau federasi) dan tampilkan hasil + waktu
  check                     jalankan semua kueri di folder queries/ dan catat status (bukti "tanpa error")

Contoh (dari folder utama repo, saat Fuseki sudah berjalan):
  python scripts\\fuseki_tools.py ping
  python scripts\\fuseki_tools.py upload
  python scripts\\fuseki_tools.py query queries\\f1_wikidata_enrich.rq
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

GRAPHS = {   # nama -> (berkas, IRI graf bernama)
    "tbox": ("ontology/ontology_tbox.ttl", "urn:graph:tbox"),
    "abox": ("data/data_abox.ttl", "urn:graph:abox"),
    "links": ("data/links_sameas.ttl", "urn:graph:links"),
}


def http(method, url, data=None, headers=None, timeout=300):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except urllib.error.URLError as e:
        sys.exit(f"ERROR: tidak dapat terhubung ke {url}\n  ({e.reason})\n"
                 "Pastikan Fuseki sedang berjalan (lihat daftar perintah, langkah menjalankan server).")


def sparql(base, ds, query, timeout=300):
    """Kembalikan (kolom, baris, detik). Melempar RuntimeError bila server membalas error."""
    t0 = time.time()
    status, body = http("POST", f"{base}/{ds}/sparql",
                        data=urllib.parse.urlencode({"query": query}).encode(),
                        headers={"Content-Type": "application/x-www-form-urlencoded",
                                 "Accept": "application/sparql-results+json"}, timeout=timeout)
    secs = time.time() - t0
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {body.decode('utf-8', 'replace').strip()[:600]}")
    js = json.loads(body)
    cols = js["head"]["vars"]
    rows = [{c: b[c]["value"] if c in b else "" for c in cols} for b in js["results"]["bindings"]]
    return cols, rows, secs


def sparql_retry(base, ds, query, tries=3, wait=20):
    """Ulangi kueri bila galat sementara (5xx/timeout) dari endpoint publik."""
    for i in range(1, tries + 1):
        try:
            cols, rows, secs = sparql(base, ds, query)
            if i > 1:
                print(f"   (berhasil pada percobaan ke-{i})")
            return cols, rows, secs
        except RuntimeError as e:
            sementara = any(k in str(e) for k in ("HTTP 5", "timed out", "Bad Gateway"))
            if i == tries or not sementara:
                raise
            print(f"   [percobaan {i} gagal: {str(e)[:70]}] menunggu {wait} detik ...")
            time.sleep(wait)


def show(cols, rows, secs, limit=25, width=60):
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        fn = df.map if hasattr(df, "map") else df.applymap
        df = fn(lambda v: (v[:width] + "…") if isinstance(v, str) and len(v) > width else v)
        print(df.head(limit).to_string(index=False))
    else:
        print("(tidak ada baris hasil)")
    print(f"\n{len(rows)} baris | {secs:.2f} detik")


def cmd_ping(a):
    status, _ = http("GET", f"{a.base}/$/ping", timeout=10)
    print(f"Fuseki {'HIDUP' if status == 200 else 'TIDAK SEHAT'} (HTTP {status}) di {a.base}")


def cmd_upload(a):
    for name, (path, graph) in GRAPHS.items():
        p = Path(path)
        if not p.exists():
            print(f"[LEWATI] {name}: {path} tidak ada")
            continue
        status, body = http("PUT", f"{a.base}/{a.dataset}/data?graph={urllib.parse.quote(graph, safe='')}",
                            data=p.read_bytes(), headers={"Content-Type": "text/turtle; charset=utf-8"})
        ok = status in (200, 201, 204)
        print(f"[{'OK' if ok else 'GAGAL'}] {name:6} -> <{graph}>  (HTTP {status}, {p.stat().st_size / 1024:.0f} KB)")
        if not ok:
            print("   ", body.decode("utf-8", "replace")[:400])
    cmd_count(a)


def cmd_count(a):
    q = "SELECT ?graph (COUNT(*) AS ?triples) WHERE { GRAPH ?graph { ?s ?p ?o } } GROUP BY ?graph ORDER BY ?graph"
    cols, rows, secs = sparql(a.base, a.dataset, q)
    show(cols, rows, secs)
    print("TOTAL triples:", sum(int(r["triples"]) for r in rows))


def cmd_query(a):
    q = Path(a.file).read_text(encoding="utf-8")
    try:
        cols, rows, secs = sparql_retry(a.base, a.dataset, q)
    except RuntimeError as e:
        sys.exit(f"KUERI GAGAL -> {e}")
    show(cols, rows, secs, limit=a.limit)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=cols).to_csv(a.save, index=False, encoding="utf-8-sig")
        print("Hasil disimpan ke", a.save)


def cmd_check(a):
    files = sorted(Path(a.queries).glob("*.rq"))
    if not files:
        sys.exit(f"Tidak ada *.rq di {a.queries}")
    rows = []
    for f in files:
        if f.name.startswith("f"):
            time.sleep(10)   # jeda agar endpoint publik tidak membatasi laju
        try:
            cols, res, secs = sparql_retry(a.base, a.dataset, f.read_text(encoding="utf-8"))
            rows.append(dict(kueri=f.name, jenis="federasi" if f.name.startswith("f") else "lokal",
                             status="OK", baris=len(res), detik=round(secs, 2), galat=""))
        except RuntimeError as e:
            rows.append(dict(kueri=f.name, jenis="federasi" if f.name.startswith("f") else "lokal",
                             status="ERROR", baris=0, detik=0, galat=str(e)[:150]))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.log, index=False, encoding="utf-8-sig")
    print(f"\nRingkasan: {int((out.status == 'OK').sum())}/{len(out)} kueri OK | log: {a.log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:3030")
    ap.add_argument("--dataset", default="ecotourism")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    sub.add_parser("upload")
    sub.add_parser("count")
    q = sub.add_parser("query")
    q.add_argument("file")
    q.add_argument("--limit", type=int, default=25)
    q.add_argument("--save")
    c = sub.add_parser("check")
    c.add_argument("--queries", default="queries")
    c.add_argument("--log", default="logs/tahap3_check.csv")
    a = ap.parse_args()
    {"ping": cmd_ping, "upload": cmd_upload, "count": cmd_count, "query": cmd_query, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
