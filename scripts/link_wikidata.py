"""
link_wikidata.py - penautan entitas lokal ke Wikidata/DBpedia dengan owl:sameAs   [Tahap 3]

Alur 3 langkah (ada langkah KURASI MANUAL di tengah, karena owl:sameAs yang salah merusak graf):
  1) candidates     : cari kandidat tautan -> data/sameas_candidates.csv
  2) (manual)       : tim memeriksa CSV, isi kolom `approve` = y / n
  3) build          : tulis tautan yang disetujui -> data/links_sameas.ttl

Perintah bantu:
  check-seealso     : cek label asli QID yang tertulis di rdfs:seeAlso pada T-Box

Pemakaian (dari folder utama repo):
  python scripts\\link_wikidata.py candidates --contact "email@kampus.ac.id"
  python scripts\\link_wikidata.py build

Cara kerja kandidat DESTINASI: satu kueri ke Wikidata Query Service untuk semua item berkoordinat di
kotak Bali (dipecah menjadi beberapa petak), lalu dicocokkan lokal berdasarkan (a) kemiripan nama
(n-gram karakter) dan (b) jarak koordinat, serta (c) kesesuaian jenis item (bukan desa/kecamatan/hotel).
"""
import argparse
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDFS

from semantic_utils import ACTIVITIES, EX, EXD, aliases, kab_local, kec_local, norm, region_short

WDQS = "https://query.wikidata.org/sparql"
WDAPI = "https://www.wikidata.org/w/api.php"
WD = "http://www.wikidata.org/entity/"
DBR = "http://dbpedia.org/resource/"

# Ambang keputusan (dapat diubah lewat argumen)
AUTO_SCORE, AUTO_KM = 0.85, 2.0          # otomatis diterima: nama sangat mirip DAN sangat dekat
REVIEW_SCORE, REVIEW_KM = 0.60, 5.0      # perlu diperiksa manusia
GOOD = ("beach", "waterfall", "mountain", "volcano", "hill", "lake", "forest", "park", "reserve", "attraction",
        "spring", "cave", "bay", "cape", "island", "river", "viewpoint", "terrace", "garden", "sanctuary",
        "coast", "cliff", "reef", "lagoon", "peninsula", "protected area", "landform", "nature", "caldera", "dam")
BAD = ("village", "district", "regency", "city", "municipality", "administrative", "province", "hotel", "resort",
       "restaurant", "airport", "school", "mosque", "church", "hospital", "bank", "company", "hamlet",
       "settlement", "locality", "town", "street", "road")
ADMIN = ("regency", "district", "city", "municipality", "administrative", "province", "kabupaten", "kecamatan",
         "subdistrict", "regional")
ADMIN_WORDS = re.compile(r"\b(kabupaten|kota|kecamatan|regency|city|district|subdistrict|province|provinsi)\b")

ACTIVITY_SEARCH = {  # kata kunci pencarian (bahasa Inggris) -> hasil hanya KANDIDAT, wajib kurasi manual
    "Trekking": ["hiking"], "BirdWatching": ["birdwatching"], "Snorkeling": ["snorkeling"],
    "Diving": ["scuba diving"], "HotSpringBathing": ["hot spring bathing"], "DolphinWatching": ["dolphin watching"],
    "Camping": ["camping"], "Rafting": ["rafting"], "ATVRide": ["all-terrain vehicle"], "JeepTour": ["jeep tour"],
    "Swing": ["swing"], "Cycling": ["cycling"], "Sightseeing": ["sightseeing"], "Farmstay": ["farm stay"],
    "CulturalPerformance": ["performing arts"], "TempleVisit": ["temple visit"],
}


# ------------------------------------------------------------------ HTTP
def http_json(url, params, ua, retries=3, pause=1.0):
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": ua, "Accept": "application/json"})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            time.sleep(pause)                                  # sopan terhadap server publik
            return data
        except Exception as exc:                               # noqa: BLE001
            if i == retries - 1:
                raise
            print(f"   [retry {i + 1}] {exc.__class__.__name__}: {exc}", file=sys.stderr)
            time.sleep(8 * (i + 1))


def wdqs_box(w, s, e, n, ua):
    q = f"""
SELECT ?item ?itemLabel ?coord (GROUP_CONCAT(DISTINCT ?cl; separator="|") AS ?classes) (SAMPLE(?article) AS ?wp)
WHERE {{
  SERVICE wikibase:box {{
    ?item wdt:P625 ?coord .
    bd:serviceParam wikibase:cornerSouthWest "Point({w} {s})"^^geo:wktLiteral .
    bd:serviceParam wikibase:cornerNorthEast "Point({e} {n})"^^geo:wktLiteral .
  }}
  OPTIONAL {{ ?item wdt:P31 ?c . ?c rdfs:label ?cl . FILTER(LANG(?cl) = "en") }}
  OPTIONAL {{ ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,id,mul" . }}
}}
GROUP BY ?item ?itemLabel ?coord"""
    data = http_json(WDQS, {"query": q, "format": "json"}, ua)
    rows = []
    for b in data["results"]["bindings"]:
        m = re.match(r"Point\(([-\d.eE]+) ([-\d.eE]+)\)", b["coord"]["value"])
        if not m:
            continue
        rows.append(dict(qid=b["item"]["value"].rsplit("/", 1)[-1], label=b.get("itemLabel", {}).get("value", ""),
                         lon=float(m.group(1)), lat=float(m.group(2)),
                         classes=[c for c in b.get("classes", {}).get("value", "").split("|") if c],
                         wp=b.get("wp", {}).get("value", "")))
    return rows


def wb_search(term, ua, limit=3):
    d = http_json(WDAPI, {"action": "wbsearchentities", "search": term, "language": "en", "format": "json",
                          "limit": limit, "type": "item"}, ua)
    return [x["id"] for x in d.get("search", [])]


def wb_entities(qids, ua):
    out = {}
    for i in range(0, len(qids), 40):
        d = http_json(WDAPI, {"action": "wbgetentities", "ids": "|".join(qids[i:i + 40]), "format": "json",
                              "props": "labels|descriptions|sitelinks", "languages": "en", "sitefilter": "enwiki"}, ua)
        for q, e in d.get("entities", {}).items():
            title = e.get("sitelinks", {}).get("enwiki", {}).get("title", "")
            out[q] = dict(label=e.get("labels", {}).get("en", {}).get("value", ""),
                          desc=e.get("descriptions", {}).get("en", {}).get("value", ""),
                          dbr=DBR + urllib.parse.quote(title.replace(" ", "_"), safe="_(),'!*:@$~-.") if title else "")
    return out


# ------------------------------------------------------------------ pencocokan
_cache = {}


def ngram_vec(s):
    if s not in _cache:
        t = f" {s} "
        _cache[s] = Counter(t[i:i + n] for n in (3, 4) for i in range(len(t) - n + 1))
    return _cache[s]


def ngram_cos(a, b):
    if not a or not b:
        return 0.0
    va, vb = ngram_vec(a), ngram_vec(b)
    dot = sum(c * vb.get(g, 0) for g, c in va.items())
    return dot / (math.sqrt(sum(c * c for c in va.values())) * math.sqrt(sum(c * c for c in vb.values())))


def haversine_km(lat, lon, lats, lons):
    p1, p2 = math.radians(lat), np.radians(lats)
    dphi, dl = p2 - p1, np.radians(lons) - math.radians(lon)
    a = np.sin(dphi / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def class_ok(classes, words_good, words_bad):
    """True = cocok, False = jelas tidak cocok, None = tidak diketahui."""
    if not classes:
        return None
    low = " | ".join(classes).lower()
    if any(w in low for w in words_good):
        return True
    return False if any(w in low for w in words_bad) else None


def strip_admin(text):
    return ADMIN_WORDS.sub(" ", norm(text)).strip()


def dbr_from_wp(url):
    return DBR + url.split("/wiki/", 1)[1] if "/wiki/" in url else ""


def match_destinations(df, items, region_norms, auto_score, auto_km, review_score, review_km):
    lats, lons = np.array([i["lat"] for i in items]), np.array([i["lon"] for i in items])
    labels = [norm(i["label"]) for i in items]
    rows = []
    for r in df.itertuples():
        swap, core = aliases(r.nama_bersih, region_norms)
        variants = [(norm(r.nama_bersih), 1.0)] + [(s, 1.0) for s in swap] + [(c, 0.9) for c in core]
        dist = haversine_km(float(r.latitude), float(r.longitude), lats, lons)
        cands = []
        for i in np.where(dist <= review_km)[0]:
            it = items[i]
            sc = max(w * (1.0 if v == labels[i] else ngram_cos(v, labels[i])) for v, w in variants)
            ok = class_ok(it["classes"], GOOD, BAD)
            if ok is False or sc < review_score:
                continue
            cands.append((sc, -float(dist[i]), i, ok))
        cands.sort(reverse=True)
        for rank, (sc, nd, i, ok) in enumerate(cands[:2], 1):
            it, d = items[i], -nd
            auto = rank == 1 and sc >= auto_score and d <= auto_km and ok is True
            rows.append(dict(kind="DESTINATION", local_id=r.uri_id, local_name=r.nama_bersih, rank=rank,
                             wd_qid=it["qid"], wd_label=it["label"], wd_classes="; ".join(it["classes"][:3]),
                             dist_km=round(d, 2), name_score=round(sc, 3), dbpedia=dbr_from_wp(it["wp"]),
                             decision="auto" if auto else "review", approve="", note=""))
    out = pd.DataFrame(rows)
    if len(out):                                              # satu QID hanya boleh untuk satu entitas lokal
        best = out[out["rank"] == 1].sort_values("name_score", ascending=False).drop_duplicates("wd_qid")
        lost = out[(out["rank"] == 1) & ~out.index.isin(best.index)].index
        out.loc[lost, ["decision", "note"]] = ["review", "QID dipakai entitas lain dengan skor lebih tinggi"]
    return out


def match_regions(df, items, review_km_kab=30.0, review_km_kec=15.0, review_km_prov=90.0):
    rows = []
    admin_items = [i for i in items if class_ok(i["classes"], ADMIN, ()) is True]
    if not admin_items:
        return pd.DataFrame(rows)
    lats, lons = np.array([i["lat"] for i in admin_items]), np.array([i["lon"] for i in admin_items])
    groups = [("Provinsi_Bali", "Bali", df, review_km_prov)]
    for k, g in df.groupby(df.kabupaten_kota):
        groups.append((kab_local(k), region_short(k), g, review_km_kab))
    for _, g in df.groupby(df.uri_id.str[2:6]):
        groups.append((kec_local(g.uri_id.iloc[0]), g.kecamatan.iloc[0], g, review_km_kec))
    for local_id, name, g, km in groups:
        clat, clon = g.latitude.astype(float).mean(), g.longitude.astype(float).mean()
        dist = haversine_km(clat, clon, lats, lons)
        cands = []
        for i in np.where(dist <= km)[0]:
            it = admin_items[i]
            sc = ngram_cos(strip_admin(name), strip_admin(it["label"]))
            if sc >= 0.8:
                cands.append((sc, -float(dist[i]), i))
        cands.sort(reverse=True)
        for rank, (sc, nd, i) in enumerate(cands[:2], 1):
            it = admin_items[i]
            rows.append(dict(kind="REGION", local_id=local_id, local_name=name, rank=rank, wd_qid=it["qid"],
                             wd_label=it["label"], wd_classes="; ".join(it["classes"][:3]), dist_km=round(-nd, 2),
                             name_score=round(sc, 3), dbpedia=dbr_from_wp(it["wp"]), decision="review",
                             approve="", note="wilayah: wajib diperiksa manual (nama kembar kecamatan/desa)"))
    return pd.DataFrame(rows)


def activity_candidates(ua):
    rows, found = [], {}
    for act in ACTIVITIES:
        qids = []
        for term in ACTIVITY_SEARCH.get(act, [act]):
            qids += [q for q in wb_search(term, ua) if q not in qids]
        found[act] = qids[:3]
    ents = wb_entities(sorted({q for v in found.values() for q in v}), ua)
    for act, qids in found.items():
        for rank, q in enumerate(qids, 1):
            e = ents.get(q, {})
            rows.append(dict(kind="ACTIVITY", local_id=act, local_name=act, rank=rank, wd_qid=q,
                             wd_label=e.get("label", ""), wd_classes=e.get("desc", ""), dist_km="", name_score="",
                             dbpedia=e.get("dbr", ""), decision="review", approve="",
                             note="kandidat hasil pencarian kata kunci; pilih SATU yang maknanya tepat"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ perintah
def load_local(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")
    return df[df.coord_valid.astype(str).str.lower().isin(["true", "1"])].reset_index(drop=True)


def cmd_candidates(a):
    df = load_local(a.csv)
    ua = f"EcoTourismBali-Capstone/1.0 ({a.contact}) python-urllib"
    cache = Path(a.cache)
    if cache.exists():
        items = json.loads(cache.read_text(encoding="utf-8"))
        print(f"[INFO] memakai cache Wikidata: {len(items)} item ({cache})")
    else:
        lat0, lat1 = df.latitude.astype(float).min() - 0.05, df.latitude.astype(float).max() + 0.05
        lon0, lon1 = df.longitude.astype(float).min() - 0.05, df.longitude.astype(float).max() + 0.05
        seen, items = set(), []
        for ix in range(a.tiles_x):
            for iy in range(a.tiles_y):
                w, e = lon0 + (lon1 - lon0) * ix / a.tiles_x, lon0 + (lon1 - lon0) * (ix + 1) / a.tiles_x
                s, n = lat0 + (lat1 - lat0) * iy / a.tiles_y, lat0 + (lat1 - lat0) * (iy + 1) / a.tiles_y
                print(f"[WDQS] petak {ix + 1},{iy + 1} ...", flush=True)
                for it in wdqs_box(round(w, 4), round(s, 4), round(e, 4), round(n, 4), ua):
                    if it["qid"] not in seen:
                        seen.add(it["qid"])
                        items.append(it)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        print(f"[INFO] {len(items)} item Wikidata berkoordinat di kotak Bali (disimpan ke {cache})")

    region_norms = {norm(region_short(x)) for x in df.kabupaten_kota} | {norm(x) for x in df.kecamatan}
    parts = [match_destinations(df, items, region_norms, a.auto_score, a.auto_km, a.review_score, a.review_km),
             match_regions(df, items)]
    if not a.skip_concepts:
        parts.append(activity_candidates(ua))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"\n[OK] {a.out}: {len(out)} baris kandidat")
    print(out.groupby(["kind", "decision"]).size().unstack(fill_value=0).to_string())
    d = out[(out.kind == "DESTINATION") & (out["rank"] == 1)]
    print(f"\nDestinasi bertaut (rank 1): {len(d)} dari {len(df)} ({len(d) / len(df):.1%}); "
          f"auto={int((d.decision == 'auto').sum())}, review={int((d.decision == 'review').sum())}")
    print("LANGKAH BERIKUTNYA: buka CSV, isi kolom `approve` (y/n) lalu jalankan `build`.")


def cmd_build(a):
    df = pd.read_csv(a.candidates, encoding="utf-8-sig").fillna("")
    yes = df.approve.astype(str).str.strip().str.lower().isin(["y", "yes", "1", "ya"])
    no = df.approve.astype(str).str.strip().str.lower().isin(["n", "no", "0", "tidak"])
    ok = yes | ((df.decision == "auto") & ~no & (not a.approved_only))
    sel = df[ok]
    dup = sel.groupby("local_id").size()
    if (dup > 1).any():
        sys.exit("ERROR: lebih dari satu tautan disetujui untuk: " + ", ".join(dup[dup > 1].index[:10]) +
                 "\nSisakan SATU baris per local_id (aktivitas sering memuat beberapa kandidat).")
    g = Graph()
    g.bind("ex", EX)
    g.bind("exd", EXD)
    g.bind("owl", OWL)
    n_wd = n_db = 0
    for r in sel.itertuples():
        s = URIRef((EX if r.kind == "ACTIVITY" else EXD)[r.local_id])
        g.add((s, OWL.sameAs, URIRef(WD + str(r.wd_qid))))
        n_wd += 1
        if r.dbpedia:
            g.add((s, OWL.sameAs, URIRef(r.dbpedia)))
            n_db += 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    g.serialize(destination=a.out, format="turtle")
    print(f"[OK] {a.out}: {len(g)} triples owl:sameAs ({n_wd} ke Wikidata, {n_db} ke DBpedia)")
    print(sel.groupby("kind").size().to_string())
    print(f"Ditolak manual (approve=n): {int(no.sum())} | belum diputuskan (review kosong): "
          f"{int((~yes & ~no & (df.decision == 'review')).sum())}")


def cmd_check_seealso(a):
    g = Graph()
    g.parse(a.tbox, format="turtle")
    pairs = sorted({(str(s).rsplit("#", 1)[-1], str(o).rsplit("/", 1)[-1]) for s, o in g.subject_objects(RDFS.seeAlso)
                    if str(o).startswith(WD)})
    ua = f"EcoTourismBali-Capstone/1.0 ({a.contact}) python-urllib"
    ents = wb_entities(sorted({q for _, q in pairs}), ua)
    print(f"{'Kelas T-Box':20} {'QID':10} {'Label Wikidata':28} Deskripsi")
    for cls, q in pairs:
        e = ents.get(q, {})
        print(f"{cls:20} {q:10} {e.get('label', '(tidak ada)'):28} {e.get('desc', '')}")
    print("\nPeriksa: apakah label cocok dengan kelas? Jika tidak, perbaiki rdfs:seeAlso di ontology_tbox.ttl.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--csv", default="data/bali_eco_filtered.csv")
    c.add_argument("--out", default="data/sameas_candidates.csv")
    c.add_argument("--cache", default="data/wikidata_bali_cache.json")
    c.add_argument("--contact", required=True, help="email/URL kontak untuk User-Agent (kebijakan Wikimedia)")
    c.add_argument("--tiles-x", type=int, default=3)
    c.add_argument("--tiles-y", type=int, default=2)
    c.add_argument("--auto-score", type=float, default=AUTO_SCORE)
    c.add_argument("--auto-km", type=float, default=AUTO_KM)
    c.add_argument("--review-score", type=float, default=REVIEW_SCORE)
    c.add_argument("--review-km", type=float, default=REVIEW_KM)
    c.add_argument("--skip-concepts", action="store_true", help="lewati pencarian aktivitas (tanpa API)")
    b = sub.add_parser("build")
    b.add_argument("--candidates", default="data/sameas_candidates.csv")
    b.add_argument("--out", default="data/links_sameas.ttl")
    b.add_argument("--approved-only", action="store_true", help="hanya baris approve=y (abaikan 'auto')")
    s = sub.add_parser("check-seealso")
    s.add_argument("--tbox", default="ontology/ontology_tbox.ttl")
    s.add_argument("--contact", required=True)
    a = ap.parse_args()
    {"candidates": cmd_candidates, "build": cmd_build, "check-seealso": cmd_check_seealso}[a.cmd](a)


if __name__ == "__main__":
    main()
