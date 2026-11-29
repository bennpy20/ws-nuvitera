# semantic_utils.py - utilitas bersama Tahap 2 (Capstone Web Semantik, Topik 9: Eco-Tourism Bali)

# Isi:
#   - namespace ontologi, daftar kelas/aktivitas T-Box
#   - load_lexicon : baca ex:search_terms + rdfs:label dari ontology_tbox.ttl (lewat rdflib)
#   - build_kb     : bangun "basis entitas" (destinasi, aktivitas, wilayah, kelas) dari CSV + T-Box
#   - Embedder     : SBERT (jalur utama) atau char-ngram (cadangan bila SBERT belum terpasang)
#   - Resolver     : Entity Resolution berbasis Cosine Similarity

import re
import sys
import unicodedata
import zlib
from collections import defaultdict

import numpy as np
from rdflib import Graph, Namespace
from rdflib.namespace import RDFS

EX_NS = "http://ecotourism-bali.example.org/ontology#"
EXD_NS = "http://ecotourism-bali.example.org/resource/"
EX = Namespace(EX_NS)
EXD = Namespace(EXD_NS)

SBERT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2" # multibahasa (ID + EN); cek nama model di dokumentasi

DEST_CLASSES = ["Beach", "Waterfall", "MountainAndHill", "Lake", "ForestAndMangrove", "HotSpring",
                "RiceTerrace", "Temple", "Museum", "PalaceAndHeritage", "TraditionalVillage",
                "Monument", "AdventureSite", "RecreationalPark"]
NATURAL_LEAVES = {"Beach", "Waterfall", "MountainAndHill", "Lake", "ForestAndMangrove", "HotSpring", "RiceTerrace"}
ACTIVITIES = ["Trekking", "BirdWatching", "Snorkeling", "Diving", "HotSpringBathing", "DolphinWatching",
                "Camping", "Rafting", "ATVRide", "JeepTour", "Swing", "Cycling", "Sightseeing",
                "Farmstay", "CulturalPerformance", "TempleVisit"]

# Pasangan istilah ID<->EN untuk membangkitkan alias nama destinasi (Pantai X <-> X Beach, dst.)
SWAP_PAIRS = [("pantai", "beach"), ("air terjun", "waterfall"), ("danau", "lake"), ("bukit", "hill"), ("gunung", "mount")]
GENERIC_PREFIX = ("pantai", "air terjun", "bukit", "gunung", "danau", "hutan", "taman")
GENERIC_SUFFIX = ("beach", "waterfall", "hill", "lake", "rice terraces", "rice terrace", "forest")


# --------------------------------------------------------------------------- teks
def norm(text):
    """Huruf kecil, tanpa aksen/tanda baca, spasi tunggal."""
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")


def term_in(norm_text, norm_term):
    return re.search(r"(?<![a-z0-9])" + re.escape(norm_term) + r"(?![a-z0-9])", norm_text) is not None


def region_short(name):
    return re.sub(r"^(kabupaten|kota)\s+", "", str(name).strip(), flags=re.I)


def kab_local(kabupaten_kota):
    s = region_short(kabupaten_kota)
    return ("Kota_" if str(kabupaten_kota).strip().lower().startswith("kota") else "Kab_") + slug(s)


def kec_local(uri_id):
    return "Kec_" + str(uri_id)[2:6]


# --------------------------------------------------------------------------- T-Box
def load_lexicon(tbox_path):
    """Kembalikan (terms, labels): dict nama-lokal -> daftar ex:search_terms / rdfs:label."""
    g = Graph()
    g.parse(tbox_path, format="turtle")
    terms, labels = defaultdict(list), defaultdict(list)
    for s, o in g.subject_objects(EX.search_terms):
        if str(s).startswith(EX_NS):
            terms[str(s)[len(EX_NS):]].append(str(o))
    for s, o in g.subject_objects(RDFS.label):
        if str(s).startswith(EX_NS):
            labels[str(s)[len(EX_NS):]].append(str(o))
    return terms, labels


# --------------------------------------------------------------------------- basis entitas
ALIAS_STOP = {"tengah", "atas", "bawah", "utara", "selatan", "timur", "barat", "indah", "putih", "hitam", "besar",
                "kecil", "baru", "lama", "suci", "agung", "wisata", "alam", "desa", "bali", "view", "point", "park"}


def aliases(name, region_norms):
    # Kembalikan (swap, core). swap = terjemahan ID<->EN (presisi tinggi, dipakai NER+ER);
    # core = inti nama tanpa kata generik (hanya dipakai ER, karena bisa berupa kata biasa)

    n, swap, core = norm(name), set(), set()
    for a, b in SWAP_PAIRS:
        if n.startswith(a + " "):
            swap.add(n[len(a) + 1:] + " " + b)
        if n.endswith(" " + b):
            swap.add(a + " " + n[:-len(b) - 1])
    for p in GENERIC_PREFIX:
        if n.startswith(p + " "):
            core.add(n[len(p) + 1:])
    for sfx in GENERIC_SUFFIX:
        if n.endswith(" " + sfx):
            core.add(n[:-len(sfx) - 1])
    ok = lambda x: len(x) >= 5 and x != n and x not in region_norms and x not in ALIAS_STOP   # noqa: E731
    return {x for x in swap if ok(x)}, {x for x in core if ok(x)}


def build_kb(df, terms, labels, kinds=("DESTINATION", "ACTIVITY", "REGION", "CLASS"), curated=None):
    # Entri: dict(uri, local, label, form, kind, atype, prior, kab, kec). Satu entri per bentuk tulisan
    # atype: base | swap | core | curated
    # curated = {alias: uri_id} dari aliases.csv (kurasi tim)
    E = []
    if "REGION" in kinds or "DESTINATION" in kinds:
        region_norms = {norm(region_short(x)) for x in df.kabupaten_kota} | {norm(x) for x in df.kecamatan}
    if "DESTINATION" in kinds:
        for r in df.itertuples():
            kab, kec = norm(region_short(r.kabupaten_kota)), norm(r.kecamatan)
            base = dict(uri=str(EXD[r.uri_id]), local=r.uri_id, label=r.nama_bersih, kind="DESTINATION",
                        prior=int(r.jumlah_rating), kab=kab, kec=kec)
            swap, core = aliases(r.nama_bersih, region_norms)
            E.append({**base, "form": r.nama_bersih, "atype": "base"})
            E += [{**base, "form": f, "atype": "swap"} for f in sorted(swap)]
            E += [{**base, "form": f, "atype": "core"} for f in sorted(core)]
            for al, uid in (curated or {}).items():
                if uid == r.uri_id:
                    E.append({**base, "form": al, "atype": "curated"})
    if "REGION" in kinds:
        seen = set()
        for r in df.itertuples():
            k = kab_local(r.kabupaten_kota)
            if k not in seen:
                seen.add(k)
                for form in {region_short(r.kabupaten_kota), r.kabupaten_kota}:
                    E.append(dict(uri=str(EXD[k]), local=k, label=r.kabupaten_kota, form=form, kind="REGION",
                                    prior=0, kab="", kec="", atype="base"))
            c = kec_local(r.uri_id)
            if c not in seen:
                seen.add(c)
                E.append(dict(uri=str(EXD[c]), local=c, label=r.kecamatan, form=r.kecamatan, kind="REGION",
                                prior=0, kab="", kec="", atype="base"))
    if "ACTIVITY" in kinds:
        for a in ACTIVITIES:
            forms = set(terms.get(a, []) + labels.get(a, []))
            forms |= {f + "s" for f in list(forms) if f.isascii() and " " not in f and not f.endswith("s")}
            for f in forms:
                E.append(dict(uri=str(EX[a]), local=a, label=a, form=f, kind="ACTIVITY", prior=0, kab="", kec="", atype="base"))
    if "CLASS" in kinds:
        for c in DEST_CLASSES:
            for f in set(terms.get(c, []) + labels.get(c, [])):
                E.append(dict(uri=str(EX[c]), local=c, label=c, form=f, kind="CLASS", prior=0, kab="", kec="", atype="base"))
    return E


# --------------------------------------------------------------------------- embedding & ER
class Embedder:
    """backend: 'auto' (SBERT jika ada), 'sbert', atau 'char' (char-ngram, cadangan/baseline)."""

    def __init__(self, backend="auto", model_name=SBERT_MODEL, dim=4096):
        self.backend, self.dim = None, dim
        if backend in ("auto", "sbert"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(model_name)
                self.backend = "sbert"
            except Exception as exc: # noqa: BLE001
                if backend == "sbert":
                    raise
                print(f"[WARN] SBERT tidak tersedia ({exc.__class__.__name__}); memakai char-ngram.", file=sys.stderr)
        if self.backend is None:
            self.backend = "char-ngram"

    def encode(self, texts):
        texts = [str(t) for t in texts]
        if self.backend == "sbert":
            return np.asarray(self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                                                show_progress_bar=False), dtype="float32")
        M = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            s = f" {norm(t)} "
            for n in (3, 4):
                for j in range(len(s) - n + 1):
                    M[i, zlib.crc32(s[j:j + n].encode()) % self.dim] += 1.0
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        return M / np.maximum(nrm, 1e-9)


def default_thresholds(backend):
    return (0.75, 0.55) if backend == "sbert" else (0.60, 0.45) # (accept, review) - kalibrasi dgn synonym-test


def decide(score, accept, review):
    return "accept" if score >= accept else ("review" if score >= review else "reject")


class Resolver:
    # Entity Resolution: mention -> kandidat URI kanonik berdasarkan Cosine Similarity

    def __init__(self, embedder, entries):
        self.emb, self.entries = embedder, entries
        self.matrix = embedder.encode([e["form"] for e in entries])
        self.exact = defaultdict(list)
        for i, e in enumerate(entries):
            self.exact[norm(e["form"])].append(i)

    def resolve(self, mention, kinds=None, top=10):
        n = norm(mention)
        if not n or not self.entries:
            return []
        sims = self.matrix @ self.emb.encode([mention])[0]
        for i in self.exact.get(n, []):
            sims[i] = 1.0 # kecocokan persis
        best = {}
        for i, s in enumerate(sims):
            e = self.entries[i]
            if kinds and e["kind"] not in kinds:
                continue
            if e["uri"] not in best or s > best[e["uri"]][0]:
                best[e["uri"]] = (float(s), i)
        out = []
        for uri, (s, i) in sorted(best.items(), key=lambda kv: -kv[1][0])[:top]:
            out.append({**self.entries[i], "score": s})
        return out


def pick(cands, context=None):
    # Pilih kandidat terbaik; nama kembar (skor sama) diselesaikan lewat konteks wilayah, lalu popularitas
    top = cands[0]
    tied = [c for c in cands if abs(c["score"] - top["score"]) < 1e-6 and c["kind"] == "DESTINATION"]
    if top["kind"] != "DESTINATION" or len(tied) <= 1:
        return top, ""
    if context:
        hit = [c for c in tied if c["kab"] in context or c["kec"] in context]
        if len(hit) == 1:
            return hit[0], "ambigu-konteks"
        tied = hit or tied
    return max(tied, key=lambda c: c["prior"]), "ambigu-popularitas"
