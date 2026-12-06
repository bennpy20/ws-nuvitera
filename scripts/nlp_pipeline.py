# nlp_pipeline.py - teks mentah -> triples RDF bersih [Tahap 2: NER + Entity Resolution + Relation Extraction]

# Tiga mode:
#   1) Korpus  : python nlp_pipeline.py --corpus corpus/ --csv ../data/bali_eco_filtered.csv \
#                    --tbox ../ontology/ontology_tbox.ttl --structured data_abox_structured.ttl --out data_abox.ttl
#   2) Demo    : python nlp_pipeline.py --text "Tegallalang Rice Terrace menawarkan ayunan dan ATV." ...
#   3) Uji sinonim (bukti Cosine Similarity SBERT vs baseline) : python nlp_pipeline.py --synonym-test ...

# Alur: NER (spaCy Transformer + EntityRuler dari T-Box/A-Box)  ->  Entity Resolution (SBERT + Cosine)
#       ->  Relation Extraction (offersActivity; skor SBERT terhadap kalimat prototipe)  ->  rdflib (Turtle).
# Jalur cadangan (tanpa spaCy / SBERT) tetap berjalan agar skrip dapat dicoba kapan saja.
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph, URIRef

from semantic_utils import (EX, Embedder, Resolver, build_kb, decide, default_thresholds, load_lexicon, norm,
                            pick, region_short)

NER_LABELS = ("DESTINATION", "ACTIVITY", "REGION")
GENERIC_LABELS = {"GPE", "LOC", "FAC", "ORG"}                    # label NER umum spaCy yang dicoba di-resolve
GENERIC_NAMES = {"bali", "pulau bali", "indonesia", "jawa", "java", "asia", "banjir"}
PRIORITY = {"DESTINATION": 0, "ACTIVITY": 1, "REGION": 2}
TRIGGERS = re.compile(r"\b(menawarkan|menyediakan|tersedia|terdapat|bisa|dapat|mencoba|offers?|offering|provides?|"
                        r"available|enjoy|try|includes?|paket|package|tours?)\b", re.I)
NEGATIONS = re.compile(r"\b(tidak ada|tidak tersedia|dilarang|larangan|tanpa|banned|prohibited|forbidden|without)\b", re.I)
PROTOTYPES = ["Destinasi wisata ini menawarkan aktivitas yang bisa dilakukan wisatawan.",
                "Visitors can enjoy activities at this tourist destination.",
                "The destination offers tours and activities for tourists.",
                "Paket wisata mencakup aktivitas di lokasi tersebut."]
CAPS = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")

SYNONYM_GOLD = [   # (variasi tulisan, label kanonik, jenis) - bukti perbandingan skor Cosine Similarity
    # A. Ada di search_terms T-Box (cek kecocokan dasar)
    ("ayunan", "Swing", "ACTIVITY"), ("quad bike", "ATVRide", "ACTIVITY"), ("jip", "JeepTour", "ACTIVITY"),
    ("lumba lumba", "DolphinWatching", "ACTIVITY"), ("mendaki", "Trekking", "ACTIVITY"),
    ("berkemah", "Camping", "ACTIVITY"), ("arung jeram", "Rafting", "ACTIVITY"),
    # B. Tidak ada di search_terms (salah ketik / frasa lain) -> di sinilah SBERT diuji
    ("swing ride", "Swing", "ACTIVITY"), ("jeep safari", "JeepTour", "ACTIVITY"), ("motor quad", "ATVRide", "ACTIVITY"),
    ("treking", "Trekking", "ACTIVITY"), ("snorkling", "Snorkeling", "ACTIVITY"), ("scuba", "Diving", "ACTIVITY"),
    ("river rafting", "Rafting", "ACTIVITY"), ("camp site", "Camping", "ACTIVITY"),
    ("melihat lumba lumba di laut", "DolphinWatching", "ACTIVITY"),
    # C. Destinasi: variasi bahasa/ejaan
    ("Pandawa Beach", "Pantai Pandawa", "DESTINATION"), ("Kuta Beach", "Pantai Kuta", "DESTINATION"),
    ("Air Terjun Tegenungan", "Tegenungan Waterfall", "DESTINATION"),
    ("Tegalalang Rice Terraces", "Tegallalang Rice Terrace", "DESTINATION"),
    ("Sawah Terasering Tegallalang", "Tegallalang Rice Terrace", "DESTINATION"),
    ("Tegenungan Falls", "Tegenungan Waterfall", "DESTINATION"),
    ("Monkey Forest Ubud", "Mandala Suci Wenara Wana", "DESTINATION"),
]


# ------------------------------------------------------------------ NER
def split_sentences(paragraph):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", paragraph.strip()) if s.strip()]


class GazetteerNER:
    """Cadangan tanpa spaCy: gazetteer (regex terpanjang-dulu) + heuristik urutan kata berhuruf kapital."""
    name = "gazetteer+heuristik"

    def __init__(self, entries):
        forms = {}
        entries = [e for e in entries if e.get("atype") != "core"] # alias 'core' hanya untuk ER
        for e in sorted(entries, key=lambda e: PRIORITY.get(e["kind"], 9)):
            if e["kind"] in NER_LABELS and len(norm(e["form"])) >= 3:
                forms.setdefault(norm(e["form"]), e["kind"])
        self.kind = forms
        raw = {re.escape(e["form"]) for e in entries if e["kind"] in NER_LABELS and len(norm(e["form"])) >= 3}
        self.rx = re.compile(r"(?<!\w)(?:%s)(?!\w)" % "|".join(sorted(raw, key=len, reverse=True)), re.I)

    def run(self, text):
        out = []
        for para in re.split(r"\n+", text):
            for sent in split_sentences(para):
                ms, taken = [], []
                for m in self.rx.finditer(sent):
                    ms.append(dict(text=m.group(), label=self.kind.get(norm(m.group()), "DESTINATION"),
                                    start=m.start(), end=m.end(), source="gazetteer"))
                    taken.append((m.start(), m.end()))
                for m in CAPS.finditer(sent):
                    if not any(m.start() < e and m.end() > s for s, e in taken):
                        ms.append(dict(text=m.group(), label="CANDIDATE", start=m.start(), end=m.end(),
                                        source="heuristik"))
                out.append(dict(text=sent, mentions=sorted(ms, key=lambda x: x["start"])))
        return out


class SpacyNER:
    # spaCy Transformer (en_core_web_trf) + EntityRuler berisi gazetteer dari T-Box/A-Box

    def __init__(self, entries, model="en_core_web_trf"):
        import spacy
        try:
            nlp = spacy.load(model)
            self.name = f"spaCy:{model}+EntityRuler"
        except OSError:
            try:
                nlp = spacy.load("en_core_web_sm")
                self.name = "spaCy:en_core_web_sm+EntityRuler"
            except OSError:
                nlp = spacy.blank("en")
                nlp.add_pipe("sentencizer")
                self.name = "spaCy:blank+EntityRuler"
        ruler = nlp.add_pipe("entity_ruler", before="ner" if "ner" in nlp.pipe_names else None,
                                config={"phrase_matcher_attr": "LOWER", "overwrite_ents": True})
        seen, patterns = set(), []
        for e in (e for e in entries if e.get("atype") != "core"):          # alias 'core' hanya untuk ER
            if e["kind"] in NER_LABELS and len(norm(e["form"])) >= 3 and (e["form"], e["kind"]) not in seen:
                seen.add((e["form"], e["kind"]))
                patterns.append({"label": e["kind"], "pattern": e["form"]})
        ruler.add_patterns(patterns)
        self.nlp = nlp

    def run(self, text):
        out = []
        for para in re.split(r"\n+", text):
            doc = self.nlp(para.strip())
            for sent in doc.sents:
                ms = []
                for ent in sent.ents:
                    base = dict(text=ent.text, start=ent.start_char - sent.start_char,
                                end=ent.end_char - sent.start_char)
                    if ent.label_ in NER_LABELS:
                        ms.append({**base, "label": ent.label_, "source": "EntityRuler"})
                    elif ent.label_ in GENERIC_LABELS:
                        ms.append({**base, "label": "CANDIDATE", "source": f"transformer:{ent.label_}"})
                out.append(dict(text=sent.text.strip(), mentions=ms))
        return out


def make_ner(entries, mode):
    if mode in ("auto", "spacy"):
        try:
            return SpacyNER(entries)
        except ImportError:
            if mode == "spacy":
                raise
            print("[WARN] spaCy tidak terpasang -> memakai gazetteer+heuristik.", file=sys.stderr)
    return GazetteerNER(entries)


# ------------------------------------------------------------------ pipeline
def region_key(text):
    return norm(region_short(text))


def process(doc_id, text, ner, resolver, emb, protos, acc, rev, rel_thr):
    ner_rows, er_rows, re_rows, triples = [], [], [], []
    sents = ner.run(text)
    reg = [{region_key(m["text"]) for m in s["mentions"] if m["label"] == "REGION"} for s in sents]

    for si, s in enumerate(sents):
        ctx = set().union(*reg[max(0, si - 1): si + 2])            # konteks wilayah: kalimat ini +-1
        resolved = []
        for m in s["mentions"]:
            ner_rows.append(dict(doc=doc_id, sent=si, mention=m["text"], label=m["label"], source=m["source"]))
            if m["label"] == "CANDIDATE" and norm(m["text"]) in GENERIC_NAMES:
                er_rows.append(dict(doc=doc_id, sent=si, mention=m["text"], ner_label=m["label"],
                decision="skip", note="nama terlalu umum"))
                continue
            kinds = {"DESTINATION", "REGION"} if m["label"] == "CANDIDATE" else {m["label"]}
            cands = resolver.resolve(m["text"], kinds=kinds)
            if not cands:
                continue
            best, note = pick(cands, ctx)
            dec = decide(best["score"], acc, rev)
            uniq = []
            for c in cands:
                if c["label"] not in [u["label"] for u in uniq]:
                    uniq.append(c)
            row = dict(doc=doc_id, sent=si, mention=m["text"], ner_label=m["label"], resolved_kind=best["kind"],
                        top1=best["label"], uri=best["uri"], score=round(best["score"], 3), decision=dec, note=note)
            for k in (1, 2):
                row[f"top{k + 1}"] = uniq[k]["label"] if len(uniq) > k else ""
                row[f"score{k + 1}"] = round(uniq[k]["score"], 3) if len(uniq) > k else ""
            er_rows.append(row)
            if dec == "accept":
                resolved.append({**best, "start": m["start"]})

        dests = [r for r in resolved if r["kind"] == "DESTINATION"]
        acts = [r for r in resolved if r["kind"] == "ACTIVITY"]
        if dests and acts:
            if emb.backend == "sbert":
                score, thr = float(np.max(protos @ emb.encode([s["text"]])[0])), rel_thr
            else:
                score, thr = (1.0 if TRIGGERS.search(s["text"]) else 0.0), 0.5
            negated = bool(NEGATIONS.search(s["text"]))
            for a in acts:
                d = min(dests, key=lambda x: abs(x["start"] - a["start"]))
                dec = "negated" if negated else ("accept" if score >= thr else "reject")
                re_rows.append(dict(doc=doc_id, sent=si, subject=d["label"], predicate="offersActivity",
                                    object=a["label"], score=round(score, 3), decision=dec, text=s["text"]))
                if dec == "accept":
                    triples.append((d["uri"], a["uri"]))
    return ner_rows, er_rows, re_rows, triples


def synonym_test(resolver):
    base = Embedder("char")
    dest_resolver = Resolver(base, resolver.entries) # baseline char-ngram pada basis entitas yang sama
    rows = []
    for variant, expected, kind in SYNONYM_GOLD:
        r1 = resolver.resolve(variant, kinds={kind}, top=3)
        r0 = dest_resolver.resolve(variant, kinds={kind}, top=3)
        rows.append(dict(variasi=variant, jenis=kind[:4], diharapkan=expected, prediksi=r1[0]["label"] if r1 else "",
                            skor=round(r1[0]["score"], 3) if r1 else 0.0, benar=bool(r1 and r1[0]["label"] == expected),
                            baseline_pred=r0[0]["label"] if r0 else "", baseline_skor=round(r0[0]["score"], 3) if r0 else 0.0,
                            baseline_benar=bool(r0 and r0[0]["label"] == expected)))
    t = pd.DataFrame(rows)
    sweep = []
    for thr in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
        a = t[t.skor >= thr]
        sweep.append(dict(threshold=thr, diterima=len(a), presisi=round(a.benar.mean(), 2) if len(a) else None,
                            recall=round(a.benar.sum() / len(t), 2)))
    return t, pd.DataFrame(sweep)


def write_graph(triples, structured, out):
    g = Graph()
    if structured:
        g.parse(structured, format="turtle")
    g.bind("ex", EX)
    for d, a in sorted(set(triples)):
        g.add((URIRef(d), EX.offersActivity, URIRef(a)))
    g.serialize(destination=out, format="turtle")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../data/bali_eco_filtered.csv")
    ap.add_argument("--tbox", default="../ontology/ontology_tbox.ttl")
    ap.add_argument("--corpus", help="folder berisi berkas .txt (nama berkas = kode dokumen, mis. K05.txt)")
    ap.add_argument("--text", help="satu paragraf untuk demo")
    ap.add_argument("--synonym-test", action="store_true")
    ap.add_argument("--aliases", help="CSV alias kurasi tim (kolom: alias,uri_id)")
    ap.add_argument("--structured", help="data_abox_structured.ttl untuk digabung")
    ap.add_argument("--out", default="../data/data_abox.ttl")
    ap.add_argument("--ner", default="auto", choices=["auto", "spacy", "gazetteer"])
    ap.add_argument("--backend", default="auto", choices=["auto", "sbert", "char"])
    ap.add_argument("--accept", type=float)
    ap.add_argument("--review", type=float)
    ap.add_argument("--rel-threshold", type=float, default=0.50)
    ap.add_argument("--log-dir", default="../logs")
    a = ap.parse_args()

    df = pd.read_csv(a.csv, encoding="utf-8-sig").fillna("")
    df = df[df.coord_valid.astype(str).str.lower().isin(["true", "1"])].reset_index(drop=True)
    terms, labels = load_lexicon(a.tbox)
    emb = Embedder(a.backend)
    acc0, rev0 = default_thresholds(emb.backend)
    acc, rev = a.accept or acc0, a.review or rev0
    curated = {}
    if a.aliases and Path(a.aliases).exists():
        curated = dict(pd.read_csv(a.aliases, encoding="utf-8-sig").fillna("")[["alias", "uri_id"]].values)
    entries = build_kb(df, terms, labels, curated=curated)
    resolver = Resolver(emb, entries)
    protos = emb.encode(PROTOTYPES)
    print(f"[INFO] embedding={emb.backend} | thresholds accept={acc} review={rev} | entri KB={len(entries)}")

    Path(a.log_dir).mkdir(exist_ok=True)
    if a.synonym_test:
        t, sweep = synonym_test(resolver)
        print(t.to_string(index=False))
        print(f"\nAkurasi top-1: {emb.backend}={t.benar.mean():.2f} | baseline char-ngram={t.baseline_benar.mean():.2f}")
        print("\nSapuan threshold:\n" + sweep.to_string(index=False))
        t.to_csv(Path(a.log_dir) / "synonym_test.csv", index=False)
        return

    texts = {}
    if a.text:
        texts["demo"] = a.text
    if a.corpus:
        for f in sorted(Path(a.corpus).glob("*.txt")):
            body = "\n".join(l for l in f.read_text(encoding="utf-8").splitlines() if not l.startswith("#"))
            texts[f.stem] = body
    if not texts:
        sys.exit("Beri --text, --corpus, atau --synonym-test.")

    ner = make_ner(entries, a.ner)
    print(f"[INFO] NER={ner.name}")
    N, E, R, T = [], [], [], []
    for doc_id, text in texts.items():
        n, e, r, t = process(doc_id, text, ner, resolver, emb, protos, acc, rev, a.rel_threshold)
        N += n; E += e; R += r; T += t
    ner_df, er_df, re_df = pd.DataFrame(N), pd.DataFrame(E), pd.DataFrame(R)
    for name, d in (("ner_log", ner_df), ("er_log", er_df), ("re_log", re_df)):
        d.to_csv(Path(a.log_dir) / f"{name}.csv", index=False)

    if a.text and not a.corpus:
        for title, d in (("ENTITAS (NER)", ner_df), ("ENTITY RESOLUTION (Cosine Similarity)", er_df),
                            ("RELATION EXTRACTION", re_df.drop(columns=["text"], errors="ignore"))):
            print(f"\n== {title} ==")
            print(d.drop(columns=["doc", "sent"], errors="ignore").to_string(index=False) if len(d) else "(kosong)")
    g = write_graph(T, a.structured, a.out)
    print(f"\n== TRIPLES BARU DARI TEKS ({len(set(T))}) ==")
    for d, ac in sorted(set(T)):
        print(f"<{d}>  ex:offersActivity  <{ac}> .")
    print(f"\n[OK] {a.out}: {len(g)} triples | log di {a.log_dir}/")


if __name__ == "__main__":
    main()


