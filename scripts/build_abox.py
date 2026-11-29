# build_abox.py - CSV terstruktur -> A-Box RDF Turtle (rdflib)   [Tahap 2, bagian data terstruktur]

# Aturan pembentukan triples (selaras T-Box):
#   * hasCrowdLevel tidak ditulis (fungsional; diturunkan reasoner dari ratingCount lewat Rules 1-Rules 3)
#   * Tipe destinasi: subkelas hasil pencocokan search_terms (keyword), lalu SBERT untuk yang belum cocok
#     Semua destinasi hasil seleksi adalah wisata alam, jadi bila belum ada subkelas alam,
#     ditambahkan ex:NaturalDestination secara langsung (agar Q1 Tahap 4 punya kontras reasoning)
#   * rating 0 (belum dinilai) tidak ditulis
import argparse
from pathlib import Path

import pandas as pd
from rdflib import Graph, Literal
from rdflib.namespace import RDF, RDFS, XSD

from semantic_utils import (DEST_CLASSES, EX, EXD, NATURAL_LEAVES, Embedder, Resolver, build_kb,
                            default_thresholds, kab_local, kec_local, load_lexicon, norm, term_in)


def classify_destinations(df, terms, resolver, backend, threshold):
    """Kembalikan {uri_id: (daftar subkelas, metode, skor)}."""
    result = {}
    for r in df.itertuples():
        n = norm(r.nama_bersih)
        hits = [c for c in DEST_CLASSES if any(term_in(n, norm(t)) for t in terms.get(c, []))]
        if hits:
            result[r.uri_id] = (hits, "keyword", 1.0)
            continue
        if backend == "sbert": # similarity hanya bermakna dengan SBERT
            top = resolver.resolve(r.nama_bersih, kinds={"CLASS"})
            if top and top[0]["score"] >= threshold:
                result[r.uri_id] = ([top[0]["local"]], "sbert", top[0]["score"])
                continue
            result[r.uri_id] = ([], "none", top[0]["score"] if top else 0.0)
        else:
            result[r.uri_id] = ([], "none", 0.0)
    return result


def build_graph(df, classes):
    g = Graph()
    for p, ns in (("ex", EX), ("exd", EXD), ("rdfs", RDFS), ("xsd", XSD)):
        g.bind(p, ns)
    prov = EXD["Provinsi_Bali"]
    g.add((prov, RDF.type, EX.Province))
    g.add((prov, RDFS.label, Literal("Bali")))

    kabs, kecs = {}, {}
    for r in df.itertuples():
        kabs[kab_local(r.kabupaten_kota)] = r.kabupaten_kota
        kecs[kec_local(r.uri_id)] = (r.kecamatan, kab_local(r.kabupaten_kota))
    for k, name in kabs.items():
        g.add((EXD[k], RDF.type, EX.City if name.lower().startswith("kota") else EX.Regency))
        g.add((EXD[k], RDFS.label, Literal(name)))
        g.add((EXD[k], EX.kabupatenKotaOf, prov))
    for c, (name, k) in kecs.items():
        g.add((EXD[c], RDF.type, EX.Kecamatan))
        g.add((EXD[c], RDFS.label, Literal(name)))
        g.add((EXD[c], EX.kecamatanOf, EXD[k]))

    for r in df.itertuples():
        d = EXD[r.uri_id]
        hits = classes[r.uri_id][0]
        for c in hits:
            g.add((d, RDF.type, EX[c]))
        if not (set(hits) & NATURAL_LEAVES):
            g.add((d, RDF.type, EX.NaturalDestination))
        g.add((d, RDFS.label, Literal(r.nama_bersih)))
        g.add((d, EX.destinationId, Literal(r.uri_id)))
        g.add((d, EX.categoryLabel, Literal(r.kategori)))
        g.add((d, EX.locatedInKecamatan, EXD[kec_local(r.uri_id)]))
        g.add((d, EX.ratingCount, Literal(str(int(r.jumlah_rating)), datatype=XSD.nonNegativeInteger)))
        if float(r.rating) > 0:
            g.add((d, EX.rating, Literal(str(round(float(r.rating), 1)), datatype=XSD.decimal)))
        g.add((d, EX.latitude, Literal(str(r.latitude), datatype=XSD.decimal)))
        g.add((d, EX.longitude, Literal(str(r.longitude), datatype=XSD.decimal)))
        if r.link_google_maps:
            g.add((d, EX.googleMapsUrl, Literal(r.link_google_maps, datatype=XSD.anyURI)))
        if r.link_gambar:
            g.add((d, EX.imageUrl, Literal(r.link_gambar, datatype=XSD.anyURI)))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../data/bali_eco_filtered.csv")
    ap.add_argument("--tbox", default="../ontology/ontology_tbox.ttl")
    ap.add_argument("--out", default="../data/data_abox_structured.ttl")
    ap.add_argument("--backend", default="auto", choices=["auto", "sbert", "char"])
    ap.add_argument("--classify-threshold", type=float, default=None)
    ap.add_argument("--log-dir", default="../logs")
    a = ap.parse_args()

    df = pd.read_csv(a.csv, encoding="utf-8-sig").fillna("")
    df = df[df.coord_valid.astype(str).str.lower().isin(["true", "1"])].reset_index(drop=True)
    terms, labels = load_lexicon(a.tbox)
    emb = Embedder(a.backend)
    thr = a.classify_threshold or default_thresholds(emb.backend)[0]
    resolver = Resolver(emb, build_kb(df, terms, labels, kinds=("CLASS",)))
    classes = classify_destinations(df, terms, resolver, emb.backend, thr)

    g = build_graph(df, classes)
    g.serialize(destination=a.out, format="turtle")

    Path(a.log_dir).mkdir(exist_ok=True)
    log = pd.DataFrame([{"id": r.uri_id, "nama": r.nama_bersih, "subkelas": "|".join(classes[r.uri_id][0]),
                        "metode": classes[r.uri_id][1], "skor": round(classes[r.uri_id][2], 3)}
                        for r in df.itertuples()])
    log.to_csv(Path(a.log_dir) / "classification_log.csv", index=False)

    print(f"Backend embedding : {emb.backend}")
    print(f"Destinasi         : {len(df)}")
    print(f"Triples           : {len(g)}")
    print("Metode klasifikasi:", log.metode.value_counts().to_dict())
    print(f"Berkas            : {a.out}  |  log: {a.log_dir}/classification_log.csv")


if __name__ == "__main__":
    main()
