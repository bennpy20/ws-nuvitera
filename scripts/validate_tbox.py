"""
validate_tbox.py  -  Validasi T-Box (Tahap 1)
Capstone Web Semantik - Topik 9: Eco-Tourism Bali

Fungsi:
  1. Parse ontology_tbox.ttl (rdflib) -> cek syntax Turtle
  2. Cek struktur logika T-Box (root tunggal, tanpa siklus, domain/range lengkap, dst.)
  3. Uji penalaran kecil (owlrl) dengan individu uji -> bukti T-Box bekerja & konsisten
  4. Ekspor taksonomi kelas ke taxonomy.dot (+ taxonomy.png jika Graphviz terpasang)
"""
import subprocess
import sys
from collections import defaultdict

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
EX = "http://ecotourism-bali.example.org/ontology#"
ROOT = EX + "EcoTourismEntity"


def short(uri):
    return uri.replace(EX, "ex:") if uri.startswith(EX) else uri.split("#")[-1].split("/")[-1]


# --------------------------------------------------------------------------
# Pengecekan murni-Python (input: list of (s, p, o) string URI/literal)
# --------------------------------------------------------------------------
def run_checks(triples):
    results = []  # (nama_cek, lulus, detail)

    def add(name, ok, detail=""):
        results.append((name, ok, detail))

    by_p = defaultdict(list)
    for s, p, o in triples:
        by_p[p].append((s, o))

    types = defaultdict(set)
    for s, o in by_p[RDF + "type"]:
        types[s].add(o)

    classes = {s for s, t in types.items() if OWL + "Class" in t and s.startswith(EX)}
    obj_props = {s for s, t in types.items() if OWL + "ObjectProperty" in t}
    dat_props = {s for s, t in types.items() if OWL + "DatatypeProperty" in t}
    # Protege otomatis mendeklarasikan properti eksternal (schema:latitude, dst.) saat disimpan.
    # Properti eksternal bukan tanggung jawab ontologi kita, jadi hanya cek yang ber-namespace ex:
    obj_props = {p for p in obj_props if p.startswith(EX)}
    dat_props = {p for p in dat_props if p.startswith(EX)}

    sub = defaultdict(set)
    for s, o in by_p[RDFS + "subClassOf"]:
        sub[s].add(o)

    # 1. Root tunggal
    roots = {c for c in classes if not (sub[c] & classes)}
    add("Root tunggal (hanya ex:EcoTourismEntity)", roots == {ROOT},
        f"root ditemukan: {sorted(short(r) for r in roots)}")

    # 2. Semua kelas terhubung ke root & tanpa siklus
    def ancestors(c, path=()):
        """Kembalikan semua leluhur c; error jika ada siklus."""
        result = set()
        for p in sub[c] & classes:
            if p in path or p == c:
                raise ValueError(f"siklus di {short(c)}")
            result.add(p)
            result |= ancestors(p, path + (c,))
        return result

    try:
        unreachable = [c for c in classes if c != ROOT and ROOT not in ancestors(c)]
        add("Semua kelas turun dari root & tanpa siklus", not unreachable,
            f"tidak terhubung: {[short(c) for c in unreachable]}")
    except ValueError as e:
        add("Semua kelas turun dari root & tanpa siklus", False, str(e))

    # 3. Label ada untuk semua kelas & properti
    labelled = {s for s, _ in by_p[RDFS + "label"]}
    miss = [short(x) for x in classes | obj_props | dat_props if x not in labelled]
    add("Semua kelas & properti punya rdfs:label", not miss, f"tanpa label: {miss}")

    # 4. Domain & range untuk semua properti
    has_dom = {s for s, _ in by_p[RDFS + "domain"]}
    has_ran = {s for s, _ in by_p[RDFS + "range"]}
    props = obj_props | dat_props
    add("Semua properti punya rdfs:domain", not (props - has_dom),
        f"tanpa domain: {[short(p) for p in props - has_dom]}")
    add("Semua properti punya rdfs:range", not (props - has_ran),
        f"tanpa range: {[short(p) for p in props - has_ran]}")

    # 5. Domain/range menunjuk kelas/datatype yang terdefinisi
    xsd = "http://www.w3.org/2001/XMLSchema#"
    datatypes = {s for s, t in types.items() if RDFS + "Datatype" in t}
    bad = []
    for p in ("domain", "range"):
        for s, o in by_p[RDFS + p]:
            if o.startswith(EX) and o not in classes and o not in datatypes:
                bad.append((short(s), p, short(o)))
    add("Domain/range merujuk kelas yang terdefinisi", not bad, str(bad))

    # 6. Object property: range harus kelas, bukan datatype (dan sebaliknya)
    bad = [short(s) for s, o in by_p[RDFS + "range"] if s in obj_props and (o.startswith(xsd) or o in datatypes)]
    bad += [short(s) for s, o in by_p[RDFS + "range"] if s in dat_props and o in classes]
    add("Range sesuai jenis properti (object vs datatype)", not bad, str(bad))

    # 7. subPropertyOf menunjuk properti yang ada (ex:) dan sejenis
    bad = []
    for s, o in by_p[RDFS + "subPropertyOf"]:
        if o.startswith(EX) and o not in props:
            bad.append((short(s), short(o)))
        if s in obj_props and o in dat_props or s in dat_props and o in obj_props:
            bad.append((short(s), short(o)))
    add("rdfs:subPropertyOf valid", not bad, str(bad))
    add("Ada minimal 3 relasi rdfs:subPropertyOf", len(by_p[RDFS + "subPropertyOf"]) >= 3,
        f"jumlah: {len(by_p[RDFS + 'subPropertyOf'])}")

    # 8. ex:search_terms terdefinisi & dipakai
    st = EX + "search_terms"
    used = {s for s, _ in by_p[st]}
    add("ex:search_terms terdefinisi sebagai DatatypeProperty", st in dat_props)
    leaf_dest = [c for c in classes if c != ROOT and not any(c in sub[d] for d in classes)]
    add("ex:search_terms dipakai pada >= 20 entitas", len(used) >= 20, f"dipakai pada {len(used)} entitas")

    # 9. Individu & punning.
    #    ex:search_terms dipasang pada KELAS, sehingga OWL 2 memperlakukan kelas itu juga sebagai individu
    #    (punning, sah di OWL 2 DL; Protege menuliskannya eksplisit sebagai owl:NamedIndividual).
    #    Yang dianggap salah: (a) individu tanpa tipe kelas, (b) kelas ber-punning TANPA assertion
    #    properti ex: apa pun (tanda individu salah-buat secara tidak sengaja).
    bad_ind, punned = [], []
    for s, t in types.items():
        if OWL + "NamedIndividual" in t and s.startswith(EX):
            if OWL + "Class" in t:
                punned.append(s)
                if s not in used:
                    bad_ind.append(f"{short(s)} (punning tanpa ex:search_terms/assertion: kemungkinan tidak sengaja)")
            elif not t & classes:
                bad_ind.append(f"{short(s)} (individu tanpa tipe kelas ex:)")
    add("Individu kosakata sah & punning hanya pada kelas ber-search_terms", not bad_ind, str(bad_ind))
    add(f"Info: {len(punned)} kelas di-punning karena memiliki ex:search_terms (sah di OWL 2)", True)

    stats = dict(kelas=len(classes), object_property=len(obj_props), datatype_property=len(dat_props),
                 subClassOf=sum(len(v & classes) for v in sub.values()),
                 subPropertyOf=len(by_p[RDFS + "subPropertyOf"]),
                 triples=len(triples))
    return results, stats, classes, sub


def to_dot(classes, sub):
    lines = ["digraph T {", "  rankdir=LR; node [shape=box, style=\"rounded,filled\", fillcolor=\"#E8F5E9\", fontname=Helvetica];"]
    for c in sorted(classes):
        for p in sorted(sub[c] & classes):
            lines.append(f'  "{short(p)[3:]}" -> "{short(c)[3:]}";')
    lines.append("}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Bagian rdflib / owlrl
# --------------------------------------------------------------------------
def load_with_rdflib(path):
    from rdflib import Graph, Literal
    g = Graph()
    g.parse(path, format="turtle")
    triples = [(str(s), str(p), str(o) if not isinstance(o, Literal) else "lit:" + str(o)) for s, p, o in g]
    return g, triples


def reasoning_smoke_test(g):
    """Tambahkan individu uji, jalankan OWL-RL, periksa inferensi yang diharapkan."""
    import owlrl
    from rdflib import Graph, Literal, Namespace, RDF, URIRef
    ex = Namespace(EX)
    exd = Namespace("http://ecotourism-bali.example.org/resource/")
    OWLns = Namespace(OWL)

    t = Graph()
    for tr in g:
        t.add(tr)
    # individu uji
    t.add((exd.TestKab, RDF.type, ex.Regency))
    t.add((exd.TestProv, RDF.type, ex.Province))
    t.add((exd.TestKec, RDF.type, ex.Kecamatan))
    t.add((exd.TestKec, ex.kecamatanOf, exd.TestKab))
    t.add((exd.TestKab, ex.kabupatenKotaOf, exd.TestProv))
    t.add((exd.TestDest, ex.locatedInKecamatan, exd.TestKec))
    t.add((exd.TestDest, RDF.type, ex.Beach))
    t.add((exd.TestDest, ex.hasCrowdLevel, ex.HighCrowd))
    t.add((exd.TestDest, ex.offersActivity, ex.ATVRide))

    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(t)

    expect = [
        ("Beach => TouristDestination (subClassOf)", (exd.TestDest, RDF.type, ex.TouristDestination)),
        ("Beach => NaturalDestination (subClassOf)", (exd.TestDest, RDF.type, ex.NaturalDestination)),
        ("locatedInKecamatan => locatedIn (subPropertyOf)", (exd.TestDest, ex.locatedIn, exd.TestKec)),
        ("kecamatanOf => isPartOf (subPropertyOf)", (exd.TestKec, ex.isPartOf, exd.TestKab)),
        ("isPartOf transitif: Kecamatan -> Provinsi", (exd.TestKec, ex.isPartOf, exd.TestProv)),
        ("Rantai properti: destinasi locatedIn Kabupaten", (exd.TestDest, ex.locatedIn, exd.TestKab)),
        ("Inverse: Kabupaten containsDestination", (exd.TestKab, ex.containsDestination, exd.TestDest)),
        ("hasValue: HighCrowdDestination", (exd.TestDest, RDF.type, ex.HighCrowdDestination)),
        ("Domain: TestKec bertipe AdministrativeArea", (exd.TestKec, RDF.type, ex.AdministrativeArea)),
        ("ATVRide => HighImpactActivity", (ex.ATVRide, RDF.type, ex.HighImpactActivity)),
        ("Hierarki akar: Beach => EcoTourismEntity", (exd.TestDest, RDF.type, ex.EcoTourismEntity)),
    ]
    out = [(name, tr in t) for name, tr in expect]
    inconsistent = [s for s in t.subjects(RDF.type, OWLns.Nothing)]
    out.append(("Tidak ada individu owl:Nothing (konsisten)", not inconsistent))
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "../ontology/ontology_tbox.ttl"
    g, triples = load_with_rdflib(path)
    print(f"[OK] Parsing Turtle berhasil: {len(triples)} triples\n")

    results, stats, classes, sub = run_checks(triples)
    print("=== PENGECEKAN STRUKTUR T-BOX ===")
    for name, ok, detail in results:
        print(("[PASS] " if ok else "[FAIL] ") + name + ("" if ok else f"  -> {detail}"))
    print("\n=== STATISTIK ===")
    for k, v in stats.items():
        print(f"  {k:20s}: {v}")

    print("\n=== UJI PENALARAN (OWL-RL) ===")
    try:
        for name, ok in reasoning_smoke_test(g):
            print(("[PASS] " if ok else "[FAIL] ") + name)
    except ImportError:
        print("owlrl belum terpasang: pip install owlrl")

    dot = to_dot(classes, sub)
    with open("taxonomy.dot", "w", encoding="utf-8") as f:
        f.write(dot)
    try:
        subprocess.run(["dot", "-Tpng", "-Gdpi=150", "taxonomy.dot", "-o", "taxonomy.png"], check=True)
        print("\nDiagram taksonomi: taxonomy.png")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("\nGraphviz tidak ada; gunakan taxonomy.dot di https://dreampuf.github.io/GraphvizOnline")

    if not all(ok for _, ok, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
