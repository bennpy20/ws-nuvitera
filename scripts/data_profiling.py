"""
data_profiling.py  -  Akuisisi & profiling dataset A-Box (Tahap 1)
Capstone Web Semantik - Topik 9: Eco-Tourism Bali

Input : bali_tourist_destination.csv  (Kaggle: bali-tourist-destinations)
        ontology_tbox.ttl             (untuk mengambil ex:search_terms)
Output: bali_eco_filtered.csv         (dataset TERFILTER eco + kolom turunan; input Tahap 2)
        bali_clean.csv                (semua baris + flag eco_relevance, untuk audit)
        excluded_rows.csv             (semua baris yang dibuang + alasannya)
        needs_review.csv              (dibuang tapi namanya berbau alam -> cek tim, kandidat dikembalikan)
        profiling_summary.txt         (bahan tabel/analisis BAB I.3)
        T-Box coverage report         (bukti T-Box mencakup data nyata)

Pemakaian:
    pip install pandas
    python data_profiling.py bali_tourist_destination.csv ontology_tbox.ttl
"""
import re
import sys

import pandas as pd

# Ambang batas keramaian (proksi dari jumlah_rating; lihat BAB I.3 untuk justifikasi)
LOW_MAX = 100        # < 100 ulasan         -> LowCrowd
HIGH_MIN = 2000      # >= 2000 ulasan       -> HighCrowd (~10% teratas)
BALI_LAT = (-8.95, -8.0)
BALI_LON = (114.4, 115.8)

DEST_LEAF = ["Beach", "Waterfall", "MountainAndHill", "Lake", "ForestAndMangrove", "HotSpring",
             "RiceTerrace", "Temple", "Museum", "PalaceAndHeritage", "TraditionalVillage",
             "Monument", "AdventureSite", "RecreationalPark"]
ACTIVITIES = ["Trekking", "BirdWatching", "Snorkeling", "Diving", "HotSpringBathing", "DolphinWatching",
              "Camping", "Rafting", "ATVRide", "JeepTour", "Swing", "Cycling", "Sightseeing",
              "Farmstay", "CulturalPerformance", "TempleVisit"]
# ---------------------------------------------------------------------------
# FILTER WISATA ALAM (kriteria: daya tarik utama = bentang alam / satwa)
#   Termasuk : pantai, air terjun, danau, gunung/bukit/viewpoint, hutan/mangrove, sawah terasering,
#              air panas alami, sungai, tebing, konservasi satwa, kebun raya, camping ground.
#   Tidak    : resort/kafe/kolam renang/wahana, tempat ibadah & situs budaya murni, kebun buah
#              (agrowisata), kebun binatang/satwa tangkaran, pasar, fasilitas (parkir, rest area).
# Aturan:
#   (1) kategori 'Alam' dipertahankan KECUALI cocok ALAM_EXCLUDE (bukan wisata alam).
#   (2) kategori lain DIBUANG KECUALI id-nya ada di NON_ALAM_INCLUDE (hasil kurasi manual per nama).
# ---------------------------------------------------------------------------
ALAM_EXCLUDE = {
    "tempat ibadah/situs budaya": r"(?<!\w)(pura|candi|bale kulkul|gunung kawi|goa maria|goa gajah|goa garba|goa raksasa)(?!\w)",
    "museum/monumen": r"(?<!\w)(museum|monumen)(?!\w)",
    "wahana/komersial": r"water ?park|beach club|beachwalk|kolam renang|resort|resto\b|estate|batur garden|kebun bunga",
    "fasilitas (parkir/rest area/jembatan)": r"parkir|parking|rest area|pont de",
    "operator wahana/tur komersial (ATV, jip, ayunan, outbound)": r"(?<!\w)(atv|jeep|swing|4wd|basecamp|outbound)(?!\w)|volcano tour|volcano guide|best experience|sawah adventures",
    "permukiman/banjar/desa wisata": r"(?<!\w)(banjar|br\.|desa wisata)(?!\w)|campuhan, tampaksiring",
}
ALAM_KEEP_OVERRIDE = ["banjar mancingan rice", "desa wisata jatiluwih", "ricefield banjar kulub",
                      "pemandian air panas banjar", "pantai penimbangan timur pura"]   # tetap alam walau cocok pola di atas

NON_ALAM_INCLUDE = {   # id (tanpa 'BL') -> dipilih manual karena terbukti wisata alam
    # --- kategori Umum ---
    **{i: "Umum" for i in """0101034 0101050 0101055 0101058 0201019 0201063 0202012 0204005 0205007 0206039 0206051
        0301050 0302015 0303004 0303010 0303014 0305006 0305020 0305021 0306003 0307007 0307011 0401012 0401013
        0401019 0401050 0401051 0402009 0402019 0403007 0405001 0406015 0408009 0409003 0501013 0501015 0502004
        0502015 0502016 0502040 0502041 0502046 0503005 0508010 0508013 0509005 0602025 0602048 0602055 0603010
        0603020 0603022 0604011 0701031 0701039 0704001 0704002 0704007 0704008 0704013 0704019 0704033 0704036
        0704040 0704044 0704048 0704049 0704050 0704051 0704053 0801001 0801016 0801024 0802015 0804001 0804012
        0805014 0808002 0808003 0808024 0808027 0808030 0901022 0901024 0901025 0901030 0901032 0901040 0901048
        0901051 0901054 0901055 0901059 0901060 0902001 0902021 0903003 0903006 0904003 0904006""".split()},
    # --- kategori Rekreasi ---
    **{i: "Rekreasi" for i in """0101030 0103019 0203028 0206036 0302007 0303006 0401028 0401053 0503010 0508015
        0602058 0902013""".split()},
    # --- kategori Budaya ---
    **{i: "Budaya" for i in ["0404016"]},
}
NATURE_HINT = (r"pantai|beach|lagoon|air terjun|waterfall|danau|\blake\b|bukit|\bhill\b|gunung|\bmount\b|hutan|forest|"
               r"mangrove|rice|sawah|terasering|hot spring|air panas|kebun raya|tebing|cliff|tanjung|teluk|\bbay\b|sunrise|"
               r"sunset|viewpoint|savana|lembah|valley|sungai|tukad|river|turtle|penyu|dolphin|konservasi|camping|\bcamp\b|"
               r"geopark|pulau|island|wisata alam|ekowisata|alas |tibu|puncak|eco park")
BALINESE = re.compile(r"[\u1B00-\u1B7F]+")


def load_search_terms(ttl_path):
    """Ambil ex:search_terms tiap entitas.
    Memakai rdflib (aman untuk file hasil simpan Protege yang formatnya berubah);
    jika rdflib tidak ada, jatuh ke regex (hanya andal untuk format file asli)."""
    try:
        from rdflib import Graph, Namespace
        g = Graph()
        g.parse(ttl_path, format="turtle")
        ex = Namespace("http://ecotourism-bali.example.org/ontology#")
        terms = {}
        for s, o in g.subject_objects(ex.search_terms):
            terms.setdefault(str(s).split("#")[-1], []).append(str(o))
        return terms
    except ImportError:
        pass
    text = open(ttl_path, encoding="utf-8").read()
    terms = {}
    for block in re.split(r"\n\s*\n", text):
        m = re.match(r"\s*ex:(\w+)\s+a\s", block)
        if not m:
            continue
        st = re.search(r"ex:search_terms\s+((?:\"[^\"]*\"\s*,?\s*)+)\s*[.;]", block)
        if st:
            terms[m.group(1)] = re.findall(r"\"([^\"]*)\"", st.group(1))
    return terms


def clean_name(name):
    n = BALINESE.sub(" ", str(name))
    n = re.sub(r"\s+", " ", n).strip(" -.,|/")
    return n if len(n) >= 3 else str(name).strip()


def match_any(text, terms):
    t = text.lower()
    return any(re.search(r"(?<!\w)" + re.escape(x.lower()) + r"(?!\w)", t) for x in terms)


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "../data/bali_tourist_destination.csv"
    ttl_path = sys.argv[2] if len(sys.argv) > 2 else "../ontology/ontology_tbox.ttl"
    out = []
    P = out.append

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    P("=" * 70)
    P("1. GAMBARAN UMUM DATASET")
    P("=" * 70)
    P(f"Jumlah baris (destinasi) : {len(df)}")
    P(f"Jumlah kolom             : {df.shape[1]}  -> {list(df.columns)}")
    P(f"Kab/Kota unik            : {df.kabupaten_kota.nunique()}")
    P(f"Kecamatan unik           : {df.kecamatan.nunique()}")
    P("\nMissing value per kolom:")
    P(df.isna().sum()[lambda s: s > 0].to_string() if df.isna().any().any() else "  (tidak ada)")
    P("\nDistribusi kategori:")
    P(df.kategori.value_counts().to_string())
    P("\nDistribusi per Kabupaten/Kota:")
    P(df.kabupaten_kota.value_counts().to_string())

    P("\n" + "=" * 70)
    P("2. KUALITAS DATA (masalah yang harus diselesaikan di pipeline)")
    P("=" * 70)
    dup_name = df[df.nama_tempat_wisata.duplicated(keep=False)]
    P(f"- Nama destinasi duplikat (kecamatan berbeda): {dup_name.nama_tempat_wisata.nunique()} nama / {len(dup_name)} baris")
    P("  -> URI memakai id_tempat, bukan nama, agar tidak bertabrakan.")
    bal = df.nama_tempat_wisata.str.contains(BALINESE)
    P(f"- Nama memuat aksara Bali: {bal.sum()} baris -> dibersihkan ke 'nama_bersih'")
    unrated = (df.rating == 0)
    P(f"- Rating = 0 (belum dinilai): {unrated.sum()} baris -> ditandai rating_status='unrated'")
    P(f"- link_gambar kosong: {df.link_gambar.isna().sum()} baris")
    oob = df[~df.latitude.between(*BALI_LAT) | ~df.longitude.between(*BALI_LON)]
    P(f"- Koordinat di luar bounding box Bali: {len(oob)} baris")
    for _, r in oob.iterrows():
        P(f"    {r.id_tempat} {r.nama_tempat_wisata[:40]} ({r.latitude}, {r.longitude})")
    if len(oob):
        P(f"  -> kecamatan pada baris tsb: {sorted(oob.kecamatan.unique())} (kab/kota: {sorted(oob.kabupaten_kota.unique())});")
        P("     kemungkinan salah geocoding. Ditandai coord_valid=False; koordinat TIDAK dimasukkan ke A-Box.")
    P(f"- Kategori 'Umum' (tidak informatif): {(df.kategori == 'Umum').sum()} baris "
      f"({(df.kategori == 'Umum').mean():.1%}) -> perlu klasifikasi subkelas via NLP/SBERT")

    P("\n" + "=" * 70)
    P("3. DISTRIBUSI jumlah_rating (dasar penentuan ambang keramaian)")
    P("=" * 70)
    P(df.jumlah_rating.describe(percentiles=[.25, .5, .75, .9, .95, .99]).round(1).to_string())
    P(f"\nAmbang: LowCrowd < {LOW_MAX} | ModerateCrowd {LOW_MAX}-{HIGH_MIN - 1} | HighCrowd >= {HIGH_MIN}")

    # ---- Pembersihan & kolom turunan ----
    df["uri_id"] = df.id_tempat.str.strip()
    df["nama_bersih"] = df.nama_tempat_wisata.map(clean_name)
    df["rating_status"] = unrated.map({True: "unrated", False: "rated"})
    df["crowd_level"] = pd.cut(df.jumlah_rating, [-1, LOW_MAX - 1, HIGH_MIN - 1, float("inf")],
                               labels=["LowCrowd", "ModerateCrowd", "HighCrowd"]).astype(str)
    df["coord_valid"] = df.latitude.between(*BALI_LAT) & df.longitude.between(*BALI_LON)
    df["wilayah_tipe"] = df.kabupaten_kota.str.startswith("Kota").map({True: "City", False: "Regency"})

    # ---- Filter wisata alam ----
    df["eco_relevance"] = "exclude"
    df["include_reason"] = ""
    df["exclude_reason"] = ""
    low = df.nama_bersih.str.lower()
    is_alam = df.kategori == "Alam"
    manual = df.uri_id.str[2:].isin(NON_ALAM_INCLUDE.keys()) & ~is_alam
    keep_ovr = low.apply(lambda n: any(k in n for k in ALAM_KEEP_OVERRIDE))
    alam_bad = pd.Series("", index=df.index)
    for reason, pat in ALAM_EXCLUDE.items():
        hit = low.str.contains(pat, regex=True) & (alam_bad == "") & ~keep_ovr
        alam_bad[hit] = reason
    ok_alam = is_alam & (alam_bad == "")
    df.loc[ok_alam, ["eco_relevance", "include_reason"]] = ["include", "kategori Alam"]
    df.loc[manual, ["eco_relevance", "include_reason"]] = ["include", "kurasi manual (kategori non-Alam, terbukti wisata alam)"]
    df.loc[is_alam & (alam_bad != ""), "exclude_reason"] = "kategori Alam tapi bukan wisata alam: " + alam_bad
    df.loc[(~is_alam) & ~manual, "exclude_reason"] = "kategori " + df.kategori + ": tidak terbukti wisata alam"
    bad_coord = ~df.coord_valid
    df.loc[bad_coord, ["eco_relevance", "include_reason"]] = ["exclude", ""]
    df.loc[bad_coord, "exclude_reason"] = "koordinat di luar Bali"
    P("\n" + "=" * 70)
    P("2b. FILTER RELEVANSI ECO-TOURISM")
    P("=" * 70)
    P(f"Sebelum filter: {len(df)} | Dipertahankan: {(df.eco_relevance == 'include').sum()} | "
      f"Dibuang: {(df.eco_relevance == 'exclude').sum()}")
    P("\nAlasan pembuangan:")
    P(df[df.eco_relevance == "exclude"].exclude_reason.value_counts().to_string())
    P("\nDibuang per kategori dataset:")
    P(pd.crosstab(df.kategori, df.eco_relevance).to_string())
    all_df = df.copy()
    df = df[df.eco_relevance == "include"].copy()
    P("\n(Semua statistik di bawah ini dihitung pada data yang SUDAH difilter.)")

    P("\nHasil pembagian tingkat keramaian:")
    P(df.crowd_level.value_counts().to_string())
    P("\nTingkat keramaian per kategori dataset:")
    P(pd.crosstab(df.kategori, df.crowd_level).to_string())

    # ---- Uji cakupan T-Box terhadap data nyata ----
    terms = load_search_terms(ttl_path)
    P("\n" + "=" * 70)
    P("4. UJI CAKUPAN T-BOX (ex:search_terms vs nama destinasi)")
    P("=" * 70)
    P(f"Entitas ber-search_terms yang terbaca dari T-Box: {len(terms)}")
    if not terms:
        raise SystemExit("ERROR: 0 entitas search_terms terbaca dari T-Box. Cek path ontology_tbox.ttl / pasang rdflib.")

    def types_of(name):
        return [c for c in DEST_LEAF if c in terms and match_any(name, terms[c])]

    def acts_of(name):
        return [a for a in ACTIVITIES if a in terms and match_any(name, terms[a])]

    df["matched_types"] = df.nama_bersih.map(lambda n: "|".join(types_of(n)))
    df["matched_activities"] = df.nama_bersih.map(lambda n: "|".join(acts_of(n)))
    has_type = df.matched_types != ""
    P(f"\nBaris dengan >=1 subkelas cocok : {has_type.sum()} / {len(df)} ({has_type.mean():.1%})")
    P("Cakupan per kategori dataset:")
    P(df.groupby("kategori").apply(lambda g: f"{(g.matched_types != '').mean():.1%}", include_groups=False).to_string())
    P("\nJumlah baris per subkelas (multi-label):")
    cnt = {c: df.matched_types.str.contains(r"(?:^|\|)" + c + r"(?:\||$)").sum() for c in DEST_LEAF}
    P(pd.Series(cnt).sort_values(ascending=False).to_string())
    P("\nJumlah baris per aktivitas terdeteksi:")
    cnt = {a: df.matched_activities.str.contains(r"(?:^|\|)" + a + r"(?:\||$)").sum() for a in ACTIVITIES}
    P(pd.Series(cnt)[lambda s: s > 0].sort_values(ascending=False).to_string())
    P(f"\nBaris dengan aktivitas terdeteksi: {(df.matched_activities != '').sum()}")

    P("\nContoh baris belum tercakup (kandidat kasus sulit untuk SBERT di Tahap 2):")
    P(df[~has_type][["id_tempat", "nama_bersih", "kategori"]].sample(12, random_state=7).to_string(index=False))
    P("\nCATATAN: pencocokan kata kunci hanyalah baseline. Tahap 2 memakai NER + SBERT")
    P("untuk menutup sisa baris dan menangani variasi ejaan/bahasa.")

    for c in ("matched_types", "matched_activities"):
        all_df[c] = ""
        all_df.loc[df.index, c] = df[c]
    keep = ["uri_id", "nama_tempat_wisata", "nama_bersih", "kategori", "kecamatan", "kabupaten_kota",
            "wilayah_tipe", "rating", "rating_status", "jumlah_rating", "crowd_level", "latitude",
            "longitude", "coord_valid", "eco_relevance", "include_reason", "exclude_reason", "link_google_maps", "link_gambar", "matched_types", "matched_activities"]
    all_df[keep].to_csv("../data/bali_clean.csv", index=False, encoding="utf-8")          # semua baris + flag
    df[keep].to_csv("../data/bali_eco_filtered.csv", index=False, encoding="utf-8")       # input Tahap 2
    ex_ = all_df[all_df.eco_relevance == "exclude"]
    ex_[ex_.coord_valid & (ex_.kategori != "Alam") & ex_.nama_bersih.str.lower().str.contains(NATURE_HINT)][keep] \
        .to_csv("../data/needs_review.csv", index=False, encoding="utf-8")                # kandidat salah-buang (cek tim)
    all_df[all_df.eco_relevance == "exclude"][keep].to_csv("../data/excluded_rows.csv", index=False, encoding="utf-8")
    text = "\n".join(out)
    open("../data/profiling_summary.txt", "w", encoding="utf-8").write(text)
    print(text)
    print("\n[OK] bali_eco_filtered.csv, bali_clean.csv, excluded_rows.csv & profiling_summary.txt dibuat.")


if __name__ == "__main__":
    main()
