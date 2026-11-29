"""
data_loader_duckdb.py — Ingestão Unificada das 4 Fontes de Dados do Projeto 3 (MC896 PLN 2026.2):
1. MultiCaRe Completo (Zenodo DOI 10.5281/zenodo.10079369 -> DuckDB ~98.641 casos + Coorte Estratificada 1.000 casos + 56 longitudinais)
2. MACCROBAT2020 (200 relatos clínicos anotados por humanos em formato BRAT -> Gabarito Gold NER & RE com janelas sentenciais exatas)
3. Richard Cabot 1906 — Case Teaching in Medicine (nlp2learn -> Cenário Histórico de 120 anos com diagnóstico-alvo)
4. Subgrafo Biomédico Canônico (MeSH + relações clínicas PrimeKG/HPO/RxNorm + sinônimos diacrônicos 1906->2026)
"""

import csv
import json
import random
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import duckdb
import pandas as pd

PROJ3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ3_DIR.parent
RAW_DIR = PROJ3_DIR / "data" / "raw"
EXT_DIR = PROJ3_DIR / "data" / "external"
INTERIM_DIR = PROJ3_DIR / "data" / "interim"
PROC_DIR = PROJ3_DIR / "data" / "processed"

for _d in (RAW_DIR, EXT_DIR, INTERIM_DIR, PROC_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ZENODO_CONCEPT_ID = "10079369"
PAPER_REPORTED_CASES = 93_816


def _download_with_resume(url: str, dest: Path, expected_size: int) -> None:
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"  [Cache OK] {dest.name} ({expected_size:,} bytes)")
        return
    print(f"  [Download Zenodo] {dest.name} ({expected_size / (1024*1024):.1f} MB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "MC896-NLP-UNICAMP/3.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        downloaded = 0
        while True:
            chunk = resp.read(2 * 1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
    print(f"  -> Salvo {dest.name} ({downloaded:,} bytes)")


def ingest_multicare_zenodo_duckdb(stratified_n: int = 1000, seed: int = 42) -> dict:
    """Downloads Zenodo MultiCaRe Parquets, builds DuckDB, and exports 56-case + 1,000-case cohorts."""
    print("\n[1/4] Ingerindo Fonte 1: MultiCaRe Completo (Zenodo + DuckDB)...")
    api_url = f"https://zenodo.org/api/records/{ZENODO_CONCEPT_ID}/versions/latest"
    req = urllib.request.Request(api_url, headers={"User-Agent": "MC896-NLP-UNICAMP/3.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        record = json.loads(resp.read().decode("utf-8"))

    version = record["metadata"].get("version", "latest")
    pub_date = record["metadata"].get("publication_date", "")
    files_by_key = {f["key"]: f for f in record.get("files", [])}
    for key in ("cases.parquet", "metadata.parquet", "data_dictionary.csv"):
        finfo = files_by_key[key]
        _download_with_resume(finfo["links"]["self"], RAW_DIR / key, int(finfo["size"]))

    db_path = RAW_DIR / "clinical_cases.duckdb"
    con = duckdb.connect(str(db_path))

    con.execute(f"""
        CREATE OR REPLACE TABLE cases AS
        SELECT article_id, case_entry.*
        FROM (
            SELECT article_id, UNNEST(cases) AS case_entry
            FROM read_parquet('{(RAW_DIR / "cases.parquet").as_posix()}')
        )
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE metadata AS
        SELECT article_id, article_metadata.*
        FROM read_parquet('{(RAW_DIR / "metadata.parquet").as_posix()}')
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE data_dictionary AS
        SELECT * FROM read_csv_auto('{(RAW_DIR / "data_dictionary.csv").as_posix()}')
    """)

    # Create unified enriched view/table with specialty bucket for fast 98k search & stratification
    con.execute("""
        CREATE OR REPLACE TABLE cases_enriched AS
        SELECT
            c.article_id,
            c.case_id,
            c.age,
            c.gender,
            c.case_text,
            LENGTH(c.case_text) AS char_len,
            m.title,
            m.journal,
            m.year,
            m.doi,
            m.pmid,
            ARRAY_TO_STRING(m.mesh_terms, ' | ') AS mesh_terms_str,
            ARRAY_TO_STRING(m.keywords, ' | ') AS keywords_str,
            CASE
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Neoplasm%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Carcinoma%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Tumor%' THEN 'Oncology'
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Heart%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Cardio%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Vascular%' THEN 'Cardiology'
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Brain%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Neuro%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Seizure%' THEN 'Neurology'
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Infection%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Bacteria%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Tuberculosis%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Virus%' THEN 'Infectious_Diseases'
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Pancrea%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Liver%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Gastro%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Intestin%' THEN 'Gastroenterology'
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Lung%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Pulmon%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Respirat%' THEN 'Pulmonology'
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Kidney%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Renal%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Urinary%' THEN 'Nephrology_Urology'
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Diabetes%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Thyroid%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Endocrin%' THEN 'Endocrinology'
                WHEN ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Autoimmun%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Lupus%' OR ARRAY_TO_STRING(m.mesh_terms, ' ') ILIKE '%Arthritis%' THEN 'Immunology_Rheumatology'
                ELSE 'General_Surgery_Internal'
            END AS specialty_group
        FROM cases c
        LEFT JOIN metadata m ON c.article_id = m.article_id
        WHERE c.case_text IS NOT NULL AND LENGTH(TRIM(c.case_text)) >= 120
    """)

    total_cases = con.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    total_articles = con.execute("SELECT COUNT(*) FROM metadata").fetchone()[0]
    valid_enriched = con.execute("SELECT COUNT(*) FROM cases_enriched").fetchone()[0]
    spec_dist = dict(
        con.execute(
            "SELECT specialty_group, COUNT(*) FROM cases_enriched GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
    )

    # 1A. Export exact 56 longitudinal cases from P1/P2 enriched with metadata
    p1_cases_path = REPO_ROOT / "project1" / "data" / "raw" / "cases.csv"
    p1_df = pd.read_csv(p1_cases_path)
    p1_ids = tuple(p1_df["case_id"].astype(str).tolist())
    meta_56 = con.execute(
        f"SELECT case_id, specialty_group, title, journal, year, doi, pmid, mesh_terms_str, keywords_str FROM cases_enriched WHERE case_id IN {p1_ids}"
    ).df()
    df_56 = p1_df.merge(meta_56, on="case_id", how="left")
    df_56.to_csv(PROC_DIR / "cases_56_longitudinal.csv", index=False)

    # 1B. Stratified 1,000-case cohort across all 10 specialty groups (disjoint from the 56 cases, well-formed clinical length 400..4500 chars)
    per_spec = stratified_n // len(spec_dist)
    sampled_frames = []
    rng = random.Random(seed)
    for spec in sorted(spec_dist.keys()):
        candidates = con.execute(
            """
            SELECT *
            FROM cases_enriched
            WHERE specialty_group = ?
              AND char_len BETWEEN 450 AND 4500
              AND mesh_terms_str IS NOT NULL
              AND LENGTH(mesh_terms_str) > 5
            ORDER BY case_id
            """,
            [spec],
        ).df()
        candidates = candidates[~candidates["case_id"].isin(set(p1_ids))]
        if len(candidates) > per_spec:
            chosen_idx = sorted(rng.sample(range(len(candidates)), per_spec))
            candidates = candidates.iloc[chosen_idx]
        sampled_frames.append(candidates)

    df_1000 = pd.concat(sampled_frames, ignore_index=True)
    if len(df_1000) < stratified_n:
        extra_needed = stratified_n - len(df_1000)
        taken_ids = set(df_1000["case_id"]).union(set(p1_ids))
        pool = con.execute(
            "SELECT * FROM cases_enriched WHERE char_len BETWEEN 450 AND 4500 AND LENGTH(mesh_terms_str) > 5 ORDER BY case_id LIMIT 5000"
        ).df()
        pool = pool[~pool["case_id"].isin(taken_ids)]
        df_1000 = pd.concat([df_1000, pool.head(extra_needed)], ignore_index=True)

    df_1000 = df_1000.head(stratified_n)
    df_1000.to_csv(PROC_DIR / "cases_1000_stratified.csv", index=False)
    con.close()

    stats = {
        "zenodo_version": version,
        "publication_date": pub_date,
        "total_cases_duckdb": int(total_cases),
        "total_articles_duckdb": int(total_articles),
        "valid_enriched_cases": int(valid_enriched),
        "paper_reported_cases": PAPER_REPORTED_CASES,
        "drift_vs_paper": int(total_cases - PAPER_REPORTED_CASES),
        "drift_pct": round((total_cases - PAPER_REPORTED_CASES) / PAPER_REPORTED_CASES * 100, 2),
        "longitudinal_cohort_size": len(df_56),
        "stratified_deep_cohort_size": len(df_1000),
        "specialty_distribution_full": {k: int(v) for k, v in spec_dist.items()},
        "specialty_distribution_1000": {
            k: int(v) for k, v in df_1000["specialty_group"].value_counts().to_dict().items()
        },
    }
    (PROC_DIR / "multicare_corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"  -> DuckDB pronto: {total_cases:,} casos totais | 56 longitudinais | {len(df_1000)} estratificados!"
    )
    return stats


MACCROBAT_TO_CANONICAL_TYPE = {
    "Disease_disorder": "Diagnosis",
    "Sign_symptom": "SymptomObservation",
    "Medication": "DrugAdministration",
    "Diagnostic_procedure": "ExamInstance",
    "Lab_value": "LabResult",
    "Therapeutic_procedure": "ProcedureInstance",
    "Biological_structure": "Anatomy",
    "Dosage": "Qualifier",
    "Severity": "Qualifier",
    "Detailed_description": "Qualifier",
    "History": "HistoricalContext",
    "Clinical_event": "Finding",
}


def _split_sentences_with_offsets(text: str) -> list[dict]:
    """Splits clinical narrative into sentences while preserving exact [start, end] offsets."""
    # Protect common clinical decimals & abbreviations
    spans = []
    pattern = re.compile(r"[^.!?\n]+(?:[.!?]+|\n+|$)")
    idx = 0
    for m in pattern.finditer(text):
        raw = m.group(0)
        if not raw.strip():
            continue
        s_start = m.start()
        s_end = m.end()
        # Merge mistakenly split decimals like "12.5" or "Dr."
        if spans and (
            re.search(r"\b(?:Dr|Mr|Mrs|Ms|Fig|Figs|vs|et al|No|sp|gr)\.$", spans[-1]["text"].strip())
            or (raw.lstrip()[:1].isdigit() and spans[-1]["text"].rstrip().endswith("."))
        ):
            spans[-1]["end"] = s_end
            spans[-1]["text"] = text[spans[-1]["start"] : s_end]
        else:
            spans.append({"sent_idx": idx, "start": s_start, "end": s_end, "text": raw})
            idx += 1
    return spans


def _map_brat_relation_to_clinical(rel_type: str, t1: str, t2: str, sent_between: str) -> str:
    """Maps MACCROBAT BRAT link + endpoint semantic types onto our clinical KG relation schema."""
    btw_low = sent_between.lower()
    if rel_type in ("BEFORE",):
        return "PRECEDES"
    if rel_type in ("AFTER",):
        return "PRECEDES"
    # Semantic refinement for MODIFY / OVERLAP / SUB_PROCEDURE / EQUIV
    if "Anatomy" in (t1, t2):
        return "LOCATED_IN"
    if t1 == "ExamInstance" and t2 in ("Diagnosis", "SymptomObservation", "LabResult", "Finding"):
        if any(w in btw_low for w in ("no ", "negative", "ruled out", "excluded", "without", "absent")):
            return "EXCLUDES"
        return "REVEALS"
    if t2 == "ExamInstance" and t1 in ("Diagnosis", "SymptomObservation", "LabResult", "Finding"):
        return "SUPPORTS"
    if "DrugAdministration" in (t1, t2) or "ProcedureInstance" in (t1, t2):
        if "Diagnosis" in (t1, t2) or "SymptomObservation" in (t1, t2):
            return "TARGETS"
        return "TREATED_WITH"
    if "Qualifier" in (t1, t2) or "LabResult" in (t1, t2):
        return "HAS_RESULT_OR_QUALIFIER"
    return "SUPPORTS"


def parse_brat_document(
    doc_id: str,
    text: str,
    ann_lines: list[str],
    split: str = "train",
    overlap_policy: str = "exclude_from_negatives",
    max_neg_per_sentence: int = 4,
    seed: int = 42,
) -> dict:
    """
    Parses a single BRAT document (.txt + .ann) resolving Event triggers (E -> T) before extracting
    intra-sentence relations and clean negative (NONE) pairs.

    Handles all four BRAT R-line argument shapes (T->T, T->E, E->T, E->E) and `* OVERLAP` cliques.
    `overlap_policy`:
      - "exclude_from_negatives" (default): `* OVERLAP` clique pairs are exported in `temporal_rows`
        and strictly excluded from `NONE` negative sampling, preventing temporal simultaneity pairs
        from contaminating structural RE negatives.
      - "include_as_class": `* OVERLAP` pairs are also added as positive RE rows with `brat_rel="OVERLAP"`.
    """
    entities: dict[str, dict] = {}
    all_t_entities: dict[str, dict] = {}
    event_to_tid: dict[str, str] = {}
    raw_r_lines: list[tuple[str, str, str, str]] = []  # (rtype, a1, a2, arg_shape)
    raw_star_cliques: list[tuple[str, list[str]]] = []

    for raw_line in ann_lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("T"):
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            tid, meta, mention = parts[0], parts[1], parts[2]
            meta_tokens = meta.split()
            native_label = meta_tokens[0]
            coords = re.findall(r"(\d+)\s+(\d+)", meta)
            if not coords:
                continue
            start = int(coords[0][0])
            end = int(coords[-1][1])
            if end - start > 120:
                end = int(coords[0][1])
            t_rec = {
                "tid": tid,
                "native_label": native_label,
                "type": MACCROBAT_TO_CANONICAL_TYPE.get(native_label, ""),
                "start": start,
                "end": end,
                "text": text[start:end].replace("\n", " ").strip() or mention,
            }
            all_t_entities[tid] = t_rec
            if t_rec["type"]:
                entities[tid] = t_rec
        elif line.startswith("E"):
            # Format: E1\tClinical_event:T4 [optional role args...]
            m = re.match(r"^(E\d+)\t[^\s:]+:(T\d+)", line)
            if m:
                event_to_tid[m.group(1)] = m.group(2)
        elif line.startswith("R"):
            # Format: R1\tMODIFY Arg1:T2 Arg2:E1  (supports T->T, T->E, E->T, E->E)
            m = re.match(r"^(R\d+)\t(\S+)\s+Arg1:([TE]\d+)\s+Arg2:([TE]\d+)", line)
            if m:
                a1, a2 = m.group(3), m.group(4)
                arg_shape = f"{a1[0]}->{a2[0]}"
                raw_r_lines.append((m.group(2), a1, a2, arg_shape))
        elif line.startswith("*"):
            # Format: *\tOVERLAP E3 E4 E5 ...
            parts = line.split("\t")
            if len(parts) >= 2:
                sub = parts[1].split()
                if len(sub) >= 3:
                    raw_star_cliques.append((sub[0], sub[1:]))

    def _resolve_tid(aid: str) -> str:
        seen = set()
        cur = aid
        while cur in event_to_tid and cur not in seen:
            seen.add(cur)
            cur = event_to_tid[cur]
        return cur

    sentences = _split_sentences_with_offsets(text)
    sent_to_ents = {s["sent_idx"]: [] for s in sentences}
    ent_to_sent: dict[str, dict] = {}
    for tid, ent in entities.items():
        for s in sentences:
            if ent["start"] >= s["start"] and ent["end"] <= s["end"]:
                sent_to_ents[s["sent_idx"]].append(ent)
                ent_to_sent[tid] = s
                break

    ner_records = []
    for s in sentences:
        s_ents = sorted(sent_to_ents[s["sent_idx"]], key=lambda x: (x["start"], -x["end"]))
        if s_ents:
            ner_records.append(
                {
                    "doc_id": doc_id,
                    "split": split,
                    "sent_idx": s["sent_idx"],
                    "sentence": s["text"].strip(),
                    "sent_start": s["start"],
                    "entities": [
                        {
                            "tid": e["tid"],
                            "text": e["text"],
                            "type": e["type"],
                            "native_label": e["native_label"],
                            "rel_start": e["start"] - s["start"],
                            "rel_end": e["end"] - s["start"],
                        }
                        for e in s_ents
                    ],
                }
            )

    def _build_pair_row(
        e1: dict, e2: dict, sent_obj: dict, brat_rel: str, clin_rel: str, arg_shape: str, arg_swapped: bool
    ) -> dict:
        s_start = sent_obj["start"]
        s_txt = sent_obj["text"]
        r1_s, r1_e = e1["start"] - s_start, e1["end"] - s_start
        r2_s, r2_e = e2["start"] - s_start, e2["end"] - s_start
        between_txt = s_txt[r1_e:r2_s]
        marked_sent = (
            s_txt[:r1_s]
            + f"[E1] {s_txt[r1_s:r1_e]} [/E1]"
            + s_txt[r1_e:r2_s]
            + f"[E2] {s_txt[r2_s:r2_e]} [/E2]"
            + s_txt[r2_e:]
        ).replace("\n", " ").strip()
        return {
            "doc_id": doc_id,
            "split": split,
            "sent_idx": sent_obj["sent_idx"],
            "e1_tid": e1["tid"],
            "e2_tid": e2["tid"],
            "e1_text": e1["text"],
            "e1_type": e1["type"],
            "e2_text": e2["text"],
            "e2_type": e2["type"],
            "between_text": between_txt.replace("\n", " ").strip(),
            "char_distance": r2_s - r1_e,
            "marked_sentence": marked_sent,
            "raw_sentence": s_txt.replace("\n", " ").strip(),
            "brat_rel": brat_rel,
            "arg_shape": arg_shape,
            "arg_swapped": arg_swapped,
            "gold_label": clin_rel,
        }

    # Track ALL annotated unordered pairs (R-lines AND * OVERLAP cliques) to forbid false NONEs
    all_annotated_unordered_pairs: set[frozenset[str]] = set()
    re_rows: list[dict] = []
    temporal_rows: list[dict] = []
    arg_shape_counter: Counter = Counter()

    # 1. Resolve and collect R-lines (T->T, T->E, E->T, E->E)
    pos_r_pairs: set[frozenset[str]] = set()
    for rtype, a1, a2, arg_shape in raw_r_lines:
        t1_id = _resolve_tid(a1)
        t2_id = _resolve_tid(a2)
        if t1_id == t2_id:
            continue
        pair_u = frozenset((t1_id, t2_id))
        all_annotated_unordered_pairs.add(pair_u)
        if t1_id not in ent_to_sent or t2_id not in ent_to_sent:
            continue
        s1, s2 = ent_to_sent[t1_id], ent_to_sent[t2_id]
        if s1["sent_idx"] != s2["sent_idx"]:
            continue
        e1, e2 = entities[t1_id], entities[t2_id]
        swapped = False
        effective_rtype = rtype
        if e1["start"] > e2["start"]:
            e1, e2 = e2, e1
            swapped = True
            if rtype == "BEFORE":
                effective_rtype = "AFTER"
            elif rtype == "AFTER":
                effective_rtype = "BEFORE"
        if e1["end"] > e2["start"]:
            continue  # skip nested overlapping spans
        if pair_u in pos_r_pairs:
            continue
        pos_r_pairs.add(pair_u)
        arg_shape_counter[arg_shape] += 1

        between_txt = s1["text"][e1["end"] - s1["start"] : e2["start"] - s1["start"]]
        clin_rel = _map_brat_relation_to_clinical(effective_rtype, e1["type"], e2["type"], between_txt)
        row = _build_pair_row(e1, e2, s1, effective_rtype, clin_rel, arg_shape, swapped)
        re_rows.append(row)
        if effective_rtype in ("BEFORE", "AFTER"):
            temporal_rows.append(row)

    # 2. Resolve `* OVERLAP` cliques (all unordered pairs within each clique)
    overlap_pairs_seen: set[frozenset[str]] = set()
    for stype, args in raw_star_cliques:
        resolved_tids = [_resolve_tid(a) for a in args]
        for i in range(len(resolved_tids)):
            for j in range(i + 1, len(resolved_tids)):
                t1_id, t2_id = resolved_tids[i], resolved_tids[j]
                if t1_id == t2_id:
                    continue
                pair_u = frozenset((t1_id, t2_id))
                all_annotated_unordered_pairs.add(pair_u)
                if pair_u in overlap_pairs_seen or pair_u in pos_r_pairs:
                    continue
                if t1_id not in ent_to_sent or t2_id not in ent_to_sent:
                    continue
                s1, s2 = ent_to_sent[t1_id], ent_to_sent[t2_id]
                if s1["sent_idx"] != s2["sent_idx"]:
                    continue
                e1, e2 = entities[t1_id], entities[t2_id]
                swapped = False
                if e1["start"] > e2["start"]:
                    e1, e2 = e2, e1
                    swapped = True
                if e1["end"] > e2["start"]:
                    continue
                overlap_pairs_seen.add(pair_u)
                row = _build_pair_row(e1, e2, s1, stype, "OVERLAP", "CLIQUE", swapped)
                temporal_rows.append(row)
                if overlap_policy == "include_as_class":
                    re_rows.append(row)

    # 3. Clean Negative (NONE) sampling: strictly exclude ALL annotated R-line and OVERLAP pairs
    doc_rng = random.Random(f"{seed}_{doc_id}")
    for s in sentences:
        s_ents = sorted(sent_to_ents[s["sent_idx"]], key=lambda x: x["start"])
        candidate_negs = []
        for i in range(len(s_ents)):
            for j in range(i + 1, len(s_ents)):
                e1, e2 = s_ents[i], s_ents[j]
                if e1["end"] > e2["start"]:
                    continue
                pair_u = frozenset((e1["tid"], e2["tid"]))
                if pair_u in all_annotated_unordered_pairs:
                    continue
                candidate_negs.append((e1, e2))
        if len(candidate_negs) > max_neg_per_sentence:
            candidate_negs = doc_rng.sample(candidate_negs, max_neg_per_sentence)
        for e1, e2 in candidate_negs:
            re_rows.append(_build_pair_row(e1, e2, s, "NONE", "NONE", "NONE", False))

    return {
        "ner_records": ner_records,
        "re_rows": re_rows,
        "temporal_rows": temporal_rows,
        "entities": entities,
        "event_to_tid": event_to_tid,
        "all_annotated_pairs_count": len(all_annotated_unordered_pairs),
        "arg_shape_counts": dict(arg_shape_counter),
    }


def ingest_maccrobat_gold(
    seed: int = 42,
    overlap_policy: str = "exclude_from_negatives",
    max_neg_per_sentence: int = 4,
) -> dict:
    """
    Extracts MACCROBAT2020 BRAT annotations into Gold NER & Sentence-Bounded Gold RE datasets.
    - Resolves all BRAT E->T event triggers before extracting R-lines (T->T, T->E, E->T, E->E) and `* OVERLAP`.
    - Strictly excludes all R and OVERLAP annotated pairs from NONE negative sampling (fixes C4).
    - Splits documents cleanly into 70% train (140) / 15% val (30) / 15% test (30) with zero leakage (fixes C5).
    """
    print("\n[2/4] Ingerindo Fonte 2: MACCROBAT2020 Human Gold Standard (200 casos BRAT, E->T resolvido)...")
    zip_candidates = [
        REPO_ROOT / "references" / "bibliografia_base_p3" / "MACCROBAT2018_Dataset" / "MACCROBAT2020.zip",
        REPO_ROOT / "references" / "bibliografia_base_p3" / "MACCROBAT2018_Dataset" / "MACCROBAT2018.zip",
    ]
    macc_dir = EXT_DIR / "maccrobat"
    macc_dir.mkdir(parents=True, exist_ok=True)
    chosen_zip = next((z for z in zip_candidates if z.exists()), None)
    if chosen_zip is None and not list(macc_dir.rglob("*.ann")):
        raise FileNotFoundError("MACCROBAT zip não encontrado em references/bibliografia_base_p3!")

    if not list(macc_dir.rglob("*.ann")) and chosen_zip is not None:
        with zipfile.ZipFile(chosen_zip, "r") as zf:
            zf.extractall(macc_dir)

    ann_files = sorted(macc_dir.rglob("*.ann"))
    doc_ids = [f.stem for f in ann_files]
    rng = random.Random(seed)
    shuffled_docs = doc_ids[:]
    rng.shuffle(shuffled_docs)
    n_total = len(shuffled_docs)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    train_docs = set(shuffled_docs[:n_train])
    val_docs = set(shuffled_docs[n_train : n_train + n_val])
    test_docs = set(shuffled_docs[n_train + n_val :])

    gold_ner_records = []
    gold_re_rows = []
    gold_temporal_rows = []
    entity_counter = Counter()
    rel_counter = Counter()
    brat_rel_counter = Counter()
    arg_shape_total = Counter()

    for ann_path in ann_files:
        txt_path = ann_path.with_suffix(".txt")
        if not txt_path.exists():
            continue
        doc_id = ann_path.stem
        if doc_id in train_docs:
            split = "train"
        elif doc_id in val_docs:
            split = "val"
        else:
            split = "test"
        text = txt_path.read_text(encoding="utf-8", errors="replace")
        ann_lines = ann_path.read_text(encoding="utf-8", errors="replace").splitlines()

        parsed = parse_brat_document(
            doc_id=doc_id,
            text=text,
            ann_lines=ann_lines,
            split=split,
            overlap_policy=overlap_policy,
            max_neg_per_sentence=max_neg_per_sentence,
            seed=seed,
        )
        gold_ner_records.extend(parsed["ner_records"])
        gold_re_rows.extend(parsed["re_rows"])
        gold_temporal_rows.extend(parsed["temporal_rows"])
        for ent in parsed["entities"].values():
            entity_counter[ent["type"]] += 1
        for row in parsed["re_rows"]:
            rel_counter[row["gold_label"]] += 1
            brat_rel_counter[row["brat_rel"]] += 1
        arg_shape_total.update(parsed["arg_shape_counts"])

    ner_out = PROC_DIR / "maccrobat_gold_ner.jsonl"
    with open(ner_out, "w", encoding="utf-8") as fh:
        for rec in gold_ner_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    re_df = pd.DataFrame(gold_re_rows)
    re_df.to_csv(PROC_DIR / "maccrobat_gold_re.csv", index=False)

    temp_df = pd.DataFrame(gold_temporal_rows)
    temp_df.to_csv(PROC_DIR / "maccrobat_gold_temporal.csv", index=False)

    summary = {
        "total_documents": len(ann_files),
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "test_documents": len(test_docs),
        "overlap_policy": overlap_policy,
        "max_neg_per_sentence": max_neg_per_sentence,
        "annotated_sentences": len(gold_ner_records),
        "entity_counts_by_type": dict(entity_counter),
        "total_gold_re_instances": len(re_df),
        "total_gold_temporal_instances": len(temp_df),
        "relation_counts_by_brat_label": dict(brat_rel_counter),
        "relation_counts_by_clinical_label": dict(rel_counter),
        "r_line_arg_shapes_extracted": dict(arg_shape_total),
        "split_re_counts": {k: int(v) for k, v in re_df["split"].value_counts().to_dict().items()},
    }
    (PROC_DIR / "maccrobat_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"  -> MACCROBAT Gold pronto: {len(ann_files)} casos (140 train / 30 val / 30 test) | "
        f"{sum(entity_counter.values()):,} entidades | {len(re_df):,} pares RE | {len(temp_df):,} pares temporais!"
    )
    return summary


def ingest_cabot_1906_cases() -> dict:
    """Parses Richard Cabot's 1906 Case Teaching in Medicine into narrative + teaching Q&A + diagnosis."""
    print("\n[3/4] Ingerindo Fonte 4: Richard Cabot 1906 — Case Teaching in Medicine (nlp2learn)...")
    src_csv = (
        REPO_ROOT / "references" / "bibliografia_base_p3" / "Cabot_1906_Clinical_Cases" / "case-teaching-cabot.csv"
    )
    dest_csv = EXT_DIR / "case-teaching-cabot.csv"
    dest_csv.write_bytes(src_csv.read_bytes())

    parsed_cases = []
    with open(src_csv, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            doc = (row.get("document") or "").strip()
            if len(doc) < 150:
                continue
            m_case = re.search(r"CASE\s+(\d+|[IVXLCDM]+)", doc, re.IGNORECASE)
            case_num = m_case.group(1) if m_case else str(idx)
            # Split clinical presentation from Cabot's numbered teaching questions ("1. What ...", "Diagnosis:")
            split_m = re.search(r"\n\s*(?:1\.\s+|Diagnosis\b|Questions?\b)", doc)
            if split_m and split_m.start() > 120:
                narrative = doc[: split_m.start()].strip()
                discussion = doc[split_m.start() :].strip()
            else:
                narrative = doc[: int(len(doc) * 0.7)].strip()
                discussion = doc[int(len(doc) * 0.7) :].strip()

            narrative_clean = re.sub(r"\s+", " ", narrative)
            discussion_clean = re.sub(r"\s+", " ", discussion)

            # Extract explicit diagnosis cues from Cabot's discussion when present
            diag_match = re.search(
                r"(?:Diagnosis|diagnosis)[:\s—-]+([A-Z][^.?\n]{3,75})",
                discussion_clean,
            )
            inferred_diag = diag_match.group(1).strip() if diag_match else ""

            parsed_cases.append(
                {
                    "case_id": f"CABOT_1906_{idx:03d}",
                    "cabot_number": case_num,
                    "year": 1906,
                    "source": "Cabot_1906_Harvard",
                    "case_text": narrative_clean,
                    "teaching_discussion": discussion_clean,
                    "recorded_diagnosis_hint": inferred_diag,
                    "char_len": len(narrative_clean),
                }
            )

    cabot_df = pd.DataFrame(parsed_cases)
    cabot_df.to_csv(PROC_DIR / "cabot_1906_structured.csv", index=False)
    stats = {
        "total_cabot_cases": len(cabot_df),
        "avg_narrative_chars": round(float(cabot_df["char_len"].mean()), 1) if len(cabot_df) else 0,
        "cases_with_explicit_diagnosis_hint": int((cabot_df["recorded_diagnosis_hint"] != "").sum()),
    }
    (PROC_DIR / "cabot_1906_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  -> Cabot 1906 estruturado: {len(cabot_df)} casos históricos prontos!")
    return stats


def build_canonical_biomedical_subgraph() -> dict:
    """
    Builds Fonte 3: Curated Canonical Biomedical T-Box (MeSH Concepts + Manually Curated Clinical Axioms + 1906 Diachronic Lexicon).
    Nota de proveniência (M5): os axiomas diagnósticos e contraindicações são uma curadoria manual inspirada em
    diretrizes clínicas padrão, MeSH e HPO (não uma importação automatizada do dump completo do PrimeKG/HPO).
    """
    print("\n[4/4] Construindo Fonte 3: T-Box Biomédica Canônica (MeSH Expandido + Axiomas Curados + Pontes 1906->2026)...")
    p1_gaz_path = REPO_ROOT / "project1" / "data" / "vocabularies" / "clinical_gazetteer.json"
    concepts = list(json.loads(p1_gaz_path.read_text(encoding="utf-8")))
    existing_ids = {c["id"] for c in concepts}

    # Expanded official MeSH concepts (medications, labs, anatomies, and diseases common in MultiCaRe & Cabot) to fix M4 catalog sparsity
    extra_mesh_concepts = [
        # Medications (DrugAdministration)
        {"id": "D001241", "canonical": "Aspirin", "category": "D02", "type": "DrugAdministration", "synonyms": ["aspirin", "acetylsalicylic acid", "asa"]},
        {"id": "D011239", "canonical": "Prednisolone", "category": "D04", "type": "DrugAdministration", "synonyms": ["prednisolone"]},
        {"id": "D011241", "canonical": "Prednisone", "category": "D04", "type": "DrugAdministration", "synonyms": ["prednisone"]},
        {"id": "D003520", "canonical": "Cyclophosphamide", "category": "D02", "type": "DrugAdministration", "synonyms": ["cyclophosphamide"]},
        {"id": "D007538", "canonical": "Isoniazid", "category": "D03", "type": "DrugAdministration", "synonyms": ["isoniazid", "inh"]},
        {"id": "D012293", "canonical": "Rifampin", "category": "D02", "type": "DrugAdministration", "synonyms": ["rifampin", "rifampicin"]},
        {"id": "D004995", "canonical": "Ethambutol", "category": "D02", "type": "DrugAdministration", "synonyms": ["ethambutol"]},
        {"id": "D011718", "canonical": "Pyrazinamide", "category": "D03", "type": "DrugAdministration", "synonyms": ["pyrazinamide"]},
        {"id": "D002439", "canonical": "Cefotaxime", "category": "D02", "type": "DrugAdministration", "synonyms": ["cefotaxime", "cefatoxime"]},
        {"id": "D000077548", "canonical": "Oxcarbazepine", "category": "D03", "type": "DrugAdministration", "synonyms": ["oxcarbazepine"]},
        {"id": "D014635", "canonical": "Valproic Acid", "category": "D02", "type": "DrugAdministration", "synonyms": ["valproic acid", "valproate"]},
        {"id": "D008687", "canonical": "Metformin", "category": "D02", "type": "DrugAdministration", "synonyms": ["metformin"]},
        {"id": "D006493", "canonical": "Heparin", "category": "D09", "type": "DrugAdministration", "synonyms": ["heparin", "lmwh", "enoxaparin"]},
        {"id": "D014859", "canonical": "Warfarin", "category": "D03", "type": "DrugAdministration", "synonyms": ["warfarin"]},
        {"id": "D007328", "canonical": "Insulin", "category": "D06", "type": "DrugAdministration", "synonyms": ["insulin"]},
        {"id": "D000658", "canonical": "Amoxicillin", "category": "D02", "type": "DrugAdministration", "synonyms": ["amoxicillin"]},
        {"id": "D014640", "canonical": "Vancomycin", "category": "D12", "type": "DrugAdministration", "synonyms": ["vancomycin"]},
        {"id": "D004110", "canonical": "Diltiazem", "category": "D03", "type": "DrugAdministration", "synonyms": ["diltiazem"]},
        {"id": "D009853", "canonical": "Omeprazole", "category": "D03", "type": "DrugAdministration", "synonyms": ["omeprazole", "ppi", "proton pump inhibitor"]},
        {"id": "D005665", "canonical": "Furosemide", "category": "D02", "type": "DrugAdministration", "synonyms": ["furosemide", "lasix"]},
        # Anatomy
        {"id": "D000005", "canonical": "Abdomen", "category": "A01", "type": "Anatomy", "synonyms": ["abdomen", "epigastrium", "left epigastrium", "right epigastrium", "abdominal"]},
        {"id": "D010179", "canonical": "Pancreas", "category": "A03", "type": "Anatomy", "synonyms": ["pancreas", "pancreatic", "pancreatic head", "pancreatic tail"]},
        {"id": "D013270", "canonical": "Stomach", "category": "A03", "type": "Anatomy", "synonyms": ["stomach", "gastric", "gastric wall"]},
        {"id": "D006321", "canonical": "Heart", "category": "A07", "type": "Anatomy", "synonyms": ["heart", "cardiac", "myocardium", "left ventricle", "mitral valve"]},
        {"id": "D008168", "canonical": "Lung", "category": "A04", "type": "Anatomy", "synonyms": ["lung", "lungs", "pulmonary", "right lung", "left lung"]},
        {"id": "D008099", "canonical": "Liver", "category": "A03", "type": "Anatomy", "synonyms": ["liver", "hepatic"]},
        {"id": "D007668", "canonical": "Kidney", "category": "A05", "type": "Anatomy", "synonyms": ["kidney", "kidneys", "renal"]},
        {"id": "D001921", "canonical": "Brain", "category": "A08", "type": "Anatomy", "synonyms": ["brain", "cerebral", "intracranial"]},
        {"id": "D013154", "canonical": "Spleen", "category": "A15", "type": "Anatomy", "synonyms": ["spleen", "splenic"]},
        {"id": "D004947", "canonical": "Esophagus", "category": "A03", "type": "Anatomy", "synonyms": ["esophagus", "esophageal"]},
        {"id": "D001065", "canonical": "Appendix", "category": "A03", "type": "Anatomy", "synonyms": ["appendix", "appendiceal"]},
        {"id": "D003106", "canonical": "Colon", "category": "A03", "type": "Anatomy", "synonyms": ["colon", "colonic", "large intestine"]},
        {"id": "D013909", "canonical": "Thorax", "category": "A01", "type": "Anatomy", "synonyms": ["thorax", "chest", "thoracic"]},
        {"id": "D034941", "canonical": "Upper Extremity", "category": "A01", "type": "Anatomy", "synonyms": ["arm", "upper extremity", "subclavian vein", "axillary vein"]},
        {"id": "D035002", "canonical": "Lower Extremity", "category": "A01", "type": "Anatomy", "synonyms": ["leg", "lower extremity", "thigh", "calf"]},
        # Labs & Biomarkers
        {"id": "D006454", "canonical": "Hemoglobin", "category": "D12", "type": "LabResult", "synonyms": ["hemoglobin", "haemoglobin", "hgb", "hb"]},
        {"id": "D002097", "canonical": "C-Reactive Protein", "category": "D12", "type": "LabResult", "synonyms": ["c-reactive protein", "crp"]},
        {"id": "D001799", "canonical": "Blood Sedimentation", "category": "E01", "type": "LabResult", "synonyms": ["erythrocyte sedimentation rate", "esr"]},
        {"id": "D002272", "canonical": "Carcinoembryonic Antigen", "category": "D12", "type": "LabResult", "synonyms": ["carcinoembryonic antigen", "cea"]},
        {"id": "D018393", "canonical": "CA-19-9 Antigen", "category": "D12", "type": "LabResult", "synonyms": ["ca 19-9", "ca19-9", "carbohydrate antigen 19-9"]},
        {"id": "D000681", "canonical": "Amylases", "category": "D08", "type": "LabResult", "synonyms": ["amylase", "serum amylase"]},
        {"id": "D008049", "canonical": "Lipase", "category": "D08", "type": "LabResult", "synonyms": ["lipase", "serum lipase"]},
        {"id": "D003404", "canonical": "Creatinine", "category": "D03", "type": "LabResult", "synonyms": ["creatinine", "serum creatinine"]},
        {"id": "D000418", "canonical": "Albumins", "category": "D12", "type": "LabResult", "synonyms": ["albumin", "serum albumin"]},
        {"id": "D005293", "canonical": "Ferritins", "category": "D12", "type": "LabResult", "synonyms": ["ferritin", "serum ferritin"]},
        {"id": "D014336", "canonical": "Troponin", "category": "D12", "type": "LabResult", "synonyms": ["troponin", "troponin i", "troponin t"]},
        {"id": "D015415", "canonical": "Fibrin Fibrinogen Degradation Products", "category": "D12", "type": "LabResult", "synonyms": ["d-dimer", "d dimer"]},
        {"id": "D006442", "canonical": "Glycated Hemoglobin", "category": "D12", "type": "LabResult", "synonyms": ["hba1c", "hemoglobin a1c", "glycosylated hemoglobin"]},
        {"id": "D007958", "canonical": "Leukocyte Count", "category": "E01", "type": "LabResult", "synonyms": ["white blood cell count", "wbc", "leukocyte count", "leukocytes"]},
        {"id": "D010975", "canonical": "Platelet Count", "category": "E01", "type": "LabResult", "synonyms": ["platelet count", "platelets", "plt"]},
        {"id": "D001794", "canonical": "Blood Pressure", "category": "E01", "type": "LabResult", "synonyms": ["blood pressure", "bp", "mean arterial blood pressure"]},
        {"id": "D006339", "canonical": "Heart Rate", "category": "E01", "type": "LabResult", "synonyms": ["heart rate", "hr", "pulse"]},
        {"id": "D001831", "canonical": "Body Temperature", "category": "E01", "type": "LabResult", "synonyms": ["temperature", "body temperature"]},
        # Additional Diseases common in MultiCaRe / Cabot (including out-of-original-T-Box conditions)
        {"id": "D001064", "canonical": "Appendicitis", "category": "C06", "type": "Diagnosis", "synonyms": ["appendicitis", "acute appendicitis"]},
        {"id": "D004715", "canonical": "Endometriosis", "category": "C13", "type": "Diagnosis", "synonyms": ["endometriosis", "appendiceal endometriosis"]},
        {"id": "D004443", "canonical": "Echinococcosis", "category": "C01", "type": "Diagnosis", "synonyms": ["hydatid cyst", "echinococcosis", "cardiac hydatid cyst"]},
        {"id": "D020246", "canonical": "Venous Thrombosis", "category": "C14", "type": "Diagnosis", "synonyms": ["venous thrombosis", "deep vein thrombosis", "dvt", "upper extremity deep vein thrombosis", "thoracic outlet syndrome"]},
        {"id": "D003560", "canonical": "Gastric Duplication Cyst", "category": "C06", "type": "Diagnosis", "synonyms": ["gastric duplication cyst", "gdc", "duplication cyst"]},
        {"id": "D019693", "canonical": "Hepatitis, Autoimmune", "category": "C06", "type": "Diagnosis", "synonyms": ["autoimmune hepatitis", "aih"]},
        {"id": "D008946", "canonical": "Mitral Valve Stenosis", "category": "C14", "type": "Diagnosis", "synonyms": ["mitral stenosis", "mitral valve stenosis", "bioprosthetic valve thrombosis"]},
        {"id": "D008223", "canonical": "Lymphoma", "category": "C04", "type": "Diagnosis", "synonyms": ["lymphoma", "non-hodgkin lymphoma", "hodgkin lymphoma"]},
        {"id": "D018805", "canonical": "Sepsis", "category": "C01", "type": "Diagnosis", "synonyms": ["sepsis", "septic shock", "bacteremia"]},
        {"id": "D002764", "canonical": "Cholecystitis", "category": "C06", "type": "Diagnosis", "synonyms": ["cholecystitis", "acute cholecystitis", "gallstones", "cholelithiasis"]},
        {"id": "D008103", "canonical": "Liver Cirrhosis", "category": "C06", "type": "Diagnosis", "synonyms": ["cirrhosis", "liver cirrhosis", "hepatic cirrhosis"]},
        {"id": "D001249", "canonical": "Asthma", "category": "C08", "type": "Diagnosis", "synonyms": ["asthma", "bronchial asthma"]},
        {"id": "D004827", "canonical": "Epilepsy", "category": "C10", "type": "Diagnosis", "synonyms": ["epilepsy", "seizure disorder"]},
        {"id": "D008180", "canonical": "Lupus Erythematosus, Systemic", "category": "C20", "type": "Diagnosis", "synonyms": ["systemic lupus erythematosus", "sle", "lupus"]},
        {"id": "D001172", "canonical": "Arthritis, Rheumatoid", "category": "C05", "type": "Diagnosis", "synonyms": ["rheumatoid arthritis"]},
    ]
    for ec in extra_mesh_concepts:
        if ec["id"] not in existing_ids:
            concepts.append(ec)
            existing_ids.add(ec["id"])

    # Curadoria manual de axiomas clínicos (baseada em diretrizes médicas, descritores MeSH e HPO; NÃO é importação automática do PrimeKG)
    canonical_triples = [
        # Pancreatic & GI
        ("D010195", "Pancreatitis", "HAS_CLASSIC_SYMPTOM", "D010146", "Abdominal Pain / Epigastric Pain", 0.94),
        ("D010195", "Pancreatitis", "HAS_CLASSIC_SYMPTOM", "D009325", "Nausea and Vomiting", 0.89),
        ("D010195", "Pancreatitis", "CONFIRMED_BY_EXAM", "D014057", "Computed Tomography (CT Abdomen)", 0.95),
        ("D010195", "Pancreatitis", "ELEVATES_BIOMARKER", "LOINC_1798-8", "Serum Amylase / Lipase", 0.97),
        ("D010182", "Pancreatic Cyst / Mucinous Neoplasm", "CONFIRMED_BY_EXAM", "D019160", "Endoscopic Ultrasound FNA (EUS-FNA)", 0.95),
        ("D010182", "Pancreatic Cyst / Mucinous Neoplasm", "ELEVATES_BIOMARKER", "D002272", "Carcinoembryonic Antigen (CEA)", 0.91),
        ("D010182", "Pancreatic Cyst / Mucinous Neoplasm", "TREATED_BY_PROCEDURE", "D010180", "Pancreatectomy / Surgical Resection", 0.93),
        ("D010437", "Peptic Ulcer / Gastric Hemorrhage", "HAS_CLASSIC_SYMPTOM", "D006471", "Hematemesis (Bloody Vomiting)", 0.95),
        ("D010437", "Peptic Ulcer / Gastric Hemorrhage", "HAS_CLASSIC_SYMPTOM", "D008551", "Melena (Black Tarry Stools)", 0.94),
        ("D010437", "Peptic Ulcer / Gastric Hemorrhage", "CONFIRMED_BY_EXAM", "D004724", "Upper GI Endoscopy", 0.96),
        ("D010437", "Peptic Ulcer / Gastric Hemorrhage", "CONTRAINDICATED_DRUG", "D000894", "NSAIDs / Aspirin", 0.98),
        # Infectious & Endocarditis & Tuberculosis
        ("D014397", "Tuberculosis", "HAS_CLASSIC_SYMPTOM", "D005334", "Persistent Fever & Night Sweats", 0.88),
        ("D014397", "Tuberculosis", "HAS_CLASSIC_SYMPTOM", "D015431", "Weight Loss / Cachexia", 0.85),
        ("D014397", "Tuberculosis", "TREATED_WITH_FIRST_LINE", "D007538", "Isoniazid (INH) + Rifampin + Ethambutol + Pyrazinamide", 0.99),
        ("D004696", "Infective Endocarditis", "HAS_CLASSIC_SYMPTOM", "D005334", "High Fever", 0.93),
        ("D004696", "Infective Endocarditis", "HAS_CLASSIC_SYMPTOM", "D006337", "Cardiac Systolic Murmur", 0.91),
        ("D004696", "Infective Endocarditis", "CONFIRMED_BY_EXAM", "D004452", "Echocardiography (Valve Vegetation)", 0.98),
        ("D004696", "Infective Endocarditis", "ELEVATES_BIOMARKER", "D002097", "C-Reactive Protein (CRP) & ESR", 0.90),
        ("D011014", "Pneumonia", "HAS_CLASSIC_SYMPTOM", "D004417", "Dyspnea & Productive Cough", 0.92),
        ("D011014", "Pneumonia", "CONFIRMED_BY_EXAM", "D013902", "Chest Radiography / Thoracic CT", 0.95),
        ("D014435", "Typhoid Fever (Enteric Fever)", "HAS_CLASSIC_SYMPTOM", "D005334", "Stepwise Fever & Splenomegaly", 0.90),
        # Cardiology & Vascular & Thromboembolism
        ("D009203", "Myocardial Infarction", "HAS_CLASSIC_SYMPTOM", "D002637", "Retrosternal Chest Pain", 0.95),
        ("D009203", "Myocardial Infarction", "CONFIRMED_BY_EXAM", "D004562", "Electrocardiogram (ECG) & Troponin", 0.98),
        ("D006333", "Heart Failure", "HAS_CLASSIC_SYMPTOM", "D004417", "Dyspnea & Peripheral Edema", 0.94),
        ("D006333", "Heart Failure", "CONFIRMED_BY_EXAM", "D004452", "Echocardiography & BNP", 0.96),
        ("D006333", "Heart Failure", "CONTRAINDICATED_DRUG", "D004110", "Diltiazem / Non-DHP Calcium Channel Blockers (in HFrEF)", 0.92),
        ("D011655", "Pulmonary Embolism", "HAS_CLASSIC_SYMPTOM", "D004417", "Acute Dyspnea & Tachycardia", 0.93),
        ("D011655", "Pulmonary Embolism", "CONFIRMED_BY_EXAM", "D014057", "CT Pulmonary Angiography (CTPA) & D-Dimer", 0.97),
        # Neurology & Oncology & Nephrology & Endocrine
        ("D020521", "Stroke (Cerebrovascular Accident)", "HAS_CLASSIC_SYMPTOM", "D006429", "Hemiparesis / Aphasia", 0.95),
        ("D020521", "Stroke (Cerebrovascular Accident)", "CONFIRMED_BY_EXAM", "D008279", "Brain MRI / Non-Contrast Head CT", 0.97),
        ("D005921", "Glomerulonephritis / Nephritis", "HAS_CLASSIC_SYMPTOM", "D011507", "Albuminuria / Proteinuria & Edema", 0.93),
        ("D005921", "Glomerulonephritis / Nephritis", "CONFIRMED_BY_EXAM", "D001706", "Urinalysis (Casts) & Renal Biopsy", 0.95),
        ("D000740", "Anemia", "HAS_CLASSIC_SYMPTOM", "D010167", "Pallor, Fatigue & Low Hemoglobin", 0.96),
        ("D000740", "Anemia", "CONFIRMED_BY_EXAM", "D001772", "Complete Blood Count (Hemoglobin / RBC)", 0.98),
        ("D003920", "Diabetes Mellitus", "HAS_CLASSIC_SYMPTOM", "D011141", "Polyuria, Polydipsia & Glycosuria", 0.93),
        ("D003920", "Diabetes Mellitus", "CONFIRMED_BY_EXAM", "D001786", "Fasting Blood Glucose & HbA1c", 0.98),
    ]

    # Diachronic 1906 -> 2026 Semantic Alignment Dictionary (for Cross-Century Experiment!)
    diachronic_1906_bridges = {
        "phthisis": ("D014397", "Tuberculosis", "Diagnosis"),
        "consumption": ("D014397", "Tuberculosis", "Diagnosis"),
        "dropsy": ("D004487", "Edema", "SymptomObservation"),
        "anasarca": ("D004487", "Edema", "SymptomObservation"),
        "apoplexy": ("D020521", "Stroke", "Diagnosis"),
        "bright's disease": ("D005921", "Glomerulonephritis", "Diagnosis"),
        "enteric fever": ("D014435", "Typhoid Fever", "Diagnosis"),
        "bloody vomiting": ("D006471", "Hematemesis", "SymptomObservation"),
        "black stools": ("D008551", "Melena", "SymptomObservation"),
        "tarry stools": ("D008551", "Melena", "SymptomObservation"),
        "sour stomach": ("D004415", "Dyspepsia", "SymptomObservation"),
        "albumen": ("D011507", "Albuminuria", "LabResult"),
        "sugar in urine": ("D006029", "Glycosuria", "LabResult"),
        "leucocytes": ("D007962", "Leukocyte Count (WBC)", "LabResult"),
        "red cells": ("D004912", "Erythrocyte Count (RBC)", "LabResult"),
        "systolic murmur at apex": ("D006337", "Heart Murmur", "SymptomObservation"),
        "liver dulness": ("D006529", "Hepatomegaly", "Finding"),
        "chlorosis": ("D018798", "Iron-Deficiency Anemia", "Diagnosis"),
        "digitalis": ("D004077", "Digoxin / Digitalis Glycosides", "DrugAdministration"),
        "quinin": ("D011803", "Quinine", "DrugAdministration"),
        "morphia": ("D009020", "Morphine", "DrugAdministration"),
        "calomel": ("D008630", "Mercurous Chloride (Historical Purgative)", "DrugAdministration"),
        "nitroglycerin": ("D005996", "Nitroglycerin", "DrugAdministration"),
    }

    tbox_payload = {
        "provenance": "Curadoria manual baseada em diretrizes clínicas padrão, MeSH (NLM) e HPO (não importação automática do PrimeKG).",
        "mesh_gazetteer_count": len(concepts),
        "canonical_triples_count": len(canonical_triples),
        "diachronic_bridges_count": len(diachronic_1906_bridges),
        "concepts": concepts,
        "canonical_triples": [
            {
                "head_id": h_id,
                "head_label": h_lbl,
                "relation": rel,
                "tail_id": t_id,
                "tail_label": t_lbl,
                "prior_weight": w,
                "source": "curated_manual_clinical_guidelines",
            }
            for (h_id, h_lbl, rel, t_id, t_lbl, w) in canonical_triples
        ],
        "diachronic_1906_to_2026": {
            k: {"mesh_id": v[0], "canonical": v[1], "type": v[2]}
            for k, v in diachronic_1906_bridges.items()
        },
    }
    out_json = EXT_DIR / "canonical_biomedical_tbox.json"
    out_json.write_text(json.dumps(tbox_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.DataFrame(tbox_payload["canonical_triples"]).to_csv(
        PROC_DIR / "canonical_tbox_edges.csv", index=False
    )
    print(
        f"  -> Subgrafo Canônico salvo: {len(concepts)} conceitos MeSH | {len(canonical_triples)} axiomas clínicos | {len(diachronic_1906_bridges)} pontes diacrônicas!"
    )
    return {
        "mesh_concepts": len(concepts),
        "canonical_triples": len(canonical_triples),
        "diachronic_bridges": len(diachronic_1906_bridges),
    }


def main():
    print("=" * 78)
    print("INGESTÃO UNIFICADA DAS 4 FONTES DE DADOS — PROJETO 3 (MC896 PLN 2026.2)")
    print("=" * 78)
    s1 = ingest_multicare_zenodo_duckdb(stratified_n=1000, seed=42)
    s2 = ingest_maccrobat_gold(seed=42)
    s3 = ingest_cabot_1906_cases()
    s4 = build_canonical_biomedical_subgraph()
    master_manifest = {
        "multicare": s1,
        "maccrobat_gold": s2,
        "cabot_1906": s3,
        "canonical_tbox": s4,
    }
    (PROC_DIR / "data_ingestion_manifest.json").write_text(
        json.dumps(master_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[OK] Todas as 4 fontes de dados ingeridas e auditadas com sucesso!")


if __name__ == "__main__":
    main()
