#!/usr/bin/env python3
"""
Freeze a byte-exact snapshot of the Artificial Analysis Omniscience leaderboard
and emit a provenance manifest.

Purpose: the source page carries NO publication date in its payload. Without a
dated snapshot + content hash, every number in the paper is unfalsifiable.

Usage:
    python code/freeze_aa_omniscience.py            # parse existing snapshot
    python code/freeze_aa_omniscience.py --fetch    # re-download first

Outputs (all under data/):
    raw/aa_omniscience_<date>.html      byte-exact response body
    frozen/aa_omniscience_<date>.json   parsed model records
    frozen/aa_omniscience_<date>.csv    flat table
    frozen/manifest_<date>.json         provenance + integrity checks
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

URL = "https://artificialanalysis.ai/evaluations/omniscience"
ROOT = Path(__file__).resolve().parent.parent
DATE = "2026-10-27"
# Access timestamp, UTC, taken from the saved file's mtime.
STAMP = "2026-10-27T020813Z"
RAW = ROOT / "data" / "raw" / f"aa_omniscience_{STAMP}.html"
PROBE = ROOT / "data" / "raw" / "probe_2nd_fetch_2026-10-27T021010Z.html"
EVIDENCE = ROOT / "data" / "raw"      # byte-exact artefacts: html, json, manifest
DERIVED = ROOT / "data" / "frozen"    # tidy table for analysis

# Marker that precedes the RSC-embedded JSON array. Quotes are backslash-escaped
# inside the payload, so this literal only matches the escaped form.
MARKER = '[{\\"id\\":'


def fetch(path: Path) -> dict:
    """Download the page and record the transport-level facts we rely on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl", "-sS", "-o", str(path),
        "-w", "%{http_code} %{size_download} %{time_total}",
        "-A", "Mozilla/5.0 (reproducibility-audit)",
        URL,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()
    code, size, elapsed = out[0], int(out[1]), float(out[2])
    if code != "200":
        sys.exit(f"fetch failed: HTTP {code}")
    return {"http_status": int(code), "bytes_downloaded": size,
            "elapsed_s": round(elapsed, 3)}


def parse(path: Path) -> tuple[list, dict]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    idx = raw.find(MARKER)
    if idx == -1:
        # Fail loudly. A markup change must never look like an empty leaderboard.
        sys.exit(
            "FATAL: RSC JSON anchor not found.\n"
            f"  anchor   : {MARKER!r}\n"
            f"  searched : {path}\n"
            f"  bytes    : {len(raw)}\n"
            "The page markup changed. Do NOT treat this as zero models -- "
            "re-inspect the HTML and update MARKER."
        )

    # Unescape only from the marker onward, then let raw_decode stop at the
    # array's closing bracket. Trailing RSC markup is ignored.
    unescaped = raw[idx:].replace('\\"', '"').replace("\\\\", "\\")
    records, _ = json.JSONDecoder().raw_decode(unescaped)

    if not isinstance(records, list):
        sys.exit(f"FATAL: expected a JSON list at the anchor, got {type(records).__name__}")
    if len(records) == 0:
        sys.exit(
            "FATAL: anchor parsed to an EMPTY list.\n"
            "This is almost certainly a parser/markup mismatch, not an empty "
            "leaderboard. Refusing to write a zero-row snapshot."
        )

    # The DOM label "N of M models" is the only place the catalogue size appears.
    dom_label = None
    for line in raw.split("<span"):
        if " of " in line and "models</span>" in line:
            dom_label = line.split(">", 1)[1].split("<", 1)[0].strip()
            break

    return records, {
        "payload_offset_bytes": idx,
        "records_in_payload": len(records),
        "records_with_omniscience": sum(
            1 for r in records if isinstance(r, dict) and r.get("omniscienceBreakdown")
        ),
        "dom_model_count_label": dom_label,
        "dom_label_occurrences": raw.count(dom_label) if dom_label else 0,
        "index_version_strings": sorted(
            {tok for tok in raw.replace('"', " ").split() if tok.startswith("v4.")}
        ),
    }


def integrity(records: list) -> dict:
    """Recompute AA's published identity. Any deviation means the payload is not
    internally consistent and no downstream number can be trusted."""
    worst, checked = 0.0, 0
    p_values, skipped = [], []

    for r in records:
        bd = r.get("omniscienceBreakdown") or {}
        oi, acc, hr = r.get("omniscience"), bd.get("accuracy"), bd.get("hallucinationRate")
        if None in (oi, acc, hr) or acc == 1:
            skipped.append(r.get("slug"))
            continue
        implied = (acc - oi / 100) / (1 - acc)
        worst = max(worst, abs(implied - hr))
        checked += 1

        att = bd.get("attemptRate")
        if att is not None:
            p_values.append(att - acc - hr * (1 - acc))

    return {
        "identity": "HR == (Acc - OI/100) / (1 - Acc)",
        "models_checked": checked,
        "models_skipped": skipped,
        "max_abs_deviation": worst,
        "passes_1e-9": worst < 1e-9,
        "p_definition": "p = attemptRate - Acc - HR*(1-Acc)",
        "p_n": len(p_values),
        "p_min": min(p_values) if p_values else None,
        "p_max": max(p_values) if p_values else None,
        "p_any_negative": any(v < 0 for v in p_values),
    }


def canonical_hash(records: list) -> str:
    """Hash the DATA, not the delivery.

    The page is re-deployed frequently: two fetches 20 minutes apart differed in
    7,793 bytes of Next.js chunk hashes while all 27 records were identical. A
    raw-body hash therefore changes for reasons that have nothing to do with the
    numbers, so it cannot be the dataset's identity. This hash is stable under
    build churn and changes only if a published number moves.
    """
    canon = json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def flatten(records: list) -> list[dict]:
    rows = []
    for r in records:
        bd = r.get("omniscienceBreakdown") or {}
        rows.append({
            "slug": r.get("slug"),
            "name": r.get("name"),
            "creator": (r.get("creator") or {}).get("slug"),
            "release_date": r.get("releaseDate"),
            "is_open_weights": r.get("isOpenWeights"),
            "parameters": r.get("parameters"),
            "active_params": r.get("activeParams"),
            "omniscience_index": r.get("omniscience"),
            "accuracy": bd.get("accuracy"),
            "hallucination_rate": bd.get("hallucinationRate"),
            "attempt_rate": bd.get("attemptRate"),
            "price_1m_input": r.get("price1mInputTokens"),
            "price_1m_output": r.get("price1mOutputTokens"),
        })
    return rows


def compare_probe(records: list, data_hash: str) -> dict | None:
    """If a second fetch was archived, report whether the DATA moved.

    Separates two failure modes that a single hash conflates: the site being
    re-deployed (harmless, common) versus a published number changing (fatal to
    any citation). Only the second invalidates the paper.
    """
    probe = PROBE
    if not probe.exists():
        return None
    probe_records, _ = parse(probe)
    by_slug = {r["slug"]: r for r in records}
    moved = []
    for r in probe_records:
        old = by_slug.get(r.get("slug"))
        if old is None:
            moved.append({"slug": r.get("slug"), "change": "added"})
            continue
        for field in ("omniscience",):
            if old.get(field) != r.get(field):
                moved.append({"slug": r["slug"], "field": field,
                              "was": old.get(field), "now": r.get(field)})
        ob = old.get("omniscienceBreakdown") or {}
        nb = r.get("omniscienceBreakdown") or {}
        for field in ("accuracy", "hallucinationRate", "attemptRate"):
            if ob.get(field) != nb.get(field):
                moved.append({"slug": r["slug"], "field": field,
                              "was": ob.get(field), "now": nb.get(field)})
    return {
        "probe_path": str(probe.relative_to(ROOT)),
        "probe_body_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
        "body_bytes_differ": RAW.read_bytes() != probe.read_bytes(),
        "records_identical": not moved,
        "canonical_data_sha256_unchanged": canonical_hash(probe_records) == data_hash,
        "value_changes": moved,
        "note": "A differing body with identical published values indicates build "
                "or chunk churn across a redeploy, not a data change; the two "
                "hashes above are compared directly.",
    }


def field_inventory(records: list) -> dict:
    """Report every key that appears, and how often it is null or absent.

    The artifact is evidence, so nothing is dropped: a field that is null for
    most rows is reported, not cleaned away. Reviewers ask "which fields came
    back null" and this answers it without re-parsing the HTML.
    """
    keys = sorted({k for r in records for k in r})
    out = {}
    for k in keys:
        present = [r for r in records if k in r]
        null = sum(1 for r in present if r[k] is None)
        out[k] = {
            "present": len(present),
            "null": null,
            "absent": len(records) - len(present),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="re-download before parsing")
    ap.add_argument("--expect-n", type=int, default=None,
                    help="abort if the row count differs (guards silent shrinkage)")
    args = ap.parse_args()

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    DERIVED.mkdir(parents=True, exist_ok=True)
    transport = fetch(RAW) if args.fetch else {
        "http_status": "cached",
        "bytes_downloaded": RAW.stat().st_size,
    }

    body = RAW.read_bytes()
    records, structure = parse(RAW)

    if args.expect_n is not None and len(records) != args.expect_n:
        sys.exit(f"FATAL: expected {args.expect_n} records, parsed {len(records)}")

    rows = flatten(records)

    # Evidence (byte-exact, one record per model) stays in data/raw alongside the
    # HTML; the tidy table is derived and lives in data/frozen.
    json_path = EVIDENCE / f"aa_omniscience_{DATE}.json"
    csv_path = DERIVED / f"aa_omniscience_{DATE}.csv"
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    checks = integrity(records)
    manifest = {
        "source_url": URL,
        "access_datetime_utc": "2026-10-27T02:08:13Z",
        "retrieval_method": "curl, no headless browser (page is server-rendered)",
        "user_agent": "Mozilla/5.0 (reproducibility-audit)",
        "http_transport": transport,
        "raw_body": {
            "path": str(RAW.relative_to(ROOT)),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        },
        "derived": {
            "json": str(json_path.relative_to(ROOT)),
            "json_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
            "csv": str(csv_path.relative_to(ROOT)),
            "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "n_models": len(records),
            "canonical_data_sha256": canonical_hash(records),
        },
        "structure": structure,
        "integrity_checks": checks,
        "field_inventory": field_inventory(records),
        "caveats": [
            "Source page exposes no publication date; only the index version string. "
            "Cite the retrieval date and the hash, never a 'as of <month>' claim.",
            "isOpenWeights and parameters disagree for 2 rows (kimi-k3-1-pro, mistral-large-4): "
            "parameter counts are published but the flag is false. Any 'open-weight' subset "
            "is n=10; 'disclosed parameter count' is n=12. Do not conflate them.",
            "price1mOutputTokens is 0 for locally-runnable models and null for muse-wonder-full; "
            "guard log(price) and state the denominator (n=25).",
            "All 27 rows were released 2026-07-15..2026-10-26 (103 days; 24 of 27 on or after 2026-09-01). "
            "This is a frontier cross-section, not a panel. No trend or drift claims.",
            "The label '27 of 588 models' is server-rendered (13 occurrences in the HTML, inside "
            "a role=combobox span). The number also appears once as an RSC field "
            "{\"placeholderTotalCount\":588} -- a field whose own name declares it a placeholder. "
            "Quote the label verbatim at most once, attributed; do not derive a percentage, do not "
            "write 'of which', and do not state what the denominator counts. 588 is a UI-component "
            "field, not a field of any model record.",
            "Raw-body sha256 is NOT a stable dataset identity: the page is re-deployed often "
            "and chunk hashes change. Cite canonical_data_sha256.",
        ],
    }
    stability = compare_probe(records, manifest["derived"]["canonical_data_sha256"])
    if stability:
        manifest["stability_probe"] = stability
    manifest_path = EVIDENCE / f"manifest_{DATE}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps({k: manifest[k] for k in ("raw_body", "derived", "structure")}, indent=2))
    print("\nINTEGRITY")
    print(json.dumps(checks, indent=2))
    print(f"\nmanifest -> {manifest_path}")


if __name__ == "__main__":
    main()
