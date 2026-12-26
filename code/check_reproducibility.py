#!/usr/bin/env python3
"""
Clean-room reproducibility check.

Copies only the analysis code and the frozen input into an empty directory,
runs the pipeline there, and compares every produced file byte-for-byte against
the live data/derived/. Writes nothing into the live tree.

Why a clean room rather than "run it twice in place":
  * it does not depend on file locks, mtimes, or the order anyone ran things;
  * it catches a spreadsheet round-trip (Excel rewrites quoting, line endings
    and float formatting while the file still parses and still looks right);
  * it proves the artefacts on disk are what the committed code produces from
    the committed input, not merely that two runs agreed.

Exit code 0 = every artefact reproduced exactly. Non-zero = drift.

Usage:
    python code/check_reproducibility.py            # verify
    python code/check_reproducibility.py --keep     # keep the temp tree for diffing
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "frozen" / "aa_omniscience_2026-10-27.csv"
LIVE = ROOT / "data" / "derived"
FROZEN = ROOT / "data" / "frozen"
BACKUP = ROOT / "data" / "backup"

# Expected hashes of the frozen inputs. A frozen file that changes is a far more
# serious event than a derived file that drifts: it invalidates every downstream
# artefact, the recorded input_sha256, and the word "frozen" itself. Checked on
# every run so a stray Save from a spreadsheet is caught immediately.
FROZEN_EXPECTED = {
    "aa_omniscience_2026-10-27.csv":
        "6a680c177ffaf6a3068f9aaf11f83c78a771521c9f62284a9a01e01be19ebad4",
    "aa_omniscience_public_questions_2026-10-27T033231Z.csv":
        "1e04603dafa3bd0d16d8151f07a5eb74c43d90c3a85d2fca120da2359174d02f",
}

# Order matters: rank_gaps_canonical.csv is an input to the grid cross-check,
# and the grid tables read the canonical gap table.
PIPELINE = [
    "analysis_rank_stability.py",
    "rank_gap_table.py",
    "analysis_grid_resolution.py",
    "analysis_openweight_subset.py",
    "comparator_inversions.py",
]

# Files that are inputs to the paper but not regenerable here (no producer in
# the pipeline above, or produced by a script outside this check).
# Empty by design: a stray file in data/derived/ must fail rather than be
# ignored, because an ignore list lets the orphan scan pass on a tree that would
# ship the very file it skipped.
NOT_CHECKED = set()

# Editor/spreadsheet debris. These are not data drift: they are artefacts of
# somebody having a file open, and they would ship inside the artifact. They are
# reported separately and force a distinct exit code, because a clean rebuild
# that still leaves a .~lock file behind is not a clean artifact -- and a bare
# "PASS" would read as all-clear.
LOCK_PATTERNS = (".~lock.", "~$")


def is_lock(name: str) -> bool:
    return any(name.startswith(p) or p in name for p in LOCK_PATTERNS)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_lf(path: Path) -> str:
    """Hash with line endings normalised to LF.

    pandas writes CRLF on Windows and LF elsewhere, so a raw byte comparison is
    platform-dependent: the same scripts on Linux would report every artefact as
    drift while the data is identical. Comparing both raw and normalised
    separates "content changed" from "written on a different OS".
    """
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def pick_interpreter() -> str:
    """Prefer an interpreter that can import the scientific stack.

    Candidates, in order: the running interpreter, whatever ``python`` resolves to
    on PATH, and the standard Windows install locations built from environment
    variables. No machine-specific paths are written into this file, because it
    ships inside the artifact.
    """
    cands = [sys.executable]
    for name in ("python", "python3"):
        p = shutil.which(name)
        if p:
            cands.append(p)
    for env in ("LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)"):
        base = os.environ.get(env)
        if not base:
            continue
        for rel in ("Programs/Python/Python313/python.exe",
                    "Python313/python.exe"):
            cands.append(str(Path(base) / rel))

    seen = set()
    for cand in cands:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if not Path(cand).exists():
            continue
        ok = subprocess.run([cand, "-c", "import numpy, pandas, scipy"],
                            capture_output=True).returncode == 0
        if ok:
            return cand
    sys.exit("FATAL: no interpreter with numpy/pandas/scipy found")



def check_manuscript_slugs():
    """Every model name quoted in the manuscript must exist in the derived table.

    A hand-typed slug one edit away from a real one is the failure mode this
    catches: it renders correctly, names a model that does not exist, and no
    numeric check would notice. Returns None when no manuscript is present
    (the artifact checkout), so the check is skipped rather than failed.
    """
    import difflib
    import re

    tex = sorted((ROOT / "paper").rglob("*.tex"))
    if not tex:
        return None
    table = ROOT / "data" / "derived" / "model_metrics.csv"
    if not table.exists():
        return None
    with open(table, encoding="utf-8") as fh:
        known = {r["slug"] for r in csv.DictReader(fh)}

    bad = []
    for f in tex:
        text = f.read_text(encoding="utf-8")
        for tok in sorted(set(re.findall(r"\\texttt\{([^}]*)\}", text))):
            if "/" in tok or tok.endswith((".csv", ".py", ".json", ".md", ".tex")) or tok in known:
                continue
            near = difflib.get_close_matches(tok, known, n=1, cutoff=0.8)
            if near:
                bad.append((f.name, tok, near[0]))
    return bad



def check_availability_count():
    """The availability sentence states how many derived artefacts there are.

    A hand-typed constant describing a machine-checked quantity drifts every time
    the machine side moves: it has gone 25 -> 26 -> 27 across this project, each
    time lagging the directory. Parse it and compare. Returns None when there is
    no manuscript to read (the artifact checkout).
    """
    import re

    main = ROOT / "paper" / "main.tex"
    derived = ROOT / "data" / "derived"
    if not main.exists() or not derived.exists():
        return None
    m = re.search(r"rebuilds all (\d+)\s+(?:derived\s+)?artefacts",
                  main.read_text(encoding="utf-8"))
    if not m:
        # The manuscript exists but the sentence is gone. Skipping silently here
        # is how this check died once already: the prose was reworded, the pattern
        # stopped matching, and the assertion quietly stopped checking anything.
        return ("not found", None)
    stated = int(m.group(1))
    actual = len([p for p in derived.iterdir() if p.is_file()])
    return None if stated == actual else (stated, actual)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the temp tree")
    ap.add_argument("--from-backup", action="store_true",
                    help="build the clean room from data/backup/ instead of data/frozen/. "
                         "Use while a frozen file is open in an editor: the live input is "
                         "unstable, the backup is not, so the comparison stays meaningful.")
    args = ap.parse_args()

    inp = (BACKUP / INPUT.name) if args.from_backup else INPUT
    if not inp.exists():
        sys.exit(f"FATAL: input missing: {inp}")
    if not LIVE.is_dir():
        sys.exit(f"FATAL: live derived directory missing: {LIVE}")

    # 1. frozen inputs must be byte-identical to what was published
    frozen_bad = []
    for name, want in FROZEN_EXPECTED.items():
        f = FROZEN / name
        if not f.exists():
            frozen_bad.append((name, "MISSING"))
            continue
        got = sha(f)
        if got != want:
            frozen_bad.append((name, f"{got[:12]}... != {want[:12]}..."))

    # 2. a lock on a frozen file is a leading indicator: the hash is still good
    #    now, but somebody has it open and one Save breaks every downstream hash
    frozen_locks = sorted(p.name for p in FROZEN.iterdir() if p.is_file() and is_lock(p.name))

    # 3. a backup is only a recovery path if it is still correct. An unverified
    #    backup is a second unverified copy, and it rots silently.
    backup_notes = []
    recorded = {}
    bj = BACKUP / "BACKUP.json"
    if bj.exists():
        try:
            recorded = json.loads(bj.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001 - any parse failure is the finding
            backup_notes.append(f"BACKUP.json unreadable: {e}")
    else:
        backup_notes.append("BACKUP.json missing")

    for name, want in FROZEN_EXPECTED.items():
        b = BACKUP / name
        if not b.exists():
            backup_notes.append(f"{name}: no backup")
            continue
        if sha(b) != want:
            backup_notes.append(f"{name}: backup DIFFERS from expected")
        # Pin the chain at both ends: the hash in BACKUP.json must agree with the
        # one compiled into this check. Without this, a backup can match its own
        # manifest while both have drifted away from the value the code trusts.
        rec = (recorded.get(name) or {}).get("expected")
        if rec and rec != want:
            backup_notes.append(
                f"{name}: BACKUP.json expected {rec[:12]}... != check's {want[:12]}...")

    # --- report, in order of severity, then decide -------------------------
    if frozen_bad:
        for name, why in frozen_bad:
            print(f"CRITICAL  : frozen file changed or missing: {name} ({why})")

    if frozen_locks:
        print("CRITICAL  : editor lock file(s) inside data/frozen/ ->")
        for n in frozen_locks:
            print(f"            {n}")
        print("            The frozen input is OPEN IN A SPREADSHEET. Close it WITHOUT")
        print("            saving. A single Save rewrites quoting and line endings and")
        print("            invalidates every downstream hash.")
        print("            NOTE: any hash of this file taken now is PROVISIONAL. The")
        print("            freeze cannot be verified until the document is closed.")

    # Reported on EVERY run, not only when something is already wrong: computing
    # it inside the failure branch makes a broken recovery path silent until a
    # lock happens to exist, which is a check that finds a problem and discards it.
    if backup_notes:
        print("RECOVERY  : backup problem ->")
        for n in backup_notes:
            print(f"            {n}")
        print("            The recovery path is broken. Repair it before relying on it.")
    else:
        print("RECOVERY  : verified byte-identical backup in data/backup/")

    if frozen_bad or backup_notes:
        print("\nverdict   : FAIL (frozen chain broken)")
        return 3
    if frozen_locks and not args.from_backup:
        print("\nverdict   : FAIL (frozen input at risk -- not yet altered)")
        return 4
    if frozen_locks:
        print("            (live frozen input is open; comparing against the backup instead)")

    py = pick_interpreter()
    tmp = Path(tempfile.mkdtemp(prefix="cleanroom_"))
    try:
        (tmp / "code").mkdir()
        (tmp / "data" / "frozen").mkdir(parents=True)
        (tmp / "data" / "derived").mkdir()
        shutil.copy2(inp, tmp / "data" / "frozen" / inp.name)

        for script in PIPELINE:
            src = ROOT / "code" / script
            if not src.exists():
                print(f"SKIP  {script} (not present)")
                continue
            shutil.copy2(src, tmp / "code" / script)
            r = subprocess.run([py, str(tmp / "code" / script)],
                               cwd=tmp, capture_output=True, text=True)
            status = "ok" if r.returncode == 0 else f"FAILED rc={r.returncode}"
            print(f"run   {script:36} {status}")
            if r.returncode != 0:
                print((r.stderr or r.stdout)[-1500:])

        produced = sorted(p for p in (tmp / "data" / "derived").iterdir() if p.is_file())
        print(f"\nproduced in clean room: {len(produced)} files\n")

        drift, missing, eol_only, ok = [], [], [], 0
        for p in produced:
            live = LIVE / p.name
            if not live.exists():
                missing.append(p.name)
                continue
            if sha(p) == sha(live):
                ok += 1
            elif sha_lf(p) == sha_lf(live):
                eol_only.append(p.name)
            else:
                drift.append(p.name)

        # artefacts in the live tree with no producer
        produced_names = {p.name for p in produced}
        extra = sorted(f.name for f in LIVE.iterdir()
                       if f.is_file() and f.name not in produced_names
                       and f.name not in NOT_CHECKED)
        locks = [n for n in extra if is_lock(n)]
        orphans = [n for n in extra if not is_lock(n)]


        print(f"input     : {inp.relative_to(ROOT)}"
              f"{'  (BACKUP -- live input unstable)' if args.from_backup else ''}")
        print(f"platform  : {sys.platform}  (artefacts written with "
              f"{'CRLF' if sys.platform.startswith('win') else 'LF'} line endings)")
        print(f"identical : {ok}/{len(produced)}")
        if eol_only:
            print(f"EOL-only  : {len(eol_only)} (same content, different line endings) "
                  f"-> {eol_only}")
        if drift:
            print(f"DRIFT     : {len(drift)} -> {drift}")
        if missing:
            print(f"MISSING   : {len(missing)} -> {missing}")
        if orphans:
            print(f"ORPHAN    : {len(orphans)} (in live, no producer here) -> {orphans}")

        if locks or orphans:
            print(f"\nHYGIENE   : {len(locks) + len(orphans)} item(s) in data/derived/ "
                  f"that should not ship")
            if locks:
                print("            lock files: close WITHOUT saving, then delete "
                      "(docs/05-data-provenance.md 7.3)")
            if orphans:
                print("            orphans   : no producer in this pipeline; delete or move out")

        count_bad = check_availability_count()
        if count_bad:
            stated, actual = count_bad
            if actual is None:
                print("\nAVAILABILITY: no 'rebuilds all N artefacts' sentence found "
                      "in paper/main.tex -- the count is unverified.")
            else:
                print(f"\nAVAILABILITY: sentence says {stated} artefacts, "
                      f"data/derived/ holds {actual}.")

        slug_bad = check_manuscript_slugs()
        if slug_bad:
            print(f"\nMANUSCRIPT: {len(slug_bad)} model name(s) absent from model_metrics.csv:")
            for fn, tok, near in slug_bad:
                print(f"            {fn}: {tok!r} -- did you mean {near!r}?")

        # 0 = clean, 1 = data drift/missing, 2 = artifact hygiene only
        if drift or missing or slug_bad or count_bad:
            verdict, code = "FAIL (drift)", 1
        elif locks or orphans:
            verdict, code = "FAIL (hygiene)", 2
        else:
            verdict, code = "PASS", 0
        print(f"\nverdict   : {verdict}")
        return code
    finally:
        if args.keep:
            print(f"\ntemp tree kept: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
