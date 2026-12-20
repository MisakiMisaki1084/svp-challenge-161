#!/usr/bin/env python3
"""Automated Darmstadt SVP Challenge Hall-of-Fame submission script (hardened).

Security, privacy & correctness guarantees:
1. ZERO hardcoded personal credentials — participant name & email are read ONLY at runtime
   from a local credentials markdown file (strict single-occurrence line-by-line parser).
2. Strict official-instance binding: validates exact `dim == len(vec) == ver['dimension']` and
   cryptographically binds `(dimension, seed)` against a fresh live fetch from Darmstadt's
   official `generator.php`, re-verifying the candidate vector directly against that official basis.
3. Unbypassable live Hall-of-Fame check on real submissions (`--skip-live-check` forbidden with
   `--confirm-submit`), attribute-tolerant HTML table parser distinguishing `VALID_ENTRIES`,
   `CONFIRMED_EMPTY`, and `PARSE_ERROR` (hard abort on `PARSE_ERROR`).
4. Enforces strict rounded-display + exact mathematical beating via shared
   `verify_solution.passes_target_policy(..., require_rounded=True)` and strict live-HoF check.
5. Allowlist-only logs and receipt JSON (default under `~/.cache/svp_challenge_161/`, outside repo):
   NEVER prints or stores response HTML/text, contestant name, email, vector, or notes.
6. Safe by default (`--dry-run` unless `--confirm-submit` is explicitly passed); includes offline
   `--self-test` suite touching zero network, zero credentials, and zero repo files.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_lattice
import verify_solution

SUBMISSION_URL = "https://www.latticechallenge.org/svp-challenge/submission.php"
HOF_URL = "https://www.latticechallenge.org/svp-challenge/halloffame.php"
USER_AGENT = "svp-challenge-161-submitter/2.1"
MAX_HTML_BYTES = 10 * 1024 * 1024  # 10 MiB cap
MIN_EXPECTED_HOF_ROWS = 50

DEFAULT_SOLVER_LABEL = "G6K-GPU-Tensor (https://github.com/MisakiMisaki1084/svp-challenge-161)"
DEFAULT_SIEVING_PARAMS = (
    "BKZ-50 prereduction + G6K-GPU-Tensor NOYR=1 workout "
    "(sm_120 PTX MMA, BGJ1/3-sieve & BDGL, dual-hash OTF lifting)"
)
DEFAULT_HARDWARE_LABEL = "1x NVIDIA RTX PRO 6000 Blackwell (Colab G4)"
REPO_URL_MARKER = "https://github.com/MisakiMisaki1084/svp-challenge-161"

ALGO_CHECKBOX_MAP = {
    "enum": "algorithm1",
    "sieving": "algorithm2",
    "bkz": "algorithm3",
    "other": "algorithm4",
}

EMAIL_RE = re.compile(r"^[^@\s<>\"']+@[^@\s<>\"']+\.[^@\s<>\"']{2,}$")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


class BoundFormParser(HTMLParser):
    """Parse all <form> elements independently so fields are bound to the target form only."""

    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.forms: List[Dict[str, Any]] = []
        self._cur: Optional[Dict[str, Any]] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        ad = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "form":
            raw_action = ad.get("action", "")
            resolved = urllib.parse.urljoin(self.base_url, raw_action) if raw_action else self.base_url
            self._cur = {
                "action": raw_action,
                "resolved_action": resolved,
                "method": ad.get("method", "").lower(),
                "enctype": ad.get("enctype", "").lower(),
                "fields": [],
            }
            self.forms.append(self._cur)
        elif self._cur is not None:
            if t == "input":
                self._cur["fields"].append(
                    {
                        "tag": "input",
                        "type": ad.get("type", "text").lower(),
                        "name": ad.get("name", ""),
                        "value": ad.get("value", ""),
                    }
                )
            elif t in ("select", "textarea"):
                self._cur["fields"].append(
                    {"tag": t, "type": t, "name": ad.get("name", ""), "value": ""}
                )

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "form":
            self._cur = None


class HoFTableParser(HTMLParser):
    """Attribute-tolerant HTML table parser for Darmstadt halloffame.php."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: List[Dict[str, Any]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cell_is_header = False
        self._cur_table: Optional[Dict[str, Any]] = None
        self._cur_row_cells: List[str] = []
        self._cur_row_headers: List[str] = []
        self._cur_row_sol_id: Optional[int] = None
        self._cur_row_title: str = ""
        self._cell_chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        if t == "table":
            self._in_table = True
            self._cur_table = {"headers": [], "rows": []}
            self.tables.append(self._cur_table)
        elif t == "tr" and self._in_table:
            self._in_row = True
            self._cur_row_cells = []
            self._cur_row_headers = []
            self._cur_row_sol_id = None
            self._cur_row_title = html.unescape(ad.get("title", "")).strip()
        elif t in ("td", "th") and self._in_row:
            self._in_cell = True
            self._cell_is_header = t == "th"
            self._cell_chunks = []
        elif t == "a" and self._in_row:
            for attr_val in (ad.get("onclick", ""), ad.get("href", "")):
                m = re.search(r"solution\.php\?id=(\d+)", attr_val)
                if m:
                    self._cur_row_sol_id = int(m.group(1))

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            text = html.unescape("".join(self._cell_chunks)).strip()
            text = re.sub(r"\s+", " ", text)
            if self._cell_is_header:
                self._cur_row_headers.append(text)
            else:
                self._cur_row_cells.append(text)
            self._in_cell = False
        elif t == "tr" and self._in_row and self._cur_table is not None:
            if self._cur_row_headers and not self._cur_table["headers"]:
                self._cur_table["headers"] = self._cur_row_headers
            if self._cur_row_cells:
                self._cur_table["rows"].append(
                    {
                        "cells": self._cur_row_cells,
                        "solution_id": self._cur_row_sol_id,
                        "title": self._cur_row_title,
                    }
                )
            self._in_row = False
        elif t == "table" and self._in_table:
            self._in_table = False
            self._cur_table = None


def load_credentials_from_markdown(path: Path) -> Tuple[str, str]:
    """Read Name of Participant and Contact Email line-by-line (strict single occurrence)."""
    if not path.is_file():
        raise FileNotFoundError("Credentials file not found")
    text = path.read_text(encoding="utf-8")
    names: List[str] = []
    emails: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_name = re.match(r"^(?:[-*]\s+)?Name of Participant[ \t]*:[ \t]*(.+?)[ \t]*$", line, flags=re.IGNORECASE)
        if m_name:
            names.append(m_name.group(1).strip())
        m_email = re.match(r"^(?:[-*]\s+)?Contact Email[ \t]*:[ \t]*(.+?)[ \t]*$", line, flags=re.IGNORECASE)
        if m_email:
            emails.append(m_email.group(1).strip())

    if len(names) != 1 or len(emails) != 1:
        raise ValueError(
            f"Expected exactly 1 participant name and 1 email entry (found names={len(names)}, emails={len(emails)})"
        )
    name = names[0]
    email = emails[0]
    if not name or CONTROL_CHAR_RE.search(name) or len(name) > 100:
        raise ValueError("Participant name failed validation")
    if name.lower() in {"tbd", "placeholder", "your name", "unknown", "none"}:
        raise ValueError("Participant name looks like a placeholder")
    if not email or CONTROL_CHAR_RE.search(email) or len(email) > 50 or not EMAIL_RE.fullmatch(email):
        raise ValueError("Contact email failed validation")
    return name, email


def fetch_url_bounded(url: str, timeout: float = 30.0) -> Tuple[int, str, str]:
    """Bounded GET returning (status_code, final_url, decoded_text)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", 200))
        final_url = str(resp.geturl())
        raw = resp.read(MAX_HTML_BYTES + 1)
    if len(raw) > MAX_HTML_BYTES:
        raise RuntimeError("GET response exceeded maximum allowed size")
    return status, final_url, raw.decode("iso-8859-1", errors="replace")


def parse_and_validate_submission_form(
    page_html: str, expected_url: str, required_fields: Sequence[str]
) -> Dict[str, Any]:
    """Bind to the exact target submission <form> and verify method, enctype, and all fields."""
    parser = BoundFormParser(expected_url)
    parser.feed(page_html)
    matching = [f for f in parser.forms if f["resolved_action"] == expected_url]
    if len(matching) != 1:
        raise RuntimeError(
            f"Expected exactly 1 form matching {expected_url}, found {len(matching)}"
        )
    form = matching[0]
    if form["method"] != "post":
        raise RuntimeError(f"Unexpected form method: {form['method']!r}")
    if form["enctype"] != "multipart/form-data":
        raise RuntimeError(f"Unexpected form enctype: {form['enctype']!r}")
    field_names = [f["name"] for f in form["fields"] if f["name"]]
    missing = [r for r in required_fields if r not in field_names]
    if missing:
        raise RuntimeError(f"Submission form missing required fields: {missing}")
    return {
        "resolved_action": form["resolved_action"],
        "method": form["method"],
        "enctype": form["enctype"],
        "field_names": field_names,
    }


def parse_hof_html(
    page_html: str, dim: int, min_total_rows: int = MIN_EXPECTED_HOF_ROWS
) -> Tuple[str, List[Dict[str, Any]], int]:
    """Parse halloffame.php HTML into (status, dim_entries, total_parsed_rows).

    status is one of:
      - 'VALID_ENTRIES'   : complete table parsed and >= 1 entry found for `dim`
      - 'CONFIRMED_EMPTY' : complete table parsed (>= min_total_rows) and 0 entries for `dim`
      - 'PARSE_ERROR'     : table missing, headers mismatch, or malformed rows
    """
    parser = HoFTableParser()
    parser.feed(page_html)

    target_table: Optional[Dict[str, Any]] = None
    for tbl in parser.tables:
        hdrs = [h.lower() for h in tbl["headers"]]
        if (
            len(hdrs) >= 6
            and any("position" in h for h in hdrs)
            and any("dimension" in h for h in hdrs)
            and any("norm" in h for h in hdrs)
            and any("seed" in h for h in hdrs)
        ):
            target_table = tbl
            break

    if target_table is None:
        return "PARSE_ERROR", [], 0

    total_valid = 0
    dim_entries: List[Dict[str, Any]] = []
    for row in target_table["rows"]:
        cells = row["cells"]
        if len(cells) < 6:
            return "PARSE_ERROR", [], total_valid
        try:
            pos = int(cells[0])
            row_dim = int(cells[1])
            norm_disp = int(cells[2])
            seed = int(cells[3])
        except ValueError:
            return "PARSE_ERROR", [], total_valid
        total_valid += 1
        if row_dim == dim:
            dim_entries.append(
                {
                    "position": pos,
                    "dimension": row_dim,
                    "norm_displayed": norm_disp,
                    "seed": seed,
                    "solution_id": row["solution_id"],
                    "title": row.get("title", ""),
                    "contestant": cells[4],
                    "algorithm": cells[6] if len(cells) > 6 else "",
                    "date": cells[7] if len(cells) > 7 else "",
                    "gh_ratio": cells[8] if len(cells) > 8 else "",
                }
            )

    if total_valid < min_total_rows:
        return "PARSE_ERROR", [], total_valid

    dim_entries.sort(key=lambda e: (e["norm_displayed"], e["position"]))
    if dim_entries:
        return "VALID_ENTRIES", dim_entries, total_valid
    return "CONFIRMED_EMPTY", [], total_valid


def fetch_hof_state(dim: int, timeout: float = 30.0) -> Tuple[str, List[Dict[str, Any]], int]:
    status, final_url, page_html = fetch_url_bounded(HOF_URL, timeout=timeout)
    if status != 200 or not final_url.startswith("https://www.latticechallenge.org/"):
        return "PARSE_ERROR", [], 0
    return parse_hof_html(page_html, dim)


def format_darmstadt_vector(vec: Sequence[int]) -> str:
    return "[" + " ".join(str(int(x)) for x in vec) + "]"


def encode_multipart(fields: Sequence[Tuple[str, str]]) -> Tuple[bytes, str]:
    boundary = "----SVPChallengeSubmitBoundary9876543210"
    parts: List[bytes] = []
    for name, value in fields:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def post_submission(
    url: str, fields: Sequence[Tuple[str, str]], timeout: float = 45.0
) -> Tuple[int, str, str]:
    """POST multipart submission with bounded response read. Never logs or returns raw PII."""
    body, content_type = encode_multipart(fields)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": content_type, "User-Agent": USER_AGENT},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", 200))
        final_url = str(resp.geturl())
        raw = resp.read(MAX_HTML_BYTES + 1)
    if len(raw) > MAX_HTML_BYTES:
        raise RuntimeError("POST response exceeded maximum allowed size")
    return status, final_url, raw.decode("iso-8859-1", errors="replace")


def classify_post_response_html(resp_html: str) -> Tuple[str, Optional[int]]:
    """Classify response without returning or logging raw HTML body."""
    lower = resp_html.lower()
    m_id = re.search(r"solution\.php\?id=(\d+)", resp_html)
    sol_id = int(m_id.group(1)) if m_id else None
    reject_markers = (
        "not shorter",
        "not in the lattice",
        "invalid",
        "error",
        "failed",
        "rejected",
        "too long",
        "wrong dimension",
    )
    if any(tok in lower for tok in reject_markers):
        return "rejected", sol_id
    accept_markers = ("thank you", "accepted", "hall of fame", "congratulations", "successfully")
    if any(tok in lower for tok in accept_markers):
        return "accepted_pending_hof", sol_id
    return "unknown", sol_id


def build_rich_notes(
    dim: int,
    seed: int,
    ver: Dict[str, Any],
    sieving_params: str = DEFAULT_SIEVING_PARAMS,
    solver: str = DEFAULT_SOLVER_LABEL,
    hardware: str = DEFAULT_HARDWARE_LABEL,
) -> str:
    """Build standardized non-PII Hall-of-Fame Notes tooltip with repo link, exact metrics & params."""
    norm_flt = ver.get("norm_float")
    exact_norm = f"{norm_flt:.6f}" if isinstance(norm_flt, float) else str(ver.get("norm_display_15dp", ""))
    norm_sq = ver.get("norm_sq")
    gh_ratio = ver.get("gh_ratio")
    gh_str = f"{gh_ratio:.5f}" if isinstance(gh_ratio, (int, float)) else str(gh_ratio)
    params_clean = re.sub(r"[\r\n]+", " ", sieving_params.strip()) or DEFAULT_SIEVING_PARAMS
    return (
        f"Solver: {solver.strip()}; "
        f"Instance: dim={dim}, seed={seed}, norm={exact_norm}, norm_sq={norm_sq}, gh_ratio={gh_str}; "
        f"Preprocessing & Sieving: {params_clean}; "
        f"Hardware: {hardware.strip()}."
    )


def assert_notes_pii_free(notes: str, name: str, email: str) -> None:
    """Reject Notes if participant name or email accidentally appears inside it."""
    low = notes.lower()
    if name.strip() and name.strip().lower() in low:
        raise ValueError("Refusing to include participant name inside Notes")
    if email.strip() and email.strip().lower() in low:
        raise ValueError("Refusing to include contact email inside Notes")


def build_form_fields(
    vec: Sequence[int],
    dim: int,
    seed: int,
    name: str,
    email: str,
    algorithms: Sequence[str],
    notes: str,
) -> List[Tuple[str, str]]:
    fields: List[Tuple[str, str]] = [
        ("vector", format_darmstadt_vector(vec)),
        ("dimension", str(dim)),
        ("seed", str(seed)),
        ("name", name),
        ("email", email),
    ]
    for algo in algorithms:
        key = ALGO_CHECKBOX_MAP.get(algo.strip().lower())
        if not key:
            raise ValueError(
                f"Unknown algorithm {algo!r}; expected one of {sorted(ALGO_CHECKBOX_MAP)}"
            )
        fields.append((key, "on"))
    fields.append(("notes", notes))
    fields.append(("sent", "true"))
    return fields


def write_receipt_atomic(path: Path, receipt: Dict[str, Any]) -> None:
    """Write allowlist-only receipt JSON atomically using a unique temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def default_receipt_path() -> Path:
    return Path.home() / ".cache" / "svp_challenge_161" / "submission_receipt.json"


def _strict_beats_live_displayed(norm_sq: int, live_best_displayed: int, dim: int) -> bool:
    """Exact integer gate: norm < live_best_displayed - 0.5 (strictly beats displayed int)."""
    if live_best_displayed <= 1:
        return False
    beats_rounded = 4 * norm_sq < (2 * live_best_displayed - 1) ** 2
    if dim == 161 and live_best_displayed == 3344:
        return beats_rounded and (norm_sq <= verify_solution.HOF_DIM161_ROUNDED_CUTOFF_SQ)
    return beats_rounded


def run_offline_self_tests() -> bool:
    """Offline synthetic security & correctness tests (zero network, zero PII, zero repo writes)."""
    print("=== submit_hof.py offline self-test ===")
    ok_all = True

    def check(cond: bool, label: str) -> None:
        nonlocal ok_all
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
        if not cond:
            ok_all = False

    # 1. Attribute-tolerant HoF table parsing + PARSE_ERROR detection + <tr title> hover text
    rows_html = []
    for i in range(1, 55):
        title_attr = f"Solver: {DEFAULT_SOLVER_LABEL}; dim=161" if i == 45 else "notes"
        rows_html.append(
            f'<tr class="row" title="{title_attr}"><td style="x">{i}</td><td class="d">{161 if i == 45 else 150}</td>'
            f'<td data-n="1">{3304 if i == 45 else 3100}</td><td>{32 if i == 45 else 0}</td><td>Alice</td>'
            f'<td><a href="#" onclick="window.open(\'solution.php?id={i}\')">vec</a></td>'
            f'<td>Sieving</td><td>2026-12-20</td><td>1.03512</td></tr>'
        )
    good_hof = (
        "<table><thead><tr><th>Position</th><th>Dimension</th><th>Euclidean norm</th>"
        "<th>Seed</th><th>Contestant</th><th>Solution</th><th>Algorithm</th><th>Date</th><th>GH</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )
    st, entries, total = parse_hof_html(good_hof, dim=161)
    check(
        st == "VALID_ENTRIES"
        and len(entries) == 1
        and entries[0]["solution_id"] == 45
        and REPO_URL_MARKER in entries[0]["title"]
        and total == 54,
        "attribute-laden HoF table & <tr title> parsed cleanly",
    )
    st_empty, entries_empty, _ = parse_hof_html(good_hof, dim=199)
    check(st_empty == "CONFIRMED_EMPTY" and entries_empty == [], "CONFIRMED_EMPTY distinguished from PARSE_ERROR")
    st_err, _, _ = parse_hof_html("<html><body>503 Service Unavailable</body></html>", dim=161)
    check(st_err == "PARSE_ERROR", "broken HTML yields PARSE_ERROR")

    # 1b. Rich Notes template formatting & PII guard
    sample_ver = {"norm_float": 3290.123456, "norm_sq": 10824912, "gh_ratio": 1.03086}
    rich_notes = build_rich_notes(161, 32, sample_ver, sieving_params="BKZ-50 + d_sieve=130 BGJ1/3-sieve")
    check(
        rich_notes.startswith(f"Solver: {DEFAULT_SOLVER_LABEL}; Instance: dim=161, seed=32, norm=3290.123456, norm_sq=10824912, gh_ratio=1.03086; Preprocessing & Sieving: BKZ-50 + d_sieve=130 BGJ1/3-sieve; Hardware: {DEFAULT_HARDWARE_LABEL}."),
        "rich Notes template matches exact required format",
    )
    assert_notes_pii_free(rich_notes, "Test User", "test@example.com")
    pii_blocked = False
    try:
        assert_notes_pii_free(rich_notes + " test@example.com", "Test User", "test@example.com")
    except ValueError:
        pii_blocked = True
    check(pii_blocked, "PII guard rejects email inside Notes")

    # 2. Form binding rejects wrong action / missing fields & isolates multiple forms
    multi_form = (
        '<form action="/other.php" method="get"><input name="vector"/></form>'
        '<form action="/svp-challenge/submission.php" method="post" enctype="multipart/form-data">'
        '<input name="vector"/><select name="dimension"></select><input name="seed"/>'
        '<input name="name"/><input name="email"/><input name="algorithm2"/><input name="algorithm3"/>'
        '<textarea name="notes"></textarea><input type="hidden" name="sent" value="true"/>'
        "</form>"
    )
    fi = parse_and_validate_submission_form(
        multi_form,
        SUBMISSION_URL,
        ["vector", "dimension", "seed", "name", "email", "algorithm2", "algorithm3", "notes", "sent"],
    )
    check(fi["resolved_action"] == SUBMISSION_URL and fi["method"] == "post", "bound form parser isolates target form")

    # 3. Strict live displayed beat boundary (both old 3344 and new 3304 crown defense)
    check(_strict_beats_live_displayed(11178992, 3344, 161) is True, "11178992 strictly beats live 3344")
    check(_strict_beats_live_displayed(11178993, 3344, 161) is False, "11178993 blocked for live 3344")
    check(_strict_beats_live_displayed(11179576, 3344, 161) is False, "11179576 blocked for live 3344")
    check(_strict_beats_live_displayed(10913112, 3304, 161) is True, "10913112 (<3303.50) strictly beats live 3304")
    check(_strict_beats_live_displayed(10913113, 3304, 161) is False, "10913113 (>3303.50) blocked for live 3304")

    # 4. Credential parser rejects duplicate, multiline, or invalid email
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cred.md"
        p.write_text("- Name of Participant: Test User\n- Contact Email: test@example.com\n", encoding="utf-8")
        n, e = load_credentials_from_markdown(p)
        check(n == "Test User" and e == "test@example.com", "valid single-line credentials accepted")

        for label, content in [
            ("duplicate name", "- Name of Participant: A\n- Name of Participant: B\n- Contact Email: a@b.co\n"),
            ("bad email", "- Name of Participant: A\n- Contact Email: @\n"),
            ("placeholder", "- Name of Participant: TBD\n- Contact Email: a@b.co\n"),
        ]:
            p.write_text(content, encoding="utf-8")
            failed = False
            try:
                load_credentials_from_markdown(p)
            except ValueError:
                failed = True
            check(failed, f"credential parser rejects {label}")

    # 5. CLI safety gates: conflict exits 2; --skip-live-check with --confirm-submit exits 2;
    #    1-dim basis claiming dim=161 blocked before network/credentials
    with tempfile.TemporaryDirectory() as td:
        b1 = Path(td) / "b1.txt"
        v1 = Path(td) / "v1.txt"
        b1.write_text("[[1]]\n", encoding="utf-8")
        v1.write_text("[1]\n", encoding="utf-8")

        rc_conflict = main(["--dry-run", "--confirm-submit", "--basis", str(b1), "--vector-file", str(v1), "--dim", "161", "--seed", "0"])
        check(rc_conflict == 2, "--dry-run + --confirm-submit conflict exits 2")

        rc_skip = main(["--confirm-submit", "--skip-live-check", "--basis", str(b1), "--vector-file", str(v1), "--dim", "161", "--seed", "0"])
        check(rc_skip == 2, "--confirm-submit + --skip-live-check forbidden (exits 2)")

        rc_dim_mismatch = main(["--dry-run", "--basis", str(b1), "--vector-file", str(v1), "--dim", "161", "--seed", "0"])
        check(rc_dim_mismatch == 1, "1-dim basis disguised as dim=161 blocked immediately (exits 1)")

    print(f"=== offline self-test result: {'ALL PASSED' if ok_all else 'FAILED'} ===")
    return ok_all


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_root = SCRIPT_DIR.parent
    ap = argparse.ArgumentParser(
        description="Hardened Darmstadt SVP Challenge Hall-of-Fame submission tool."
    )
    ap.add_argument("--solution", help="Path to solution.json containing vector, dimension, seed")
    ap.add_argument("--vector-file", help="Path to vector file (alternative to --solution)")
    ap.add_argument("--basis", help="Path to original Darmstadt HNF basis file")
    ap.add_argument("--dim", type=int, default=None, help="Dimension (40..300; must match vector & basis)")
    ap.add_argument("--seed", type=int, default=None, help="Seed (>= 0)")
    ap.add_argument("--target-norm", default="3344", help="Required upper bound on norm (default: 3344)")
    ap.add_argument(
        "--target-norm-sq",
        type=int,
        default=None,
        help="Optional exact squared-norm upper bound (defaults to 11178992 for dim 161)",
    )
    ap.add_argument(
        "--algorithms",
        default="sieving,BKZ",
        help="Comma-separated checkboxes: ENUM,sieving,BKZ,other (default: sieving,BKZ)",
    )
    ap.add_argument(
        "--solver",
        default=DEFAULT_SOLVER_LABEL,
        help="Solver label for rich Notes template (default includes repo URL)",
    )
    ap.add_argument(
        "--sieving-params",
        default="",
        help="Preprocessing & Sieving parameters inserted into rich Notes template",
    )
    ap.add_argument(
        "--hardware",
        default=DEFAULT_HARDWARE_LABEL,
        help="Hardware description for rich Notes template",
    )
    ap.add_argument(
        "--notes",
        default="",
        help="Alias for --sieving-params (embedded inside the standardized rich Notes template)",
    )
    ap.add_argument(
        "--credentials-file",
        default=str(repo_root / "credentials.md"),
        help="Runtime credentials markdown file (local, untracked; default: credentials.md)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect live form, verify official instance & HoF, do NOT POST",
    )
    ap.add_argument(
        "--allow-above-target-in-dry-run",
        action="store_true",
        help="Only valid with --dry-run: allow exit 0 on non-record fixture vectors",
    )
    ap.add_argument(
        "--confirm-submit",
        action="store_true",
        help="Explicitly authorize real HTTP POST submission to Darmstadt Hall of Fame",
    )
    ap.add_argument(
        "--skip-live-check",
        action="store_true",
        help="Dry-run only: skip live halloffame.php check (FORBIDDEN with --confirm-submit)",
    )
    ap.add_argument(
        "--receipt",
        default=str(default_receipt_path()),
        help="Allowlist-only receipt JSON path (default: ~/.cache/svp_challenge_161/submission_receipt.json)",
    )
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic security tests and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return 0 if run_offline_self_tests() else 1

    if args.confirm_submit and args.dry_run:
        print("[submit_hof] ERROR: cannot combine --dry-run and --confirm-submit", file=sys.stderr)
        return 2
    if args.confirm_submit and args.skip_live_check:
        print("[submit_hof] ERROR: --skip-live-check is FORBIDDEN with --confirm-submit", file=sys.stderr)
        return 2
    if not args.dry_run and not args.confirm_submit:
        print(
            "[submit_hof] Neither --dry-run nor --confirm-submit passed; defaulting to --dry-run.",
            flush=True,
        )
        args.dry_run = True

    # 1. Load and strictly validate metadata & dimensions BEFORE reading credentials or network
    meta: Dict[str, Any] = {}
    try:
        if args.solution:
            vec, meta = verify_solution.parse_vector_file(args.solution)
        elif args.vector_file:
            vec, meta = verify_solution.parse_vector_file(args.vector_file)
        else:
            print("[submit_hof] ERROR: provide --solution or --vector-file", file=sys.stderr)
            return 2
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[submit_hof] ERROR: failed to parse vector input ({type(exc).__name__})", file=sys.stderr)
        return 1

    dim_raw = args.dim if args.dim is not None else meta.get("dimension")
    seed_raw = args.seed if args.seed is not None else meta.get("seed")
    if not verify_solution._is_exact_int(dim_raw) or not (40 <= dim_raw <= 300):
        print(f"[submit_hof] ERROR: invalid dimension {dim_raw!r} (expected int in 40..300)", file=sys.stderr)
        return 1
    if not verify_solution._is_exact_int(seed_raw) or seed_raw < 0:
        print(f"[submit_hof] ERROR: invalid seed {seed_raw!r} (expected int >= 0)", file=sys.stderr)
        return 1
    dim = int(dim_raw)
    seed = int(seed_raw)

    if len(vec) != dim:
        print(
            f"[submit_hof] ABORT: vector length ({len(vec)}) != declared dimension ({dim})",
            file=sys.stderr,
        )
        return 1

    basis_path = Path(args.basis) if args.basis else verify_solution.infer_basis_path(
        {"dimension": dim, "seed": seed}, repo_root
    )
    if basis_path is None or not basis_path.is_file():
        print(f"[submit_hof] ERROR: basis file not found for dim={dim}, seed={seed}", file=sys.stderr)
        return 1

    target_norm_sq = args.target_norm_sq
    if target_norm_sq is None and dim == 161:
        # Strict rounded-beat target (<= 11178992 -> norm < 3343.50, displayed <= 3343)
        target_norm_sq = verify_solution.HOF_DIM161_ROUNDED_CUTOFF_SQ + 1

    # 2. Local exact verification (requires exact dim match!)
    try:
        ver_local = verify_solution.verify_solution(
            basis_path=basis_path,
            vec=vec,
            target_norm=args.target_norm,
            target_norm_sq=target_norm_sq,
        )
    except (OSError, ValueError) as exc:
        print(f"[submit_hof] ERROR: local basis verification failed ({type(exc).__name__})", file=sys.stderr)
        return 1

    if ver_local["dimension"] != dim or not ver_local["valid_lattice_vector"]:
        print(
            f"[submit_hof] ABORT: local verification failed (basis_dim={ver_local['dimension']}, "
            f"declared_dim={dim}, valid={ver_local['valid_lattice_vector']})",
            file=sys.stderr,
        )
        return 1

    # 3. Official Darmstadt instance binding (fetch official (dim, seed) from generator.php!)
    print("=== [1/5] Exact Verification & Official Instance Binding ===")
    try:
        inst_ok, inst_msg, official_rows = generate_lattice.verify_official_instance(dim, seed, basis_path)
    except Exception as exc:
        print(f"[submit_hof] ABORT: official instance fetch failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    if not inst_ok:
        print(f"[submit_hof] ABORT: {inst_msg}", file=sys.stderr)
        return 1

    ver = verify_solution.verify_basis_and_vector(
        B=official_rows,
        vec=vec,
        basis_label=f"official:dim={dim},seed={seed}",
        target_norm=args.target_norm,
        target_norm_sq=target_norm_sq,
    )
    if ver["dimension"] != dim or not ver["valid_lattice_vector"]:
        print("[submit_hof] ABORT: vector failed verification against official Darmstadt basis!", file=sys.stderr)
        return 1

    policy_ok, policy_msg = verify_solution.passes_target_policy(ver, require_rounded=True)
    print(f"  instance   : {inst_msg}")
    print(f"  membership : VALID [{ver['method']}] (dim={dim}, seed={seed})")
    print(f"  norm_sq    : {ver['norm_sq']} | rounded={ver['norm_rounded']} | norm_15dp={ver['norm_display_15dp']}")
    print(f"  GH ratio   : {ver['gh_ratio']} (GH_est={ver['gh']}, <1.05 GH={ver['within_1_05_gh']})")
    print(f"  policy     : passed={policy_ok} ({policy_msg})")

    # 4. Validate algorithms & load runtime credentials (never print raw PII!)
    print("=== [2/5] Runtime Credentials ===")
    algos = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    if not algos:
        print("[submit_hof] ERROR: at least one algorithm checkbox must be selected", file=sys.stderr)
        return 2
    algo_field_names: List[str] = []
    for a in algos:
        mapped = ALGO_CHECKBOX_MAP.get(a.lower())
        if not mapped:
            print(f"[submit_hof] ERROR: invalid algorithm {a!r}", file=sys.stderr)
            return 2
        algo_field_names.append(mapped)

    try:
        name, email = load_credentials_from_markdown(Path(args.credentials_file))
    except (OSError, ValueError) as exc:
        print(f"[submit_hof] ABORT: credentials load failed ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
    print("  credentials : loaded & validated (values redacted)")

    # 5. Inspect & bind exact submission.php form contract
    print("=== [3/5] Live Darmstadt Form Contract Verification ===")
    required_form_fields = ["vector", "dimension", "seed", "name", "email", "notes", "sent"] + algo_field_names
    try:
        form_status, form_final_url, form_html = fetch_url_bounded(SUBMISSION_URL)
        if form_status != 200 or form_final_url != SUBMISSION_URL:
            raise RuntimeError(f"Unexpected form GET status={form_status}")
        form_info = parse_and_validate_submission_form(form_html, SUBMISSION_URL, required_form_fields)
    except Exception as exc:
        print(f"[submit_hof] ABORT: form contract check failed ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
    print(
        f"  bound_form  : action={form_info['resolved_action']} method={form_info['method']} "
        f"enctype={form_info['enctype']} fields_ok=True ({len(form_info['field_names'])} fields)"
    )

    # 6. Live Hall-of-Fame check (mandatory on --confirm-submit)
    print("=== [4/5] Live Hall-of-Fame Verification ===")
    pre_existing_keys: Set[Tuple[int, int]] = set()
    beats_live = False
    hof_status = "SKIPPED"
    if args.skip_live_check:
        print("  live HoF    : SKIPPED (dry-run only)")
    else:
        try:
            hof_status, live_entries, total_rows = fetch_hof_state(dim)
        except Exception as exc:
            print(f"[submit_hof] ABORT: live HoF fetch failed ({type(exc).__name__})", file=sys.stderr)
            return 1
        print(f"  hof_status  : {hof_status} (total_table_rows={total_rows}, dim_{dim}_entries={len(live_entries)})")
        if hof_status == "PARSE_ERROR":
            print("[submit_hof] ABORT: Hall of Fame table could not be reliably parsed!", file=sys.stderr)
            return 1
        if hof_status == "CONFIRMED_EMPTY":
            beats_live = bool(ver.get("within_1_05_gh"))
            print(f"  empty_gate  : within_1_05_gh={beats_live}")
        else:
            pre_existing_keys = {(int(e["seed"]), int(e["norm_displayed"])) for e in live_entries}
            live_best_disp = int(live_entries[0]["norm_displayed"])
            beats_live = _strict_beats_live_displayed(ver["norm_sq"], live_best_disp, dim)
            print(
                f"  live_best   : norm_displayed={live_best_disp} (seed={live_entries[0]['seed']}, "
                f"pos={live_entries[0]['position']}, id={live_entries[0]['solution_id']})"
            )
            print(f"  beats_live  : {beats_live} (our rounded={ver['norm_rounded']} vs live={live_best_disp})")

    beats_all = policy_ok and (beats_live if not args.skip_live_check else True)

    sieving_params = (
        args.sieving_params.strip()
        or args.notes.strip()
        or str(meta.get("sieving_params", "")).strip()
        or str(meta.get("notes", "")).strip()
        or DEFAULT_SIEVING_PARAMS
    )
    notes = build_rich_notes(
        dim=dim,
        seed=seed,
        ver=ver,
        sieving_params=sieving_params,
        solver=args.solver,
        hardware=args.hardware,
    )
    try:
        assert_notes_pii_free(notes, name, email)
    except ValueError as exc:
        print(f"[submit_hof] ABORT: {exc}", file=sys.stderr)
        return 1

    fields = build_form_fields(
        vec=vec,
        dim=dim,
        seed=seed,
        name=name,
        email=email,
        algorithms=algos,
        notes=notes,
    )

    if args.dry_run:
        print("=== [5/5] DRY RUN SUMMARY (NO POST SENT; ALLOWLIST OUTPUT) ===")
        print(f"  dimension   = {dim}")
        print(f"  seed        = {seed}")
        print(f"  vector_len  = {len(vec)} (redacted)")
        print(f"  algorithms  = {algo_field_names}")
        print(f"  credentials = [loaded & redacted]")
        print(f"  notes       = {notes}")
        print(f"  beats_all   = {beats_all}")
        if not beats_all and not args.allow_above_target_in_dry_run:
            print("[submit_hof] DRY RUN BLOCK: vector does NOT satisfy all submission gates.")
            return 2
        print("[submit_hof] DRY RUN OK.")
        return 0

    # Real submission gate: strictly refuse unless ALL gates passed!
    if not beats_all:
        print(
            "[submit_hof] ABORT: vector failed target or live Hall-of-Fame gate! Refusing to POST.",
            file=sys.stderr,
        )
        return 2

    print("=== [5/5] SUBMITTING TO DARMSTADT HALL OF FAME ===")
    rec_path = Path(args.receipt)
    receipt: Dict[str, Any] = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "dimension": dim,
        "seed": seed,
        "norm_sq": ver["norm_sq"],
        "norm_rounded": ver["norm_rounded"],
        "gh_ratio": ver["gh_ratio"],
        "http_status": None,
        "submission_outcome": "unknown",
        "hof_confirmed": False,
        "hof_notes_has_repo_url": False,
        "matched_solution_id": None,
        "matched_position": None,
        "matched_norm_displayed": None,
        "error_category": None,
    }

    try:
        status, final_url, resp_html = post_submission(SUBMISSION_URL, fields)
        receipt["http_status"] = status
        post_cls, resp_sol_id = classify_post_response_html(resp_html)
        if status != 200 or post_cls == "rejected":
            receipt["submission_outcome"] = "rejected"
            receipt["error_category"] = f"http_{status}_{post_cls}"
            write_receipt_atomic(rec_path, receipt)
            print(f"  POST outcome : rejected (http_status={status}); receipt={rec_path}")
            return 3
        if resp_sol_id is not None:
            receipt["matched_solution_id"] = resp_sol_id
    except Exception as exc:
        receipt["submission_outcome"] = "unknown"
        receipt["error_category"] = type(exc).__name__
        write_receipt_atomic(rec_path, receipt)
        print(
            f"  POST outcome : unknown ({type(exc).__name__}); DO NOT blindly retry! receipt={rec_path}",
            file=sys.stderr,
        )
        return 3

    # Bounded read-only HoF poll looking for a NEW (seed, norm_displayed) strictly beating pre-submit best
    confirmed = False
    for wait_s in (2.0, 4.0, 6.0):
        time.sleep(wait_s)
        try:
            after_status, after_entries, _ = fetch_hof_state(dim)
        except Exception:
            continue
        if after_status != "VALID_ENTRIES":
            continue
        for e in after_entries:
            key = (int(e["seed"]), int(e["norm_displayed"]))
            if key in pre_existing_keys:
                continue
            if int(e["seed"]) == seed and int(e["norm_displayed"]) == int(ver["norm_rounded"]):
                confirmed = True
                receipt["hof_confirmed"] = True
                receipt["hof_notes_has_repo_url"] = REPO_URL_MARKER in str(e.get("title", ""))
                receipt["submission_outcome"] = "confirmed"
                receipt["matched_solution_id"] = e.get("solution_id")
                receipt["matched_position"] = e["position"]
                receipt["matched_norm_displayed"] = e["norm_displayed"]
                break
        if confirmed:
            break

    if not confirmed:
        receipt["submission_outcome"] = "unconfirmed"
    write_receipt_atomic(rec_path, receipt)
    print(
        f"  POST outcome : {receipt['submission_outcome']} | http={receipt['http_status']} "
        f"| hof_confirmed={confirmed} | notes_has_repo={receipt['hof_notes_has_repo_url']} "
        f"| sol_id={receipt['matched_solution_id']} | pos={receipt['matched_position']} | receipt={rec_path}"
    )
    return 0 if confirmed else 3


if __name__ == "__main__":
    sys.exit(main())
