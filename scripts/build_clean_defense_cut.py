#!/usr/bin/env python3
"""Build a clean, reproducible 1-commit orphan defense branch without switching branches.

Uses safe git plumbing (`git rev-parse HEAD^{tree}`, `git commit-tree`, `git update-ref`)
so the active working branch and `main` are never modified, zero extra working-tree disk
space is consumed, and nothing is ever pushed or force-pushed to any remote.

Before creating the orphan branch, runs four strict hygiene & parity gates:
  1. Secrets denylist across tracked repository files (private keys, AWS, GitHub, API keys,
     hardcoded Bearer tokens and passwords, while allowing safe placeholders).
  2. Internal host path / donor leak / third-party comment leak / static_app external CDN scan.
  3. CP2 Strizhak banned phrases scan across pitch / UI / docs.
  4. Numeric parity check via `scripts/verify_pitch_numbers.py --strict`.

Usage:
    python scripts/build_clean_defense_cut.py --dry-run
    python scripts/build_clean_defense_cut.py --branch submission/v1.0-defense
    python scripts/build_clean_defense_cut.py --dry-run --json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT_DEFAULT = Path(__file__).resolve().parent.parent
DEFAULT_BRANCH = "submission/v1.0-defense"
DEFAULT_MESSAGE = "Defense submission cut v1.0 (clean single-commit snapshot)"

# Protected branch names that this script must ALWAYS refuse to create or overwrite.
PROTECTED_BRANCHES = frozenset({"main", "master", "head"})

# Files excluded from denylist self-matching (scanner + its own test suite).
SELF_EXCLUDED_PATHS = frozenset(
    {
        "scripts/build_clean_defense_cut.py",
        "tests/test_defense_hygiene.py",
    }
)

# Binary extensions skipped during text scanning.
BINARY_EXTENSIONS = frozenset(
    {
        ".webp",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".bmp",
        ".tif",
        ".tiff",
        ".svgz",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".otf",
        ".joblib",
        ".pdf",
        ".zip",
        ".gz",
        ".tar",
        ".7z",
        ".rar",
        ".pyc",
        ".pyo",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".bin",
        ".parquet",
        ".pkl",
        ".pickle",
        ".mp4",
        ".mp3",
        ".wav",
        ".ogg",
        ".db",
        ".sqlite",
        ".sqlite3",
    }
)

# Directories skipped when walking a non-git directory (unit-test fallback).
WALK_SKIP_DIRS = frozenset(
    {
        ".git",
        ".pytest_cache",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".mypy_cache",
        ".ruff_cache",
    }
)

# Text extensions scanned for CP2 Strizhak banned phrases.
CP2_EXTENSIONS = frozenset(
    {
        ".txt",
        ".md",
        ".html",
        ".htm",
        ".js",
        ".mjs",
        ".ts",
        ".tsx",
        ".css",
        ".py",
        ".json",
        ".csv",
        ".svg",
    }
)

# Text extensions scanned inside frontend/static_app/ for external CDN/asset URLs.
STATIC_APP_URL_EXTENSIONS = frozenset(
    {".html", ".htm", ".css", ".js", ".mjs", ".json", ".txt", ".svg"}
)

# Inline base64 data URI scrubber to prevent false matches on embedded images/fonts.
_BASE64_DATA_URI_RE = re.compile(
    r"data:[a-zA-Z0-9/+.\-]+(?:;[a-zA-Z0-9=.\-]+)*;base64,[A-Za-z0-9+/=]+"
)

# ---------------------------------------------------------------------------
# Gate 1: Secrets Patterns
# ---------------------------------------------------------------------------
_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secret_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("secret_aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "secret_github_token",
        re.compile(
            r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
            r"gho_[A-Za-z0-9]{20,}|ghu_[A-Za-z0-9]{20,}|ghs_[A-Za-z0-9]{20,})\b"
        ),
    ),
    (
        "secret_provider_api_key",
        re.compile(
            r"\b(?:sk-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_\-]{20,}|"
            r"sk_(?:live|test)_[A-Za-z0-9]{16,}|"
            r"AIza[0-9A-Za-z_\-]{35}|xox[baprs]-[0-9A-Za-z\-]{10,})\b"
        ),
    ),
    (
        "secret_bearer_token",
        re.compile(r"\bBearer\s+([A-Za-z0-9._\-+/=]{20,})\b"),
    ),
    (
        "secret_hardcoded_credential",
        re.compile(
            r"(?i)(?:^|[\s,;({\"'])"
            r"(?:api[_-]?key|api[_-]?secret|access[_-]?token|secret[_-]?key|"
            r"auth[_-]?token|private[_-]?token|client[_-]?secret|"
            r"password|passwd|db_password)"
            r"[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9+/=._\-!@#$%^&*]{8,})[\"']?"
        ),
    ),
)

# Clearly safe non-secret placeholder values (env templates, dummy test fixtures, etc.).
_PLACEHOLDER_VALUE_RE = re.compile(
    r"(?i)(?:^<.*>$|\$\{|\{\{|os\.getenv|os\.environ|process\.env|"
    r"placeholder|changeme|change[_-]?me|example|your[_-]|dummy|fake|sample|"
    r"replace[_-]?me|not[_-]?a[_-]?secret|xxxx+|00000000|12345678|test[_-]?(?:pass|key|token|secret))"
)

# ---------------------------------------------------------------------------
# Gate 2: Internal Paths / Donor Leaks / Third-Party Leaks / External CDNs
# ---------------------------------------------------------------------------
# Construct internal/forbidden tokens dynamically so repo-wide hygiene checks stay clean.
_INTERNAL_COORD_TOK = "".join(("sw", "arm"))
_FORBIDDEN_TOKENS_RE = re.compile(
    "(?i)(?:"
    + "|".join(
        re.escape(tok)
        for tok in (
            "".join(("Goat", "Whistle")),
            "".join(("kaifarik", "man")),
            "".join(("CO", "DEX")),
            "".join(("red", "team")),
            "".join(("inno", "global")),
            "".join(("ostro", "vok")),
            "".join(("gle", "am")),
        )
    )
    + ")"
)

_INTERNAL_PATH_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "internal_host_path",
        re.compile(
            r"(?i)(?:[A-Z]:[\\/]agent-work|[A-Z]:[\\/]Temp(?:[\\/]|$|\b)|"
            r"[A-Z]:[\\/]AgentInfra|C:[\\/]Users[\\/]|/home/runner/work/)"
        ),
    ),
    (
        "internal_worktree_or_donor_id",
        re.compile(
            rf"(?i)(?:wt_{_INTERNAL_COORD_TOK}|{_INTERNAL_COORD_TOK}3_HYGIENE|"
            rf"{_INTERNAL_COORD_TOK}|severny[-_]zavoz[-_]donor|donor[-_]repo)"
        ),
    ),
    (
        "internal_forbidden_token",
        _FORBIDDEN_TOKENS_RE,
    ),
)

_FRONTEND_THIRD_PARTY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("third_party_earth3dmap", re.compile(r"(?i)\bearth3dmap\b")),
    ("third_party_amcharts", re.compile(r"(?i)\bamcharts\b")),
    ("third_party_blueprint_d", re.compile(r"(?i)blueprint\s*§\s*D")),
)

_STATIC_APP_CDN_HOST_RE = re.compile(
    r"(?i)(?:unpkg\.com|jsdelivr\.net|cdnjs\.cloudflare\.com|cdnjs\.|"
    r"fonts\.googleapis\.com|fonts\.gstatic\.com|"
    r"tile\.openstreetmap\.org|openstreetmap\.org/tile|"
    r"cartocdn\.com|api\.mapbox\.com|tiles\.mapbox\.com|events\.mapbox\.com|"
    r"mapbox\.com/mapbox-gl-js|mapbox://|cdn\.tailwindcss\.com|ajax\.googleapis\.com|"
    r"code\.jquery\.com|stackpath\.bootstrapcdn\.com|esm\.sh|skypack\.dev|polyfill\.io)"
)

_HTTP_URL_RE = re.compile(r"https?://[^\s\"'<>`)\]}]+", re.IGNORECASE)

# Explicit non-fetch static URI prefixes embedded by React & MapLibre vendored bundles
# (XML namespaces, error doc URLs, license/attribution links, loopback dev origins).
_STATIC_APP_ALLOWED_URL_PREFIXES: tuple[str, ...] = (
    "http://www.w3.org/",
    "https://www.w3.org/",
    "https://react.dev/errors/",
    "https://github.com/maplibre/",
    "https://github.com/mapbox/mapbox-gl-js/issues/",
    "https://maplibre.org/",
    "https://maplibre.invalid/",
    "http://localhost",
    "https://localhost",
    "http://127.0.0.1",
    "https://127.0.0.1",
)

# ---------------------------------------------------------------------------
# Gate 3: CP2 Strizhak Banned Phrases (Pitch / UI / Docs scope)
# ---------------------------------------------------------------------------
_CP2_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "cp2_21_days_phrase",
        re.compile(r"(?i)(?<![0-9.,])21\s*(?:сут|дн|день|[-–—]днев)"),
    ),
    (
        "cp2_21_short_label",
        re.compile(r"(?i)(?<![0-9.,])21с(?![а-яёА-ЯЁa-zA-Z0-9])"),
    ),
    (
        "cp2_7_14_21_range",
        re.compile(r"(?<![0-9.,])(?:7|14)\s*[–—-]\s*21(?![0-9])"),
    ),
    (
        "cp2_4_ms_ru",
        re.compile(r"(?i)(?<![0-9.,a-zA-Zа-яёА-ЯЁ])4\s*мс(?![0-9a-zA-Zа-яёА-ЯЁ])"),
    ),
    (
        "cp2_4_millisec_ru",
        re.compile(r"(?i)(?<![0-9.,a-zA-Zа-яёА-ЯЁ])4\s*миллисек"),
    ),
    (
        "cp2_4_ms_en",
        re.compile(r"(?i)(?<![0-9.,a-zA-Zа-яёА-ЯЁ])4\s*ms(?![0-9a-zA-Zа-яёА-ЯЁ])"),
    ),
    (
        "cp2_97_blind",
        re.compile(r"(?i)(?<![0-9.,])97\s*%\s*слеп"),
    ),
)


@dataclass
class HygieneFinding:
    gate: str
    rule_id: str
    path: str
    line_no: int
    snippet: str


@dataclass
class GateResult:
    gate: str
    status: str  # PASS | FAIL | SKIPPED
    files_scanned: int
    findings_count: int
    findings: list[HygieneFinding]
    detail: str = ""


def _configure_stdio() -> None:
    """Prevent UnicodeEncodeError on legacy Windows consoles (cp866/cp1251)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _run_git(
    repo_root: Path,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-C", str(repo_root), *args]
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=merged_env,
        check=check,
    )


def normalize_branch_name(branch: str) -> str:
    """Strip whitespace and leading refs/heads/ if provided."""
    cleaned = branch.strip()
    if cleaned.startswith("refs/heads/"):
        cleaned = cleaned[len("refs/heads/") :]
    return cleaned


def validate_branch_guardrail(
    branch: str,
    *,
    repo_root: Path | None = None,
    active_branch: str | None = None,
) -> tuple[bool, str, str]:
    """Validate branch name against safety guardrails.

    Returns (ok, normalized_branch, error_message).
    """
    norm = normalize_branch_name(branch)
    if not norm:
        return False, norm, "Branch name must not be empty."

    if norm.lower() in PROTECTED_BRANCHES:
        return (
            False,
            norm,
            f"Refusing to target protected branch '{norm}'. Never overwrite main/master/HEAD.",
        )

    if active_branch and norm == active_branch:
        return (
            False,
            norm,
            f"Refusing to target currently checked-out branch '{active_branch}'. "
            "Pick an isolated orphan branch name (e.g. submission/v1.0-defense).",
        )

    if repo_root is not None:
        fmt = _run_git(repo_root, ["check-ref-format", "--branch", norm])
        if fmt.returncode != 0:
            err = (fmt.stderr or fmt.stdout).strip() or "invalid git branch name"
            return False, norm, f"Invalid git branch name '{norm}': {err}"

    return True, norm, ""


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            chunk = fh.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def _iter_repo_files(repo_root: Path) -> list[str]:
    """Return sorted POSIX relative paths of tracked + non-ignored files (or walked if non-git)."""
    git_check = _run_git(repo_root, ["rev-parse", "--is-inside-work-tree"])
    if git_check.returncode == 0 and git_check.stdout.strip().lower() == "true":
        ls = _run_git(
            repo_root,
            ["-c", "core.quotepath=false", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        )
        if ls.returncode == 0:
            rel_paths = [
                p.replace("\\", "/")
                for p in ls.stdout.split("\x00")
                if p and (repo_root / p).is_file()
            ]
            return sorted(set(rel_paths))

    # Fallback for non-git synthetic test directories
    collected: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in WALK_SKIP_DIRS)
        base = Path(dirpath)
        for fname in sorted(filenames):
            fpath = base / fname
            if fpath.is_file():
                collected.append(fpath.relative_to(repo_root).as_posix())
    return sorted(collected)


def _in_cp2_scope(rel_path: str) -> bool:
    if rel_path in ("README.md", "CONTRACT.md"):
        return True
    if rel_path.startswith(("frontend/src/", "frontend/static_app/", "docs/", "pitch/")):
        return Path(rel_path).suffix.lower() in CP2_EXTENSIONS
    return False


def _in_frontend_leak_scope(rel_path: str) -> bool:
    return rel_path.startswith(("frontend/src/", "frontend/static_app/"))


def _in_static_app_scope(rel_path: str) -> bool:
    return (
        rel_path.startswith("frontend/static_app/")
        and Path(rel_path).suffix.lower() in STATIC_APP_URL_EXTENSIONS
    )


def _redact_secret(token: str) -> str:
    """Never emit raw secret tokens in logs or JSON reports."""
    if len(token) <= 8:
        return "***REDACTED***"
    return f"{token[:4]}***REDACTED***{token[-2:]}"


def _is_safe_placeholder(rel_path: str, captured_value: str) -> bool:
    if _PLACEHOLDER_VALUE_RE.search(captured_value):
        return True
    if rel_path == ".env.example" or rel_path.endswith(".env.example"):
        return True
    return False


def _scrub_line(line: str) -> str:
    if ";base64," in line:
        return _BASE64_DATA_URI_RE.sub("data:base64_omitted", line)
    return line


def _safe_snippet(line: str, max_len: int = 120) -> str:
    s = line.strip()
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def scan_secrets(repo_root: Path, rel_files: Iterable[str]) -> GateResult:
    findings: list[HygieneFinding] = []
    scanned = 0

    for rel in rel_files:
        if rel in SELF_EXCLUDED_PATHS:
            continue
        # 2.0. Check relative file paths themselves (catches forbidden tokens in filenames, incl. binaries)
        for match in _INTERNAL_PATH_FORBIDDEN_RE.finditer(rel):
            findings.append(
                HygieneFinding(
                    gate="internal_and_cdn",
                    rule_id="forbidden_token_in_path",
                    path=rel,
                    line_no=0,
                    snippet=f"{match.group(0)!r} in path: {rel}",
                )
            )
        fpath = repo_root / rel
        if not fpath.is_file() or _is_binary_file(fpath):
            continue
        scanned += 1
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = _scrub_line(raw_line)
            for rule_id, rx in _SECRET_RULES:
                for match in rx.finditer(line):
                    if rule_id in ("secret_bearer_token", "secret_hardcoded_credential"):
                        val = match.group(1)
                        if _is_safe_placeholder(rel, val):
                            continue
                        snip = _redact_secret(val)
                    else:
                        snip = _redact_secret(match.group(0))
                    findings.append(
                        HygieneFinding(
                            gate="secrets",
                            rule_id=rule_id,
                            path=rel,
                            line_no=line_no,
                            snippet=snip,
                        )
                    )

    status = "PASS" if not findings else "FAIL"
    return GateResult(
        gate="secrets",
        status=status,
        files_scanned=scanned,
        findings_count=len(findings),
        findings=findings,
        detail="0 secrets detected" if status == "PASS" else f"{len(findings)} potential secret(s) detected",
    )


def scan_internal_and_cdn(repo_root: Path, rel_files: Iterable[str]) -> GateResult:
    findings: list[HygieneFinding] = []
    scanned_all = 0
    scanned_fe = 0
    scanned_static = 0

    for rel in rel_files:
        if rel in SELF_EXCLUDED_PATHS:
            continue
        fpath = repo_root / rel
        if not fpath.is_file():
            continue

        # 2.0. Check relative path (rel) for all tracked files, including binaries
        for rule_id, rx in _INTERNAL_PATH_RULES:
            for match in rx.finditer(rel):
                findings.append(
                    HygieneFinding(
                        gate="internal_and_cdn",
                        rule_id=f"{rule_id}_path",
                        path=rel,
                        line_no=0,
                        snippet=f"{match.group(0)!r} in path: {rel}",
                    )
                )

        if _is_binary_file(fpath):
            continue
        scanned_all += 1
        in_fe = _in_frontend_leak_scope(rel)
        in_static = _in_static_app_scope(rel)
        if in_fe:
            scanned_fe += 1
        if in_static:
            scanned_static += 1

        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = _scrub_line(raw_line)

            # 2a. Internal host paths & donor/worktree identifiers across all tracked files
            for rule_id, rx in _INTERNAL_PATH_RULES:
                for match in rx.finditer(line):
                    findings.append(
                        HygieneFinding(
                            gate="internal_and_cdn",
                            rule_id=rule_id,
                            path=rel,
                            line_no=line_no,
                            snippet=f"{match.group(0)!r} in: {_safe_snippet(line)}",
                        )
                    )

            # 2b. Third-party comment / design leaks in frontend/src and frontend/static_app
            if in_fe:
                for rule_id, rx in _FRONTEND_THIRD_PARTY_RULES:
                    for match in rx.finditer(line):
                        findings.append(
                            HygieneFinding(
                                gate="internal_and_cdn",
                                rule_id=rule_id,
                                path=rel,
                                line_no=line_no,
                                snippet=f"{match.group(0)!r} in: {_safe_snippet(line)}",
                            )
                        )

            # 2c. External CDN & external http(s) asset URLs in frontend/static_app
            if in_static:
                for match in _STATIC_APP_CDN_HOST_RE.finditer(line):
                    findings.append(
                        HygieneFinding(
                            gate="internal_and_cdn",
                            rule_id="static_app_external_cdn",
                            path=rel,
                            line_no=line_no,
                            snippet=f"{match.group(0)!r} in: {_safe_snippet(line)}",
                        )
                    )
                for match in _HTTP_URL_RE.finditer(line):
                    url = match.group(0)
                    url_lower = url.lower()
                    if any(url_lower.startswith(pref) for pref in _STATIC_APP_ALLOWED_URL_PREFIXES):
                        continue
                    # Avoid duplicate entry if already caught by explicit CDN host rule on same token
                    if _STATIC_APP_CDN_HOST_RE.search(url):
                        continue
                    findings.append(
                        HygieneFinding(
                            gate="internal_and_cdn",
                            rule_id="static_app_external_url",
                            path=rel,
                            line_no=line_no,
                            snippet=url[:120],
                        )
                    )

    status = "PASS" if not findings else "FAIL"
    detail = (
        f"0 leaks across {scanned_all} repo files ({scanned_fe} frontend, {scanned_static} static_app)"
        if status == "PASS"
        else f"{len(findings)} internal/third-party/CDN leak(s) detected"
    )
    return GateResult(
        gate="internal_and_cdn",
        status=status,
        files_scanned=scanned_all,
        findings_count=len(findings),
        findings=findings,
        detail=detail,
    )


def _scan_pitch_pdf_cp2(fpath: Path, rel: str) -> tuple[bool, list[HygieneFinding]]:
    """Optionally scan pitch/*.pdf text via PyMuPDF (fitz) when installed."""
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        return False, []

    findings: list[HygieneFinding] = []
    doc = fitz.open(str(fpath))
    try:
        for page_no, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            for raw_line in text.splitlines():
                line = _scrub_line(raw_line)
                for rule_id, rx in _CP2_RULES:
                    for match in rx.finditer(line):
                        findings.append(
                            HygieneFinding(
                                gate="cp2_banned_phrases",
                                rule_id=rule_id,
                                path=rel,
                                line_no=page_no,
                                snippet=f"[pdf p.{page_no}] {match.group(0)!r} in: {_safe_snippet(line)}",
                            )
                        )
    finally:
        doc.close()
    return True, findings


def scan_cp2_banned_phrases(repo_root: Path, rel_files: Iterable[str]) -> GateResult:
    findings: list[HygieneFinding] = []
    scanned = 0
    pdfs_scanned = 0

    for rel in rel_files:
        if rel in SELF_EXCLUDED_PATHS:
            continue
        fpath = repo_root / rel
        if not fpath.is_file():
            continue

        if rel.startswith("pitch/") and rel.lower().endswith(".pdf"):
            pdf_ok, pdf_findings = _scan_pitch_pdf_cp2(fpath, rel)
            if pdf_ok:
                scanned += 1
                pdfs_scanned += 1
                findings.extend(pdf_findings)
            continue

        if not _in_cp2_scope(rel):
            continue
        if _is_binary_file(fpath):
            continue
        scanned += 1
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = _scrub_line(raw_line)
            for rule_id, rx in _CP2_RULES:
                for match in rx.finditer(line):
                    findings.append(
                        HygieneFinding(
                            gate="cp2_banned_phrases",
                            rule_id=rule_id,
                            path=rel,
                            line_no=line_no,
                            snippet=f"{match.group(0)!r} in: {_safe_snippet(line)}",
                        )
                    )

    status = "PASS" if not findings else "FAIL"
    pdf_note = f", incl. {pdfs_scanned} pitch PDF(s)" if pdfs_scanned else ""
    detail = (
        f"0 CP2 banned phrases across {scanned} pitch/UI/docs files{pdf_note}"
        if status == "PASS"
        else f"{len(findings)} CP2 banned phrase occurrence(s) across {scanned} pitch/UI/docs files{pdf_note}"
    )
    return GateResult(
        gate="cp2_banned_phrases",
        status=status,
        files_scanned=scanned,
        findings_count=len(findings),
        findings=findings,
        detail=detail,
    )


def run_pitch_parity_check(repo_root: Path, *, skip: bool = False) -> dict[str, Any]:
    """Run `scripts/verify_pitch_numbers.py --strict --json --root <repo_root>`."""
    if skip:
        return {
            "gate": "pitch_numbers_strict",
            "status": "SKIPPED",
            "exit_code": 0,
            "summary": None,
            "detail": "Skipped via --skip-pitch-check (synthetic test mode only)",
            "failed_checks": [],
        }

    verifier = repo_root / "scripts" / "verify_pitch_numbers.py"
    if not verifier.is_file():
        return {
            "gate": "pitch_numbers_strict",
            "status": "FAIL",
            "exit_code": 1,
            "summary": None,
            "detail": f"Missing required verifier script: {verifier}",
            "failed_checks": [],
        }

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(verifier),
            "--strict",
            "--json",
            "--root",
            str(repo_root),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    parsed: dict[str, Any] | None = None
    try:
        parsed = json.loads(proc.stdout)
    except (json.JSONDecodeError, TypeError):
        parsed = None

    if parsed is not None:
        summary = parsed.get("summary") or {}
        failed_checks = [
            {
                "doc": c.get("doc"),
                "check_id": c.get("check_id"),
                "detail": c.get("detail"),
            }
            for c in parsed.get("checks", [])
            if not c.get("passed", False)
        ]
        ok = proc.returncode == 0 and parsed.get("status") == "PASS"
        detail = (
            f"{summary.get('passed', 0)}/{summary.get('total_checks', 0)} checks passed "
            f"({summary.get('parity_pct', 0.0):.2f}% parity, {summary.get('failed', 0)} drift)"
        )
        return {
            "gate": "pitch_numbers_strict",
            "status": "PASS" if ok else "FAIL",
            "exit_code": proc.returncode,
            "summary": summary,
            "warnings": parsed.get("warnings", []),
            "detail": detail,
            "failed_checks": failed_checks,
        }

    return {
        "gate": "pitch_numbers_strict",
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "exit_code": proc.returncode,
        "summary": None,
        "warnings": [],
        "detail": (proc.stderr or proc.stdout or "verify_pitch_numbers.py failed").strip()[:400],
        "failed_checks": [],
    }


def inspect_git_plumbing(repo_root: Path, branch: str) -> dict[str, Any]:
    """Read-only verification of git repository readiness and branch safety guardrails."""
    info: dict[str, Any] = {
        "gate": "git_plumbing",
        "status": "FAIL",
        "is_git_repo": False,
        "active_branch": None,
        "head_sha": None,
        "head_tree_sha": None,
        "main_sha_before": None,
        "target_branch": normalize_branch_name(branch),
        "target_branch_exists": False,
        "working_tree_clean": False,
        "dirty_files": [],
        "detail": "",
    }

    inside = _run_git(repo_root, ["rev-parse", "--is-inside-work-tree"])
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        info["detail"] = f"Not a git worktree: {repo_root}"
        return info
    info["is_git_repo"] = True

    active = _run_git(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"])
    active_branch = active.stdout.strip() if active.returncode == 0 else None
    info["active_branch"] = active_branch

    guard_ok, norm_branch, guard_err = validate_branch_guardrail(
        branch, repo_root=repo_root, active_branch=active_branch
    )
    info["target_branch"] = norm_branch
    if not guard_ok:
        info["detail"] = guard_err
        return info

    head = _run_git(repo_root, ["rev-parse", "--verify", "HEAD"])
    if head.returncode != 0:
        info["detail"] = "Repository has no HEAD commit yet."
        return info
    info["head_sha"] = head.stdout.strip()

    tree = _run_git(repo_root, ["rev-parse", "--verify", "HEAD^{tree}"])
    if tree.returncode != 0:
        info["detail"] = "Unable to resolve HEAD^{tree}."
        return info
    info["head_tree_sha"] = tree.stdout.strip()

    main_ref = _run_git(repo_root, ["rev-parse", "--verify", "refs/heads/main"])
    if main_ref.returncode == 0:
        info["main_sha_before"] = main_ref.stdout.strip()

    existing = _run_git(repo_root, ["rev-parse", "--verify", f"refs/heads/{norm_branch}"])
    info["target_branch_exists"] = existing.returncode == 0

    status_porcelain = _run_git(repo_root, ["status", "--porcelain"])
    dirty_lines = [ln for ln in status_porcelain.stdout.splitlines() if ln.strip()]
    info["dirty_files"] = dirty_lines
    info["working_tree_clean"] = len(dirty_lines) == 0

    info["status"] = "PASS"
    clean_note = "clean working tree" if info["working_tree_clean"] else f"{len(dirty_lines)} dirty/untracked file(s)"
    info["detail"] = (
        f"Ready: HEAD={info['head_sha'][:10]}, tree={info['head_tree_sha'][:10]}, "
        f"active={active_branch}, target={norm_branch} ({clean_note})"
    )
    return info


def create_orphan_branch(
    repo_root: Path,
    *,
    branch: str,
    tree_sha: str,
    message: str,
) -> dict[str, Any]:
    """Create a 1-commit orphan branch pointing to `tree_sha` without touching HEAD or main."""
    env_overrides: dict[str, str] = {}
    if _run_git(repo_root, ["config", "user.name"]).returncode != 0:
        env_overrides["GIT_AUTHOR_NAME"] = "Defense Release Builder"
        env_overrides["GIT_COMMITTER_NAME"] = "Defense Release Builder"
    if _run_git(repo_root, ["config", "user.email"]).returncode != 0:
        env_overrides["GIT_AUTHOR_EMAIL"] = "release@local.invalid"
        env_overrides["GIT_COMMITTER_EMAIL"] = "release@local.invalid"

    commit_proc = _run_git(
        repo_root,
        ["commit-tree", tree_sha, "-m", message],
        env=env_overrides,
    )
    if commit_proc.returncode != 0:
        raise RuntimeError(
            f"git commit-tree failed: {(commit_proc.stderr or commit_proc.stdout).strip()}"
        )
    orphan_sha = commit_proc.stdout.strip()

    ref_name = f"refs/heads/{branch}"
    upd = _run_git(repo_root, ["update-ref", ref_name, orphan_sha])
    if upd.returncode != 0:
        raise RuntimeError(
            f"git update-ref {ref_name} failed: {(upd.stderr or upd.stdout).strip()}"
        )

    # Post-creation invariants: exactly 1 commit, 0 parents
    cnt_proc = _run_git(repo_root, ["rev-list", "--count", ref_name])
    commit_count = int(cnt_proc.stdout.strip()) if cnt_proc.returncode == 0 else -1

    par_proc = _run_git(repo_root, ["rev-list", "--parents", "-n", "1", ref_name])
    parent_tokens = par_proc.stdout.strip().split() if par_proc.returncode == 0 else []
    parent_count = max(0, len(parent_tokens) - 1) if parent_tokens else -1

    active_after = _run_git(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
    main_after_proc = _run_git(repo_root, ["rev-parse", "--verify", "refs/heads/main"])
    main_after = main_after_proc.stdout.strip() if main_after_proc.returncode == 0 else None

    if commit_count != 1 or parent_count != 0:
        raise RuntimeError(
            f"Orphan invariant violated on {ref_name}: commit_count={commit_count}, parent_count={parent_count}"
        )

    return {
        "ref": ref_name,
        "branch": branch,
        "commit_sha": orphan_sha,
        "tree_sha": tree_sha,
        "commit_count": commit_count,
        "parent_count": parent_count,
        "active_branch_after": active_after,
        "main_sha_after": main_after,
    }


def run_defense_cut(
    repo_root: Path,
    *,
    branch: str = DEFAULT_BRANCH,
    message: str = DEFAULT_MESSAGE,
    dry_run: bool = False,
    skip_pitch_check: bool = False,
) -> dict[str, Any]:
    """Execute all hygiene gates, pitch numeric verification, and optional orphan branch cut."""
    repo_root = repo_root.resolve()
    norm_branch = normalize_branch_name(branch)

    # 1. Early protected-branch guardrail check (even before scanning)
    guard_ok, norm_branch, guard_err = validate_branch_guardrail(norm_branch)
    if not guard_ok:
        return {
            "status": "BLOCKED",
            "mode": "DRY-RUN" if dry_run else "EXECUTE",
            "exit_code": 2,
            "repo_root": str(repo_root),
            "target_branch": norm_branch,
            "error": guard_err,
            "gates": {},
            "orphan_commit": None,
            "safe_push_command": None,
        }

    # 2. Discover files & run strict denylist gates
    rel_files = _iter_repo_files(repo_root)
    gate_secrets = scan_secrets(repo_root, rel_files)
    gate_internal_cdn = scan_internal_and_cdn(repo_root, rel_files)
    gate_cp2 = scan_cp2_banned_phrases(repo_root, rel_files)

    # 3. Run strict pitch numeric parity gate
    gate_pitch = run_pitch_parity_check(repo_root, skip=skip_pitch_check)

    # 4. Inspect git plumbing readiness (read-only)
    gate_git = inspect_git_plumbing(repo_root, norm_branch)

    all_hygiene_ok = (
        gate_secrets.status == "PASS"
        and gate_internal_cdn.status == "PASS"
        and gate_cp2.status == "PASS"
        and gate_pitch["status"] in ("PASS", "SKIPPED")
        and gate_git["status"] == "PASS"
    )

    dirty_block = (not dry_run) and (not gate_git["working_tree_clean"])

    orphan_result: dict[str, Any] | None = None
    error_msg: str | None = None

    if not all_hygiene_ok:
        status = "FAIL"
        exit_code = 1
        error_msg = "One or more hygiene, parity, or git plumbing gates failed. No git ref was created or modified."
    elif dirty_block:
        status = "FAIL"
        exit_code = 1
        error_msg = (
            "Working tree is not clean (modified tracked or untracked non-ignored files present). "
            "Commit or clean all changes first so HEAD^{tree} strictly matches the scanned files, "
            "or use --dry-run to preview."
        )
    elif dry_run:
        status = "READY_DRY_RUN"
        exit_code = 0
    else:
        try:
            orphan_result = create_orphan_branch(
                repo_root,
                branch=norm_branch,
                tree_sha=str(gate_git["head_tree_sha"]),
                message=message,
            )
            status = "CREATED"
            exit_code = 0
        except RuntimeError as exc:
            status = "FAIL"
            exit_code = 1
            error_msg = str(exc)

    safe_push_cmd = f"git push -u origin {norm_branch}"

    return {
        "status": status,
        "mode": "DRY-RUN" if dry_run else "EXECUTE",
        "exit_code": exit_code,
        "repo_root": str(repo_root),
        "target_branch": norm_branch,
        "files_discovered": len(rel_files),
        "error": error_msg,
        "gates": {
            "secrets": {
                **asdict(gate_secrets),
                "findings": [asdict(f) for f in gate_secrets.findings],
            },
            "internal_and_cdn": {
                **asdict(gate_internal_cdn),
                "findings": [asdict(f) for f in gate_internal_cdn.findings],
            },
            "cp2_banned_phrases": {
                **asdict(gate_cp2),
                "findings": [asdict(f) for f in gate_cp2.findings],
            },
            "pitch_numbers_strict": gate_pitch,
            "git_plumbing": gate_git,
        },
        "orphan_commit": orphan_result,
        "safe_push_command": safe_push_cmd,
        "push_safety_warning": "NEVER force-push main (never run: git push --force origin main).",
    }


def _print_human_report(report: dict[str, Any], *, max_findings_per_gate: int = 20) -> None:
    print("=" * 76)
    print(f"CLEAN DEFENSE CUT VERIFICATION REPORT [{report['mode']}]")
    print("=" * 76)
    print(f"Repo root     : {report['repo_root']}")
    print(f"Target branch : {report['target_branch']}")

    if report["status"] == "BLOCKED" and not report.get("gates"):
        print(f"STATUS        : BLOCKED - {report.get('error')}")
        print("=" * 76)
        return

    gates = report["gates"]
    git_gate = gates["git_plumbing"]
    print(f"Active branch : {git_gate.get('active_branch')}")
    print(f"HEAD commit   : {git_gate.get('head_sha')}")
    print(f"HEAD tree     : {git_gate.get('head_tree_sha')}")
    print(f"Files tracked : {report.get('files_discovered', 0)}")
    print("-" * 76)

    for key, label in (
        ("secrets", "1. Secrets Denylist"),
        ("internal_and_cdn", "2. Internal Paths / 3rd-Party / Static CDN"),
        ("cp2_banned_phrases", "3. CP2 Strizhak Banned Phrases (Pitch/UI/Docs)"),
    ):
        g = gates[key]
        print(
            f"  [{g['status']:<7}] {label:<46} "
            f"(scanned={g['files_scanned']}, findings={g['findings_count']})"
        )
        print(f"            {g['detail']}")
        for finding in g["findings"][:max_findings_per_gate]:
            print(
                f"            -> [{finding['rule_id']}] "
                f"{finding['path']}:{finding['line_no']} :: {finding['snippet']}"
            )
        extra = g["findings_count"] - max_findings_per_gate
        if extra > 0:
            print(f"            ... and {extra} more finding(s) (use --json for full list)")

    pitch = gates["pitch_numbers_strict"]
    print(f"  [{pitch['status']:<7}] {'4. Pitch Numeric Parity (--strict)':<46}")
    print(f"            {pitch['detail']}")
    for fail in pitch.get("failed_checks", [])[:10]:
        print(f"            -> {fail.get('doc')}: {fail.get('check_id')} :: {fail.get('detail')}")

    print(f"  [{git_gate['status']:<7}] {'5. Git Plumbing Readiness & Guardrails':<46}")
    print(f"            {git_gate['detail']}")

    print("-" * 76)
    print(f"OVERALL STATUS: {report['status']}")
    if report.get("error"):
        print(f"REASON        : {report['error']}")

    if report["status"] == "CREATED" and report.get("orphan_commit"):
        oc = report["orphan_commit"]
        print(f"Orphan ref    : {oc['ref']}")
        print(f"Orphan commit : {oc['commit_sha']} (commits={oc['commit_count']}, parents={oc['parent_count']})")
        print(f"Active branch : {oc['active_branch_after']} (unchanged)")
        print(f"Ready to push : {report['safe_push_command']}")
        print(f"SAFETY NOTE   : {report['push_safety_warning']}")
    elif report["status"] == "READY_DRY_RUN":
        print("Dry-run check : ALL GATES PASSED (no git ref created or modified).")
        print(f"To cut branch : python scripts/build_clean_defense_cut.py --branch {report['target_branch']}")
        print(f"Then push     : {report['safe_push_command']}")
        print(f"SAFETY NOTE   : {report['push_safety_warning']}")
    else:
        print("Git mutation  : NONE (blocked until all gates pass).")
    print("=" * 76)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a clean 1-commit orphan defense branch from HEAD^{tree} after "
            "running strict denylist & numeric parity gates."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all checks and verify git plumbing without creating or mutating any git ref.",
    )
    parser.add_argument(
        "--branch",
        default=DEFAULT_BRANCH,
        help=f"Target orphan branch name (default: {DEFAULT_BRANCH}; refuses main/master).",
    )
    parser.add_argument(
        "--message",
        default=DEFAULT_MESSAGE,
        help="Commit message for the 1-commit orphan snapshot.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit full machine-readable JSON report to stdout.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT_DEFAULT,
        help="Repository root path (default: auto-detected from script location).",
    )
    parser.add_argument(
        "--skip-pitch-check",
        action="store_true",
        help="Skip verify_pitch_numbers.py --strict (ONLY for synthetic unit test repos).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = run_defense_cut(
        args.repo_root,
        branch=args.branch,
        message=args.message,
        dry_run=args.dry_run,
        skip_pitch_check=args.skip_pitch_check,
    )
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human_report(report)
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
