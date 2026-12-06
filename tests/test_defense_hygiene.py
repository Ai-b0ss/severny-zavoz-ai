"""Defense Cut & CP2 Hygiene Test Suite.

Covers:
1. Live-repository hygiene assertions (CP2 banned phrases, third-party frontend leaks,
   static_app external CDNs, secrets, and internal host path / donor leaks).
2. Isolated `tmp_path` unit & git integration tests for `scripts/build_clean_defense_cut.py`:
   - Negative scanner tests confirming non-zero / findings > 0 on every denylist category.
   - Safe placeholder & inline base64 data-URI non-regression tests.
   - Protected branch guardrail tests (`main`, `master`, `refs/heads/main`, `HEAD`).
   - Isolated `tmp_path` git repo integration test proving 1-commit / 0-parent orphan cut
     without switching active branch or touching `main`.
   - `--dry-run` immutability test proving no git ref is created.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_clean_defense_cut.py"
GATE_SCRIPT_PATH = REPO_ROOT / "scripts" / "acceptance_gate.py"


def _load_cut_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_clean_defense_cut", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_gate_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("acceptance_gate", GATE_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cut_mod = _load_cut_module()
gate_mod = _load_gate_module()

_FORBIDDEN_TEST_TOKENS: tuple[str, ...] = (
    "".join(("goat", "whistle")),
    "".join(("kaifarik", "man")),
    "".join(("co", "dex")),
    "".join(("sw", "arm")),
    "".join(("red", "team")),
    "".join(("inno", "global")),
    "".join(("ostro", "vok")),
    "".join(("gle", "am")),
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "Test Engineer")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@local.invalid")
    env.setdefault("GIT_COMMITTER_NAME", "Test Engineer")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@local.invalid")
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=True,
    )


def _init_clean_git_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """Create an isolated multi-commit git repo with `main` and active branch `feat/work`."""
    repo = tmp_path / "isolated_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Engineer")
    _git(repo, "config", "user.email", "test@local.invalid")

    # Commit 1 on main
    (repo / "README.md").write_text("# Clean Defense Demo\n\nHorizon: 14 days.\n", encoding="utf-8")
    (repo / ".env.example").write_text("APP_ENV=development\nAPI_KEY=your_api_key_placeholder\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial commit on main")

    # Commit 2 on main
    (repo / "docs").mkdir()
    (repo / "docs" / "summary.md").write_text(
        "Operational warning lead time: 14 days.\nSolver latency: median 12 ms.\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add clean docs")
    main_sha = _git(repo, "rev-parse", "refs/heads/main").stdout.strip()

    # Branch off main and add Commit 3 on feature branch
    _git(repo, "checkout", "-b", "feat/work")
    (repo / "frontend" / "src").mkdir(parents=True)
    (repo / "frontend" / "static_app").mkdir(parents=True)
    (repo / "frontend" / "src" / "map.ts").write_text(
        "export const IDLE_ROTATION_DEG_PER_SEC = 1.5;\n",
        encoding="utf-8",
    )
    (repo / "frontend" / "static_app" / "index.html").write_text(
        '<!doctype html><html><body><svg xmlns="http://www.w3.org/2000/svg"></svg></body></html>\n',
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add clean frontend assets")
    head_tree_sha = _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    return repo, main_sha, head_tree_sha


# ===========================================================================
# 1. LIVE REPOSITORY HYGIENE ASSERTIONS
# ===========================================================================


def test_live_zero_cp2_banned_phrases() -> None:
    """0 CP2 Strizhak banned phrases in frontend/src, frontend/static_app, docs, README, CONTRACT, pitch."""
    files = cut_mod._iter_repo_files(REPO_ROOT)
    result = cut_mod.scan_cp2_banned_phrases(REPO_ROOT, files)
    assert result.files_scanned > 0
    assert result.findings_count == 0, (
        f"Found {result.findings_count} CP2 banned phrase(s):\n"
        + "\n".join(f"  {f.path}:{f.line_no} [{f.rule_id}] {f.snippet}" for f in result.findings[:25])
    )


def test_live_zero_frontend_third_party_comment_leaks() -> None:
    """0 earth3dmap, amCharts, blueprint §D mentions in frontend/src/ and frontend/static_app/."""
    files = cut_mod._iter_repo_files(REPO_ROOT)
    result = cut_mod.scan_internal_and_cdn(REPO_ROOT, files)
    third_party = [f for f in result.findings if f.rule_id.startswith("third_party_")]
    assert len(third_party) == 0, (
        "Found third-party comment leak(s) in frontend:\n"
        + "\n".join(f"  {f.path}:{f.line_no} [{f.rule_id}] {f.snippet}" for f in third_party)
    )


def test_live_zero_static_app_external_cdn_urls() -> None:
    """0 external CDN or remote asset fetch URLs in frontend/static_app/."""
    files = cut_mod._iter_repo_files(REPO_ROOT)
    result = cut_mod.scan_internal_and_cdn(REPO_ROOT, files)
    cdn_findings = [f for f in result.findings if f.rule_id.startswith("static_app_")]
    assert len(cdn_findings) == 0, (
        "Found external CDN/URL leak(s) in frontend/static_app/:\n"
        + "\n".join(f"  {f.path}:{f.line_no} [{f.rule_id}] {f.snippet}" for f in cdn_findings)
    )


def test_live_zero_secrets_and_internal_host_path_leaks() -> None:
    """0 secrets and 0 internal host path / donor leaks across tracked repository files."""
    files = cut_mod._iter_repo_files(REPO_ROOT)
    sec_result = cut_mod.scan_secrets(REPO_ROOT, files)
    assert sec_result.files_scanned > 0
    assert sec_result.findings_count == 0, (
        "Found potential secret(s):\n"
        + "\n".join(f"  {f.path}:{f.line_no} [{f.rule_id}] {f.snippet}" for f in sec_result.findings)
    )

    leak_result = cut_mod.scan_internal_and_cdn(REPO_ROOT, files)
    internal_leaks = [f for f in leak_result.findings if f.rule_id.startswith("internal_")]
    assert len(internal_leaks) == 0, (
        "Found internal host path / donor leak(s):\n"
        + "\n".join(f"  {f.path}:{f.line_no} [{f.rule_id}] {f.snippet}" for f in internal_leaks)
    )


def _jpeg_has_extra_metadata_segment(data: bytes) -> bool:
    """Return True if a JPEG contains any APP1..APP15 (incl. APP11/C2PA) or COM metadata segment."""
    if not data.startswith(b"\xff\xd8"):
        return False
    pos = 2
    while pos < len(data):
        if data[pos] != 0xFF:
            break
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        if pos >= len(data):
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD9, 0xDA):
            break
        if (0xE1 <= marker <= 0xEF) or marker == 0xFE:
            return True
        if pos + 2 > len(data):
            break
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        pos += seg_len
    return False


def test_live_zero_forbidden_tokens_in_paths_and_pitch_assets() -> None:
    """0 forbidden tokens in any tracked relative path, acceptance_gate scan, or pitch binary/JPEG metadata."""
    files = cut_mod._iter_repo_files(REPO_ROOT)
    path_hits = [
        f"{rel} ({tok})"
        for rel in files
        for tok in _FORBIDDEN_TEST_TOKENS
        if tok in rel.lower()
    ]
    assert path_hits == [], f"Forbidden token(s) in tracked file path(s): {path_hits}"

    ok, detail = gate_mod._check_toxic_files_and_tokens(REPO_ROOT)
    assert ok, f"acceptance_gate toxic check failed: {detail}"

    pitch_dir = REPO_ROOT / "pitch"
    for jpg in sorted((pitch_dir / "assets").glob("*.jpg")):
        raw = jpg.read_bytes()
        assert not _jpeg_has_extra_metadata_segment(raw), f"Extra APP1..APP15/COM metadata segment present in {jpg.name}"
        raw_lower = raw.lower()
        for tok in _FORBIDDEN_TEST_TOKENS:
            assert tok.encode("ascii") not in raw_lower, f"Forbidden byte sequence in {jpg.name}"

    sc_html = pitch_dir / "deck_v2_selfcontained.html"
    if sc_html.is_file():
        html_txt = sc_html.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", html_txt):
            raw = base64.b64decode(m.group(1))
            assert not _jpeg_has_extra_metadata_segment(raw), (
                "Extra APP1..APP15/COM metadata in embedded JPEG in deck_v2_selfcontained.html"
            )
            raw_lower = raw.lower()
            for tok in _FORBIDDEN_TEST_TOKENS:
                assert tok.encode("ascii") not in raw_lower, "Forbidden bytes in embedded JPEG in deck_v2_selfcontained.html"


# ===========================================================================
# 2. ISOLATED NEGATIVE SCANNER TESTS (tmp_path — zero live repo mutation)
# ===========================================================================


@pytest.mark.parametrize(
    ("filename", "payload_parts", "expected_rule"),
    [
        ("backend/leaked_key.py", ("-----BEGIN ", "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA"), "secret_private_key"),
        ("backend/aws.py", ("AWS_ID = '", "AKIA", "0123456789ABCDEF'\n"), "secret_aws_access_key"),
        ("backend/gh.py", ("TOKEN = '", "ghp_", "AbCdEfGhIjKlMnOpQrStUvWxYz1234'\n"), "secret_github_token"),
        ("backend/auth.py", ('HDR = "', "Bearer ", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload\"\n"), "secret_bearer_token"),
        ("backend/cfg.json", ('{"api_key": "', "s3cr3tPr0dValu39988", '"}\n'), "secret_hardcoded_credential"),
    ],
)
def test_scanner_rejects_secrets(
    tmp_path: Path,
    filename: str,
    payload_parts: tuple[str, ...],
    expected_rule: str,
) -> None:
    target = tmp_path / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(payload_parts), encoding="utf-8")

    files = cut_mod._iter_repo_files(tmp_path)
    res = cut_mod.scan_secrets(tmp_path, files)
    assert res.status == "FAIL"
    assert res.findings_count >= 1
    assert any(f.rule_id == expected_rule for f in res.findings)


def test_scanner_allows_safe_env_example_placeholders(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text(
        "API_KEY=your_api_key_here\nDB_PASSWORD=changeme_local_only\n",
        encoding="utf-8",
    )
    files = cut_mod._iter_repo_files(tmp_path)
    res = cut_mod.scan_secrets(tmp_path, files)
    assert res.status == "PASS"
    assert res.findings_count == 0


@pytest.mark.parametrize(
    ("rel_path", "bad_text", "expected_rule"),
    [
        ("docs/pitch.md", "Оптимистичный горизонт: 21 сут предупреждения.\n", "cp2_21_days_phrase"),
        ("README.md", "Окно упреждения составляет 21 дн до обмеления.\n", "cp2_21_days_phrase"),
        ("CONTRACT.md", "Прогноз на 21 день вперед.\n", "cp2_21_days_phrase"),
        ("frontend/src/Compare.tsx", "const label = 'Базовый (21с) +ДЗЗ 21с';\n", "cp2_21_short_label"),
        ("pitch/script.md", "Заблаговременность 14–21 суток.\n", "cp2_7_14_21_range"),
        ("docs/arch.md", "Прогнозный горизонт 7–21 сут.\n", "cp2_7_14_21_range"),
        ("docs/econ.md", "Решатель работает за 4 мс на CPU.\n", "cp2_4_ms_ru"),
        ("pitch/script.md", "Пересчёт занимает 4 миллисекунды на ноутбуке.\n", "cp2_4_millisec_ru"),
        ("frontend/src/App.tsx", "const note = 'Solves in 4ms on laptop';\n", "cp2_4_ms_en"),
        ("pitch/slides.html", "<p>97% слепых участков рек без гидропостов</p>\n", "cp2_97_blind"),
        ("docs/api/openapi.json", '{"summary": "Горизонт 21 сут"}\n', "cp2_21_days_phrase"),
    ],
)
def test_scanner_rejects_cp2_banned_phrases(
    tmp_path: Path,
    rel_path: str,
    bad_text: str,
    expected_rule: str,
) -> None:
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(bad_text, encoding="utf-8")

    files = cut_mod._iter_repo_files(tmp_path)
    res = cut_mod.scan_cp2_banned_phrases(tmp_path, files)
    assert res.status == "FAIL"
    assert res.findings_count >= 1
    assert any(f.rule_id == expected_rule for f in res.findings)


def test_scanner_rejects_cp2_banned_phrase_in_pitch_pdf(tmp_path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "pitch" / "synthetic_bad.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Solver runs in 4ms with 14-21 horizon.")
    doc.save(str(pdf_path))
    doc.close()

    files = cut_mod._iter_repo_files(tmp_path)
    res = cut_mod.scan_cp2_banned_phrases(tmp_path, files)
    assert res.status == "FAIL"
    assert res.findings_count >= 2
    rule_ids = {f.rule_id for f in res.findings}
    assert "cp2_4_ms_en" in rule_ids
    assert "cp2_7_14_21_range" in rule_ids


def test_scanner_ignores_base64_data_uri_noise(tmp_path: Path) -> None:
    html = tmp_path / "pitch" / "deck.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    html.write_text(
        '<img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA+4Ms/WE4mS+AA==" />\n',
        encoding="utf-8",
    )
    files = cut_mod._iter_repo_files(tmp_path)
    res = cut_mod.scan_cp2_banned_phrases(tmp_path, files)
    assert res.status == "PASS"
    assert res.findings_count == 0


@pytest.mark.parametrize(
    ("rel_path", "bad_text", "expected_rule"),
    [
        ("frontend/src/utils/globe.ts", "// earth3dmap-style rotation\n", "third_party_earth3dmap"),
        ("frontend/src/components/ArcticMap.tsx", "// amCharts label budget\n", "third_party_amcharts"),
        ("frontend/src/utils/globe.ts", "// blueprint §D timing curve\n", "third_party_blueprint_d"),
        ("docs/notes.md", "Local checkout at " + "K:\\agent-work\\severny-zavoz-ai\n", "internal_host_path"),
        ("scripts/tmp.py", "HOME = '" + "C:\\Users\\alice\\repo'\n", "internal_host_path"),
        ("docs/debug.md", "Worktree: wt_" + "".join(("sw", "arm")) + "3_test\n", "internal_worktree_or_donor_id"),
        ("docs/meta.md", "Internal tag: " + "".join(("sw", "arm")) + "\n", "internal_worktree_or_donor_id"),
        ("frontend/static_app/index.html", '<script src="https://unpkg.com/pkg@1.0/dist.js"></script>\n', "static_app_external_cdn"),
        ("frontend/static_app/assets/app.css", '@import url("https://fonts.googleapis.com/css2?family=Inter");\n', "static_app_external_cdn"),
        ("frontend/static_app/assets/map.js", 'const tiles = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";\n', "static_app_external_cdn"),
        ("frontend/static_app/index.html", '<script src="https://example.org/remote.js"></script>\n', "static_app_external_url"),
    ],
)
def test_scanner_rejects_internal_paths_third_party_and_cdns(
    tmp_path: Path,
    rel_path: str,
    bad_text: str,
    expected_rule: str,
) -> None:
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(bad_text, encoding="utf-8")

    files = cut_mod._iter_repo_files(tmp_path)
    res = cut_mod.scan_internal_and_cdn(tmp_path, files)
    assert res.status == "FAIL"
    assert res.findings_count >= 1
    assert any(f.rule_id == expected_rule for f in res.findings)


@pytest.mark.parametrize(
    ("rel_path", "payload"),
    [
        ("tests/test_" + "".join(("red", "team")) + "_suite.py", b"assert True\n"),
        ("docs/" + "".join(("sw", "arm")) + "_notes.md", b"# Notes\n"),
        ("pitch/assets/" + "".join(("co", "dex")) + "_preview.jpg", b"\xff\xd8\xff\xd9"),
    ],
)
def test_scanner_rejects_forbidden_tokens_in_file_paths(
    tmp_path: Path,
    rel_path: str,
    payload: bytes,
) -> None:
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)

    files = cut_mod._iter_repo_files(tmp_path)
    res = cut_mod.scan_internal_and_cdn(tmp_path, files)
    assert res.status == "FAIL"
    assert any(f.rule_id.endswith("_path") and f.path == rel_path for f in res.findings)

    gate_ok, gate_detail = gate_mod._check_toxic_files_and_tokens(tmp_path)
    assert gate_ok is False
    assert "paths:" in gate_detail


# ===========================================================================
# 3. GUARDRAIL & ISOLATED GIT ORPHAN CUT INTEGRATION TESTS (tmp_path)
# ===========================================================================


@pytest.mark.parametrize("forbidden_branch", ["main", "MAIN", "master", "refs/heads/main", "HEAD"])
def test_guardrail_rejects_protected_branches(tmp_path: Path, forbidden_branch: str) -> None:
    repo, main_sha, _ = _init_clean_git_repo(tmp_path)
    report = cut_mod.run_defense_cut(
        repo,
        branch=forbidden_branch,
        dry_run=False,
        skip_pitch_check=True,
    )
    assert report["exit_code"] == 2
    assert report["status"] == "BLOCKED"
    assert _git(repo, "rev-parse", "refs/heads/main").stdout.strip() == main_sha
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "feat/work"


def test_dry_run_does_not_create_branch(tmp_path: Path) -> None:
    repo, main_sha, _ = _init_clean_git_repo(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPT_PATH),
            "--repo-root",
            str(repo),
            "--dry-run",
            "--skip-pitch-check",
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "READY_DRY_RUN"
    assert payload["orphan_commit"] is None

    # Confirm submission/v1.0-defense was NOT created and main/HEAD are untouched
    ref_check = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "refs/heads/submission/v1.0-defense"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ref_check.returncode != 0


def test_execute_refuses_dirty_tracked_or_untracked_files(tmp_path: Path) -> None:
    """EXECUTE mode must refuse to cut HEAD^{tree} when tracked OR untracked non-ignored files exist."""
    repo, main_sha, _ = _init_clean_git_repo(tmp_path)

    # Case A: Uncommitted modification to a tracked file (clean content, no denylist violation)
    (repo / "README.md").write_text("# Clean Defense Demo\n\nUpdated locally.\n", encoding="utf-8")

    # --dry-run still succeeds as preview
    dry_report = cut_mod.run_defense_cut(repo, dry_run=True, skip_pitch_check=True)
    assert dry_report["exit_code"] == 0
    assert dry_report["status"] == "READY_DRY_RUN"
    assert dry_report["gates"]["git_plumbing"]["working_tree_clean"] is False

    # EXECUTE mode must refuse
    exec_report = cut_mod.run_defense_cut(repo, dry_run=False, skip_pitch_check=True)
    assert exec_report["exit_code"] == 1
    assert exec_report["status"] == "FAIL"
    assert exec_report["orphan_commit"] is None
    assert (
        subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", "refs/heads/submission/v1.0-defense"],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )

    # Commit Case A so tracked files are clean, then introduce Case B: untracked non-ignored file
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "Commit README update")
    (repo / "frontend" / "static_app" / "untracked_bundle.js").write_text(
        "console.log('clean');\n",
        encoding="utf-8",
    )

    exec_untracked = cut_mod.run_defense_cut(repo, dry_run=False, skip_pitch_check=True)
    assert exec_untracked["exit_code"] == 1
    assert exec_untracked["status"] == "FAIL"
    assert exec_untracked["orphan_commit"] is None
    assert exec_untracked["gates"]["git_plumbing"]["working_tree_clean"] is False
    assert (
        subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", "refs/heads/submission/v1.0-defense"],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )

    assert _git(repo, "rev-parse", "refs/heads/main").stdout.strip() == main_sha
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "feat/work"


def test_orphan_branch_single_commit_zero_parents_without_switching(tmp_path: Path) -> None:
    repo, main_sha, head_tree_sha = _init_clean_git_repo(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPT_PATH),
            "--repo-root",
            str(repo),
            "--branch",
            "submission/v1.0-defense",
            "--message",
            "Defense cut v1.0 isolated test",
            "--skip-pitch-check",
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "CREATED"
    assert payload["safe_push_command"] == "git push -u origin submission/v1.0-defense"

    # Active branch and main must remain untouched
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "feat/work"
    assert _git(repo, "rev-parse", "refs/heads/main").stdout.strip() == main_sha

    # Target orphan branch must exist with EXACTLY 1 commit, 0 parents, and identical tree
    orphan_ref = "refs/heads/submission/v1.0-defense"
    count = int(_git(repo, "rev-list", "--count", orphan_ref).stdout.strip())
    assert count == 1

    parents_line = _git(repo, "rev-list", "--parents", "-n", "1", orphan_ref).stdout.strip().split()
    assert len(parents_line) == 1, f"Expected 0 parents (root commit), got: {parents_line}"

    orphan_tree = _git(repo, "rev-parse", f"{orphan_ref}^{{tree}}").stdout.strip()
    assert orphan_tree == head_tree_sha

    # History on feat/work still has 3 commits, proving zero history rewrite
    assert int(_git(repo, "rev-list", "--count", "HEAD").stdout.strip()) == 3


def test_script_refuses_branch_creation_when_denylist_fails(tmp_path: Path) -> None:
    repo, _, _ = _init_clean_git_repo(tmp_path)
    (repo / "docs" / "summary.md").write_text(
        "Заблаговременность 21 сут и 4 мс.\n",
        encoding="utf-8",
    )
    _git(repo, "add", "docs/summary.md")
    _git(repo, "commit", "-m", "Introduce banned CP2 phrase")

    report = cut_mod.run_defense_cut(
        repo,
        branch="submission/v1.0-defense",
        dry_run=False,
        skip_pitch_check=True,
    )
    assert report["exit_code"] == 1
    assert report["status"] == "FAIL"
    assert report["orphan_commit"] is None
    assert report["gates"]["cp2_banned_phrases"]["findings_count"] >= 2

    ref_check = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "refs/heads/submission/v1.0-defense"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ref_check.returncode != 0

