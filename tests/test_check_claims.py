"""Tests for scripts/check_claims.py on tiny fixture repositories."""
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SCRIPT = next(p / "scripts" / "check_claims.py" for p in Path(__file__).resolve().parents
              if (p / "scripts" / "check_claims.py").exists())
spec = importlib.util.spec_from_file_location("check_claims", SCRIPT)
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

CFG = dict(cc.CONFIG)
CFG.update({
    "docs": ["README.md", "docs/**/*.md"],
    "exclude": ["docs/reviews/**"],
    "leak_docs": ["README.md", "docs/**/*.md"],
    "commit_fields": ["commit"],
    "dirty_fields": ["dirty"],
    "commit_patterns": [r"^commit: ([0-9a-f]{40})$", r"^([0-9a-f]{40})$"],
    "commit_files": ["build.txt"],
    "dimension_units": ["in"],
    "foreign_repos": ["upstream"],
    "bare_decimals": True,
    "cmp_keys": ["boundary", "cams"],
    "cmp_required": ["boundary"],
    "impl_keys": ["machine"],
    "option_keys": ["steps"],
    "spec_units": ["GiB"],
    "spec_phrases": ["40-core GPU"],
    "gated": ["scripts/check_claims.py"],
})


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "t@example.com")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "base.txt").write_text("x\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "base")
    return tmp_path


def write(root, rows, readme, name="results/a.jsonl"):
    sha = git(root, "rev-parse", "HEAD")
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"commit": sha, **r}) + "\n" for r in rows))
    (root / "README.md").write_text(readme)


def check(root, rev=None, base=None):
    c = cc.Checker(root, rev, CFG)
    return c.run(base)


ROWS = [{"name": "a", "boundary": "e2e", "cams": 2, "machine": "m1", "steps": 10, "ms": 66.876},
        {"name": "a", "boundary": "e2e", "cams": 2, "machine": "m1", "steps": 10, "ms": 66.9},
        {"name": "b", "boundary": "e2e", "cams": 2, "machine": "m1", "steps": 1, "ms": 41.3},
        {"name": "c", "boundary": "prep", "cams": 2, "machine": "m2", "steps": 10, "ms": 60.0},
        {"name": "d", "boundary": "e2e", "cams": 2, "machine": "m2", "steps": 10, "ms": 50.0}]


def test_matching_number_passes(repo):
    write(repo, ROWS, "Median 66.89 ms<!--rec:results/a.jsonl{name=a}:median(ms)-->.\n")
    assert check(repo) == []


def test_wrong_number_fails(repo):
    write(repo, ROWS, "Median 66.80 ms<!--rec:results/a.jsonl{name=a}:median(ms)-->.\n")
    assert any("does not match" in p for p in check(repo))


def test_rounding_is_to_printed_decimals(repo):
    write(repo, ROWS, "Median 66.9 ms<!--rec:results/a.jsonl{name=a}:median(ms)-->.\n")
    assert check(repo) == []


def test_missing_file_field_and_rows_fail(repo):
    write(repo, ROWS, "A 1.0 ms<!--rec:results/none.jsonl:ms-->, B 2.0 ms<!--rec:results/a.jsonl:nope-->,"
                      " C 3.0 ms<!--rec:results/a.jsonl{name=zz}:ms-->.\n")
    out = "\n".join(check(repo))
    assert "record not found" in out and "field missing" in out and "no matching rows" in out


def test_bare_field_must_be_single_valued(repo):
    write(repo, ROWS, "A 66.88 ms<!--rec:results/a.jsonl{name=a}:ms-->.\n")
    assert any("values differ" in p for p in check(repo))


def test_record_commit_must_be_in_history(repo):
    write(repo, [dict(ROWS[2], commit="0123abc")], "B 41.30 ms<!--rec:results/a.jsonl:ms-->.\n")
    (repo / "results/a.jsonl").write_text(json.dumps(dict(ROWS[2], commit="0123abc")) + "\n")
    assert any("not in this revision's history" in p for p in check(repo))


def test_dirty_record_fails(repo):
    write(repo, [dict(ROWS[2], dirty=True)], "B 41.30 ms<!--rec:results/a.jsonl:ms-->.\n")
    assert any("dirty" in p for p in check(repo))


def test_text_record_commit_pattern(repo):
    sha = git(repo, "rev-parse", "HEAD")
    (repo / "r.txt").write_text(f"commit: {sha}\nrate: 23.85\n")
    (repo / "README.md").write_text("Rate 23.85 steps/s<!--rec:r.txt:rate-->.\n")
    assert check(repo) == []


def test_unannotated_measurements_fail(repo):
    write(repo, ROWS, "It took 66.88 ms, scored 464/500, used 7.5 GiB and ran 3.2 s.\n")
    out = check(repo)
    assert len([p for p in out if "no record reference" in p]) == 5  # 464 and 500 count apart


def test_versions_specs_and_code_are_not_measurements(repo):
    write(repo, ROWS, "MLX 0.32.5 on Python 3.12.13, a 40-core GPU with 128 GiB<!--spec-->, "
                      "`66.88 ms` in code, [link](x/1.5ms), 30 calls, H10, commit 3dbaf51.\n"
                      "```\nlatency 99.9 ms\n```\n")
    assert check(repo) == []


def test_spec_marker_only_for_spec_units(repo):
    write(repo, ROWS, "Latency 66.88 ms<!--spec-->.\n")
    assert any("<!--spec--> only marks" in p for p in check(repo))


def test_marker_must_follow_number(repo):
    write(repo, ROWS, "Latency 66.89 ms at two cameras<!--rec:results/a.jsonl{name=a}:median(ms)-->.\n")
    out = "\n".join(check(repo))
    assert "must follow its number" in out


def test_comparison_needs_cmp_marker(repo):
    write(repo, ROWS, "The preset is 38.2% faster<!--rec:results/a.jsonl:pct(median(b.ms), 1)-->.\n")
    out = "\n".join(check(repo))
    assert "without a <!--cmp:A,B--> marker" in out


def test_option_ab_with_declared_vary_passes(repo):
    write(repo, ROWS, "<!--src a=results/a.jsonl{name=a}--><!--src b=results/a.jsonl{name=b}-->"
                      "The preset changed the median by −38.3%<!--rec:pct(median(b.ms), median(a.ms))-->"
                      "<!--cmp:a,b vary=steps-->.\n")
    assert check(repo) == []


def test_undeclared_difference_fails(repo):
    write(repo, ROWS, "<!--src a=results/a.jsonl{name=a}--><!--src b=results/a.jsonl{name=b}-->"
                      "The preset is faster than the control.<!--cmp:a,b-->\n")
    assert any("sides differ on steps" in p for p in check(repo))


def test_boundary_can_never_vary(repo):
    write(repo, ROWS, "<!--src a=results/a.jsonl{name=a}--><!--src c=results/a.jsonl{name=c}-->"
                      "m2 is faster than m1.<!--cmp:a,c vary=boundary,machine-->\n")
    out = "\n".join(check(repo))
    assert "boundary cannot be varied" in out


def test_cross_machine_with_different_work_fails(repo):
    rows = ROWS + [{"name": "e", "boundary": "e2e", "cams": 2, "machine": "m2", "steps": 1, "ms": 30.0}]
    write(repo, rows, "<!--src a=results/a.jsonl{name=a}--><!--src e=results/a.jsonl{name=e}-->"
                      "m2 is faster than m1.<!--cmp:a,e vary=machine,steps-->\n")
    assert any("different machine or implementation" in p for p in check(repo))


def test_caveat_next_to_comparison_fails(repo):
    write(repo, ROWS, "<!--src a=results/a.jsonl{name=a}--><!--src d=results/a.jsonl{name=d}-->"
                      "m2 is faster than m1.<!--cmp:a,d vary=machine-->\n\n"
                      "The two runs are not directly comparable.\n")
    assert any("caveat next to a comparison" in p for p in check(repo))


TABLE = """<!--table results/a.jsonl
cols: - | median(ms), min(ms), max(ms) | same(steps)
{cmp}-->

| Run | Median (range), ms | Steps |
|---|---:|---:|
| A | {a} (66.88–66.90) | 10 <!--row:{{name=a}}--> |
| D | 50.00 (50.00–50.00) | 10 <!--row:{{name=d}}--> |
"""


def test_table_rows_and_columns(repo):
    write(repo, ROWS, TABLE.format(a="66.89", cmp="cmp: vary=machine\n"))
    assert check(repo) == []


def test_table_wrong_cell_fails(repo):
    write(repo, ROWS, TABLE.format(a="66.10", cmp="cmp: vary=machine\n"))
    assert any("does not match" in p for p in check(repo))


def test_table_mixing_machines_needs_cmp(repo):
    write(repo, ROWS, TABLE.format(a="66.89", cmp=""))
    assert any("different machines or implementations" in p for p in check(repo))


def test_table_cell_without_row_marker_fails(repo):
    write(repo, ROWS, TABLE.format(a="66.89", cmp="cmp: vary=machine\n").replace(
        " <!--row:{name=d}-->", ""))
    assert any("no <!--row:...--> marker" in p for p in check(repo))


def test_cited_commit_must_exist(repo):
    write(repo, ROWS, "Results at revision `d40bcbb`.\n")
    assert any("commit d40bcbb" in p for p in check(repo))


def test_leak_wording_fails(repo):
    write(repo, ROWS, "Those runs are private records.\n")
    assert any("unpublished evidence" in p for p in check(repo))


def test_review_gate(repo):
    write(repo, ROWS, "Nothing measured.\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "docs")
    git(repo, "checkout", "-qb", "change")
    (repo / "README.md").write_text("Median 66.89 ms<!--rec:results/a.jsonl{name=a}:median(ms)-->.\n")
    git(repo, "commit", "-qam", "claim")
    assert any("add the independent review" in p for p in check(repo, "HEAD", "main"))
    (repo / "docs/reviews").mkdir(parents=True)
    (repo / "docs/reviews/r.md").write_text("Reviewed.\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "review")
    assert check(repo, "HEAD", "main") == []


def test_checks_the_given_revision_not_the_working_tree(repo):
    write(repo, ROWS, "Median 66.89 ms<!--rec:results/a.jsonl{name=a}:median(ms)-->.\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "c")
    (repo / "README.md").write_text("Median 1.00 ms<!--rec:results/a.jsonl{name=a}:median(ms)-->.\n")
    assert check(repo, "HEAD") == []
    assert check(repo) != []


def test_header_unit_makes_integer_cells_measurements(repo):
    write(repo, ROWS, "| Run | p50 (ms) |\n|---|---:|\n| A | 67 |\n")
    assert any("'67'" in p for p in check(repo))


def test_dimensions_and_image_sizes_are_not_measurements(repo):
    write(repo, ROWS, "A 3/4 in panel, 224 × 224 images and a 1.5 in hole grid.\n")
    assert check(repo) == []


def test_version_word_on_previous_line(repo):
    write(repo, ROWS, "It needs Homebrew and Python\n3.12 to build.\n")
    assert check(repo) == []


def test_foreign_commit_is_not_checked(repo):
    write(repo, ROWS, "Based on upstream commit `6c288d9a`.\n")
    assert check(repo) == []


def test_sibling_build_file_names_the_commit(repo):
    sha = git(repo, "rev-parse", "HEAD")
    (repo / "rec").mkdir()
    (repo / "rec/build.txt").write_text(sha + "\n")
    (repo / "rec/rows.jsonl").write_text('{"gpu_ms": 30.5}\n')
    (repo / "README.md").write_text("GPU time 30.5 ms<!--rec:rec/rows.jsonl:gpu_ms-->.\n")
    assert check(repo) == []
    (repo / "rec/build.txt").write_text("0" * 40 + "\n")
    assert any("not in this revision's history" in p for p in check(repo))


def test_wilson_bounds(repo):
    write(repo, [dict(ROWS[0], s=464, n=500)], "Interval 90.19–94.75%<!--rec:results/a.jsonl:"
              "wilson_lo(s, n)*100;wilson_hi(s, n)*100-->.\n")
    assert check(repo) == []
