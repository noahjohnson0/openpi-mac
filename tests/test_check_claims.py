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


def check(root, rev=None, base=None, stage=True, cfg=None):
    if stage and rev is None:
        git(root, "add", "-A")  # records must be tracked
    c = cc.Checker(root, rev, cfg or CFG)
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
    write(repo, ROWS, "A 1.0 ms<!--rec:results/none.jsonl:ms-->, B 2.0 ms<!--rec:results/a.jsonl{name=b}:nope-->,"
                      " C 3.0 ms<!--rec:results/a.jsonl{name=zz}:ms-->.\n")
    out = "\n".join(check(repo))
    assert "not committed" in out and "field missing" in out and "no matching rows" in out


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
                      "`--steps 1.5` in code, [link](x/1.5ms), 30 calls, H10, commit 3dbaf51.\n"
                      "```bash\nsleep 99.9s\n```\n")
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


REVIEW = "| id | where | finding | resolution |\n|---|---|---|---|\n| R1 | README.md:1 | ok | kept |\n"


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
    assert any("in a table" in p for p in check(repo, "HEAD", "main"))
    (repo / "docs/reviews/r.md").write_text(REVIEW)
    git(repo, "commit", "-qam", "review table")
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
    write(repo, ROWS, "224 × 224 images.\n")
    assert check(repo) == []
    (repo / "docs").mkdir()
    (repo / "docs/spec.md").write_text("A 3/4 in panel and a 1.5 in hole grid.\n")
    assert check(repo, cfg=dict(CFG, design_docs=["docs/spec.md"])) == []
    assert check(repo) != []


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


# ---------------------------------------------------------------- bypasses found in review
A = "results/a.jsonl{name=a}"


@pytest.mark.parametrize("expr", ["13.5", "count(name)*0+66.89", "median(ms)+0.01",
                                  "median(ms)*1.001"])
def test_expression_must_read_a_field_and_only_scale_by_powers_of_ten(repo, expr):
    write(repo, ROWS, f"Median 66.89 ms<!--rec:{A}:{expr}-->.\n")
    assert check(repo)


def test_constant_with_missing_file_fails(repo):
    write(repo, ROWS, "Median 13.5 ms<!--rec:results/none.jsonl:13.5-->.\n")
    assert check(repo)


def test_unit_conversion_by_power_of_ten_passes(repo):
    write(repo, ROWS, f"Median 0.06689 s<!--rec:{A}:median(ms)/1000-->.\n")
    assert check(repo) == []


def test_dirty_as_string_fails(repo):
    write(repo, [dict(ROWS[2], dirty="true")], "Took 41.3 ms<!--rec:results/a.jsonl:ms-->.\n")
    assert any("dirty" in p for p in check(repo))


def test_untracked_record_fails(repo):
    write(repo, ROWS, f"Median 66.89 ms<!--rec:{A}:median(ms)-->.\n")
    assert any("not committed" in p for p in check(repo, stage=False))


@pytest.mark.parametrize("text", [
    "It ran at 80 steps per second.", "It ran at 79.7fps.", "Error was 1.75e-6.",
    "It scored 94 percent.", "It took 120&nbsp;ms.", "It took **66.9** ms.", "It took `12.5 ms`.",
    "Cosine against FP32 0.9871.", "Latency was 12 ms/step.", "It was 3.0X the rate."])
def test_unannotated_measurement_forms_fail(repo, text):
    write(repo, ROWS, text + "\n")
    assert any("no record reference" in p or "comparison" in p for p in check(repo))


def test_comment_opened_in_code_span_hides_nothing(repo):
    write(repo, ROWS, "Use `<!--` here.\n\nIt took 66.9 ms.\n\nAnd `-->` there.\n")
    assert any("66.9" in p for p in check(repo))


def test_scope_end_only_in_configured_docs(repo):
    write(repo, ROWS, "Intro.\n\n<!--claims:end-->\n\nIt took 66.9 ms.\n")
    assert check(repo, cfg=dict(CFG, scope_end_docs=["README.md"])) == []
    (repo / "docs").mkdir()
    (repo / "docs/x.md").write_text("Intro.\n\n<!--claims:end-->\n\nIt took 66.9 ms.\n")
    assert any("docs/x.md" in p for p in check(repo, cfg=dict(CFG, scope_end_docs=["README.md"])))


def test_measurement_in_text_code_block_fails_but_shell_passes(repo):
    write(repo, ROWS, "```\nmedian 66.9 ms\n```\n\n```bash\nsleep 2s\n```\n")
    problems = check(repo, cfg=dict(CFG, code_fences=["bash"]))
    assert len(problems) == 1 and "code block" in problems[0]


@pytest.mark.parametrize("text", ["It is twice as fast as m2.", "It outperforms m2.",
                                  "Latency dropped from 60 to 50."])
def test_more_comparison_words(repo, text):
    write(repo, ROWS, text + "\n")
    assert any("comparison" in p or "no record" in p for p in check(repo))


def test_section_mixing_machines_needs_cmp(repo):
    write(repo, ROWS, "## Speed\n\nOn m1: 66.89 ms<!--rec:results/a.jsonl{name=a}:median(ms)-->.\n\n"
          "On m2: 50.0 ms<!--rec:results/a.jsonl{name=d}:ms-->.\n")
    assert any("different machines" in p for p in check(repo))


def test_cmp_sides_must_differ_and_be_the_numbers_sources(repo):
    write(repo, ROWS, f"<!--src X={A}--><!--src Y=results/a.jsonl{{name=b}}-->"
          "It took 41.3 ms<!--rec:Y:ms--> vs 66.89 ms<!--rec:X:median(ms)-->.<!--cmp:X,X-->\n")
    assert any("same rows" in p for p in check(repo))
    write(repo, ROWS, f"<!--src X={A}--><!--src Y=results/a.jsonl{{name=b}}--><!--src Z=results/a.jsonl{{name=d}}-->"
          "It took 41.3 ms<!--rec:Y:ms--> vs 66.89 ms<!--rec:X:median(ms)-->.<!--cmp:X,Z vary=machine-->\n")
    assert any("not the source" in p for p in check(repo))


def test_statistic_label_must_match(repo):
    write(repo, ROWS, f"Mean 66.89 ms<!--rec:{A}:median(ms)-->.\n")
    assert any("labelled mean" in p for p in check(repo))
    write(repo, ROWS, f"It took 66.88 ms<!--rec:{A}:min(ms)-->.\n")
    assert any("picks the min" in p for p in check(repo))
    write(repo, ROWS, f"Best run 66.88 ms<!--rec:{A}:min(ms)-->.\n")
    assert check(repo) == []


def test_unit_must_match_field(repo):
    write(repo, ROWS, f"Median 66.89 s<!--rec:{A}:median(ms)-->.\n")
    assert any("is in ms" in p for p in check(repo))


def test_aggregate_cannot_pool_machines_or_settings(repo):
    write(repo, ROWS, "Median 63.0 ms<!--rec:results/a.jsonl{boundary=e2e}:median(ms)-->.\n")
    assert any("differ on" in p for p in check(repo))
    write(repo, ROWS, "Ran 4<!--rec:results/a.jsonl{boundary=e2e}:count(ms)--> runs.\n")
    assert check(repo) == []


def test_lines_around_a_table_are_checked(repo):
    write(repo, ROWS, "| a | b |\n|---|---|\n| x | y |\nIt took 66.9 ms.\n")
    assert any("66.9" in p for p in check(repo))


def test_spec_with_file(repo):
    (repo / "scene.py").write_text("dt = 0.004\n")
    write(repo, ROWS, "Steps of 4 ms<!--spec:scene.py-->.\n")
    assert check(repo) == []
    write(repo, ROWS, "Steps of 5 ms<!--spec:scene.py-->.\n")
    assert any("does not appear" in p for p in check(repo))


def test_design_docs_exempt_unitless_and_dimension_numbers(repo):
    (repo / "docs").mkdir()
    (repo / "docs/spec.md").write_text("Plate 3/4 in thick, 2.5 wide; it settles in 66.9 ms.\n")
    write(repo, ROWS, "x\n")
    problems = check(repo, cfg=dict(CFG, design_docs=["docs/spec.md"]))
    assert len(problems) == 1 and "66.9" in problems[0]
