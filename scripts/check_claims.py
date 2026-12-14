#!/usr/bin/env python3
"""Fail when a published number does not match its committed record.

    python3 scripts/check_claims.py               # check the working tree
    python3 scripts/check_claims.py --rev HEAD     # check a commit (pre-push, CI)
    python3 scripts/check_claims.py --base origin/main --rev HEAD   # also require a review file

Scope: the documents in CONFIG["docs"] (README.md, docs/**). <!--claims:end--> on its own
line ends the scope only in CONFIG["scope_end_docs"] (text copied from another project).
This is a lint: it cannot tell whether a record is honest or a row choice fair.

1. A measurement (a number with a unit, a fraction, a decimal, a ratio, scientific
   notation) carries a record reference, or the check fails. Inline, after the number:
       66.88 ms<!--rec:results/x.jsonl{label=official}:median(result.median_ms)-->
   The part before the last ":" selects rows (path, {field=value,...} filters, optional
   @index); the expression after it is evaluated over those rows. A bare field path must
   have one value across the rows; median/mean/min/max/sum/count aggregate them, pct(a, b)
   is (a - b) / b * 100, ratio(a, b) is a / b, wilson_lo/wilson_hi(s, n) are the two-sided
   95% Wilson bounds. An expression must read a record field; a literal may only be a
   power of ten that scales one (*100, /1000). The rows one field reads must agree on
   CONFIG["impl_keys"] and ["option_keys"] (count() may pool). Several numbers before one
   marker take ";"-separated expressions in order. `<!--src NAME=path{...}-->` defines a
   short name for a row set used in the same file. The printed number must equal the
   record value rounded to the printed decimals; the statistic named next to it (median,
   mean, p90, min/best, max/worst, or a table header) must be the one computed, min() and
   max() need such a word, and a field named *_ms or *_s fixes the unit. Missing,
   uncommitted files, fields or rows fail.
   Tables: a `<!--table path{...}` comment before the table gives `cols:` (one entry per
   column, "|"-separated, "-" for unchecked, an optional {filter} prefix, then
   ","-separated expressions for the numbers in the cell), and each row names its rows
   with `<!--row:{...}-->`.
   A setting that is not a measurement takes `<!--spec:FILE-->` (FILE must contain the
   number, or it times or divided by 1000), `<!--spec-->` (only for CONFIG["spec_units"])
   or is listed in CONFIG["spec_phrases"]. In CONFIG["design_docs"], numbers without a
   unit or with a CONFIG["dimension_units"] unit are design values. A decimal without a
   unit counts as a measurement when CONFIG["bare_decimals"] is set, and every number does
   in a table column whose header names a unit or a statistic (p50, median, rate, ...).
   Code blocks other than CONFIG["code_fences"] languages may not hold measurements, and a
   code span holding only a number is checked as text.
2. Every record row a claim reads must name a commit that is an ancestor of the checked
   revision, and must not come from a dirty tree. Backticked commit hashes in the documents
   must also be ancestors.
3. Comparison wording (x, %, faster, vs, twice, outperforms, dropped from, ...) needs
   `<!--cmp:A,B vary=...-->` in the same paragraph, and each side must supply a number in
   that paragraph. Numbers from different machines or implementations under one heading
   need a cmp marker or a table `cmp:`. Both sides must have identical values for
   CONFIG["cmp_keys"]. Fields named in vary= may differ, but only fields from
   CONFIG["impl_keys"] (which machine or implementation) or CONFIG["option_keys"] (settings
   under test). If the machine or implementation differs, no option field may differ.
   There is no override.
4. Caveat phrases ("not directly comparable", ...) in or right after a comparison fail.
5. Wording that points at unpublished evidence or at how the docs were written fails.
6. With --base, a diff that changes the documents (or this check) must add or change a
   file under CONFIG["review_dir"] that lists findings in a table.
"""
from __future__ import annotations

import argparse
import ast
import csv
import fnmatch
import io
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------- repository config
CONFIG = {
    "docs": ["README.md", "docs/**/*.md"],
    "exclude": ["docs/reviews/**"],
    "leak_docs": ["README.md", "AGENTS.md", "docs/**/*.md"],
    "scope_end": "<!--claims:end-->",
    "scope_end_docs": [],
    "design_docs": [],
    "code_fences": ["sh", "bash", "zsh", "console", "shell", "python", "py", "json", "jsonl", "yaml",
                    "toml", "swift", "cpp", "c", "kotlin", "cmake", "make", "diff", "metal", "ini"],
    "review_dir": "docs/reviews",
    "gated": ["scripts/check_claims.py", "scripts/install_hooks.sh"],
    "commit_fields": ["env.git_commit", "manifest.commit", "git_commit", "commit"],
    "commit_patterns": [],
    "commit_files": [],
    "dimension_units": [],
    "foreign_repos": ["openpi", "FlashRT", "oMLX", "LIBERO", "upstream", "huggingface"],
    "dirty_fields": ["env.git_dirty", "git_dirty", "manifest.dirty"],
    "units": ["ms", "µs", "us", "ns", "s", "min", "h", "steps/s", "it/s", "updates/s", "samples/s",
              "chunks/s", "tok/s", "Hz", "GB", "GiB", "MB", "MiB", "TB", "%", "x", "×", "eps",
              "W", "mm", "µm", "pp", "points"],
    "spec_units": ["GB", "GiB", "TB", "W", "mm", "Hz"],
    "spec_phrases": ["128 GiB", "16 GiB", "48 GB", "128 GB", "450 W", "95% Wilson"],
    "version_words": ["Python", "MLX", "mlx-metal", "macOS", "NumPy", "PyTorch", "torch", "JAX",
                      "jaxlib", "CUDA", "driver", "Xcode", "Ubuntu", "version", "versions", "v",
                      "transformers", "Pillow", "pyarrow", "sentencepiece", "coremltools", "uv",
                      "LeRobot", "lerobot", "Gemma", "PCIe", "Metal", "TF32", "FP32"],
    "not_comparison": [r"(cosine|rel\.? rms|relative rms|rms error|action error|error)\s+"
                       r"(vs\.?|against|relative to)\s+(fp32|bf16|the fp32|10-step fp32)",
                       r"relative rms"],
    "cmp_keys": ["result.boundary", "result.cams", "result.horizon", "result.image_shape",
                 "result.prompt_tokens", "result.input_seed", "result.noise_seed", "result.seed",
                 "result.iters", "result.warmup", "result.checkpoint.sha256"],
    "cmp_required": ["result.boundary", "result.cams", "result.horizon"],
    "impl_keys": ["env.machine", "env.gpu_cores", "result.framework", "result.backend"],
    "option_keys": ["result.dtype", "result.weight_precision", "result.prefill_quant",
                    "result.calibration_sha256", "result.calibration_seeds", "result.num_steps",
                    "result.steps", "result.prefix_tokens", "result.image_tokens",
                    "result.text_positions", "result.image_keep_ratio", "result.expert_linear",
                    "result.expert_attention", "result.token_bucket", "result.quant"],
    "leak": [r"\bprivate\b", r"\bnon-public\b", r"\bnot public\b", r"\bunpublished\b",
             r"\binternal\b", r"available on request",
             r"not in this repository", r"\binterview", r"\b(system|my|your|the user'?s?) prompt",
             r"\bprompted\b", r"\bassistants?\b", r"\b(Claude|ChatGPT|Copilot)\b",
             r"\bLLM agents?\b", r"\bthis brief\b", r"\bkept (off|out of) (the )?repo"],
}
# ---------------------------------------------------------------- end of config

CAVEATS = re.compile(r"not (directly )?comparable|not identical|did not do identical work|"
                     r"different (timing )?boundar(y|ies)|for reference only|reference only|"
                     r"not like[- ]for[- ]like|apples[- ]to[- ]apples|\bcaveat|"
                     r"different amounts? of work|should not be compared|rough comparison|"
                     r"differs? from .{0,40} in these ways", re.I)
COMPARE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?(?-i:[×x])(?!\s?\d)(?![\w])|(?<![\w.])\d+\.\d+\s?(?-i:X)(?!\w)|"
                     r"\btwice as\b|\bhalf as\b|\b\d+-fold\b|"
                     r"\bbeats?\b|\boutperform\w*|\bahead of\b|"
                     r"\b(dropped|fell|rose|went|grew|improved|reduced|cut|came down) from\b|(?<![\d\s])\s?×\s?\d|\bfaster\b|\bslower\b|"
                     r"\bspeed-?ups?\b|%\s+(lower|higher|faster|slower|less|more|fewer|better|worse)|"
                     r"\b(lower|higher|better|worse) than\b|\brelative to\b|\bvs\.?(?!\w)|"
                     r"\bversus\b|\bcompared (with|to)\b|\btimes (as )?(fast|slow)", re.I)
MARKER = re.compile(r"<!--(.*?)-->", re.S)
CODE_SPAN = re.compile(r"`[^`\n]*`")
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*([\w+-]*)[^`]*$")
DELIM = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
LABELS = {"median": r"median|p50", "mean": r"\bmean\b|average", "p9x": r"\bp9\d\b",
          "min": r"\bmin(imum)?\b|\bbest\b|\blowest\b|\bfastest\b",
          "max": r"\bmax(imum)?\b|\bworst\b|\bhighest\b|\bslowest\b"}
FIELD_UNITS = [(r"(^|_)ms$", "ms"), (r"(^|_)(s|sec|seconds)$", "s"), (r"(^|_)us$", "µs"),
               (r"(^|_)hz$", "Hz"), (r"(^|_)(pct|percent)$", "%")]


def nocode(line):
    """Blanks code spans so a marker or comment written inside one is not read."""
    return CODE_SPAN.sub(lambda m: " " * len(m.group(0)), line)
LINK_TARGET = re.compile(r"\]\([^)\s]*\)|https?://\S+")
HEX = re.compile(r"`([0-9a-f]{7,40})`")
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
NUM = re.compile(r"(?<![\w.])(?<!\d\.)(?:(?<=[\s(\[])[−-]|^[−-])?"
                 r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][−+-]?\d+(?![\w.]))?"
                 r"(?:\s?×\s?10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?(?!\d|\.\d)")
WORD_UNITS = ["milliseconds", "millisecond", "microseconds", "seconds", "second", "minutes",
              "hours", "percent", "per second", "fps", "FPS", "MHz", "GHz", "kHz", "GB/s",
              "MB/s", "TFLOPS", "X"]
SPACE = "[ \u00a0\u2009\u202f*_~-]{0,8}"


class Fail(Exception):
    pass


# ---------------------------------------------------------------- files at a revision
class Tree:
    def __init__(self, root: Path, rev: str | None):
        self.root, self.rev = root, rev
        self._files = None

    def git(self, *args, check=True):
        p = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True)
        if check and p.returncode:
            raise Fail(f"git {' '.join(args)}: {p.stderr.strip()}")
        return p.stdout

    def files(self):
        if self._files is None:
            if self.rev:
                self._files = self.git("ls-tree", "-r", "--name-only", self.rev).splitlines()
            else:
                self._files = [p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                               if p.is_file() and ".git" not in p.relative_to(self.root).parts]
        return self._files

    def tracked(self, path):
        if self.rev:
            return self.exists(path)
        if not hasattr(self, "_tracked"):
            self._tracked = set(self.git("ls-files").splitlines())
        return path in self._tracked

    def exists(self, path):
        if not hasattr(self, "_set"):
            self._set = set(self.files())
        return path in self._set

    def read(self, path):
        if self.rev:
            p = subprocess.run(["git", "-C", str(self.root), "show", f"{self.rev}:{path}"],
                               capture_output=True)
            if p.returncode:
                raise Fail(f"record not found: {path}")
            return p.stdout.decode()
        f = self.root / path
        if not f.is_file():
            raise Fail(f"record not found: {path}")
        return f.read_text()

    def glob(self, patterns, exclude=()):
        out = []
        for f in self.files():
            if any(fnmatch.fnmatch(f, p) or (p.endswith("/**/*.md") and fnmatch.fnmatch(f, p.replace("/**/", "/")))
                   for p in patterns) and not any(fnmatch.fnmatch(f, x) for x in exclude):
                out.append(f)
        return sorted(out)


# ---------------------------------------------------------------- records
def parse_text_record(text):
    row = {"_text": text}
    for line in text.splitlines():
        pairs = re.findall(r"(?:^|\s)([\w.]+)=(\S+)", line)
        if len(pairs) > 1:
            for k, v in pairs:
                row.setdefault(k, v)
            continue
        m = re.match(r"\s*([^:=\t]+?)\s*(?:\([^)]*\))?\s*[:=]\s*(.+)$", line)
        if m and m.group(1) not in row:
            row[m.group(1).strip()] = m.group(2).strip()
    return row


class Records:
    def __init__(self, tree: Tree):
        self.tree, self.cache, self.used, self.trace = tree, {}, {}, []

    def load(self, path):
        if path not in self.cache:
            if not self.tree.tracked(path):
                raise Fail(f"record is not committed: {path}")
            text = self.tree.read(path)
            if path.endswith(".jsonl"):
                rows = [json.loads(l) for l in text.splitlines() if l.strip()]
            elif path.endswith(".json"):
                data = json.loads(text)
                rows = data if isinstance(data, list) else [data]
            elif path.endswith(".csv"):
                rows = list(csv.DictReader(io.StringIO(text)))
            else:
                rows = [parse_text_record(text)]
            self.cache[path] = rows
        return self.cache[path]

    def select(self, path, filters, index=None):
        rows = self.load(path)
        if index is not None:
            if index >= len(rows):
                raise Fail(f"{path}: no row @{index}")
            rows = [rows[index]]
        out = []
        for r in rows:
            ok = True
            for key, op, want in filters:
                try:
                    have = lookup(r, key)
                except Fail:
                    have = None
                if (scalar_text(have) == want) != (op == "="):
                    ok = False
                    break
            if ok:
                out.append(r)
        if not out:
            raise Fail(f"{path}{{{','.join(k + o + v for k, o, v in filters)}}}: no matching rows")
        for r in out:
            self.used[id(r)] = (path, r)
        self.trace.extend(out)
        return out


def scalar_text(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (list, dict)):
        return json.dumps(v, separators=(",", ":"))
    return str(v)


def lookup(row, path):
    cur = [row]
    parts = path if isinstance(path, list) else path.split(".")
    for part in parts:
        nxt = []
        if isinstance(part, str) and part.isdigit() and any(isinstance(c, list) for c in cur):
            part = int(part)  # inference_argv.21 in a filter
        for c in cur:
            if isinstance(c, list) and isinstance(part, int):
                if part >= len(c):
                    raise Fail(f"index {part} out of range")
                nxt.append(c[part])
            elif isinstance(c, list):
                nxt.extend(x[part] for x in c if isinstance(x, dict) and part in x)
                if not any(isinstance(x, dict) and part in x for x in c):
                    raise Fail(f"field missing: {'.'.join(map(str, parts))}")
            elif isinstance(c, dict) and part in c:
                nxt.append(c[part])
            else:
                raise Fail(f"field missing: {'.'.join(map(str, parts))}")
        cur = nxt
    return cur[0] if len(cur) == 1 else cur


def split_top(text, sep):
    out, depth, buf, quote = [], 0, "", False
    for ch in text:
        if ch == '"':
            quote = not quote
        if not quote:
            depth += ch in "({[" and 1 or 0
            depth -= ch in ")}]" and 1 or 0
        if ch == sep and depth == 0 and not quote:
            out.append(buf)
            buf = ""
        else:
            buf += ch
    out.append(buf)
    return [x.strip() for x in out]


RECORD_FILE = re.compile(r"\.(jsonl|json|csv|txt|log)$")
SOURCE = re.compile(r"^\s*([\w./-]+?)(\{[^}]*\})?(@\d+)?\s*(?::|$)")


def parse_filters(text):
    out = []
    for part in split_top(text.strip("{}"), ","):
        if not part:
            continue
        m = re.match(r"([\w.\[\]-]+)\s*(!=|=)\s*(.*)$", part)
        if not m:
            raise Fail(f"bad filter: {part}")
        out.append((m.group(1), m.group(2), m.group(3).strip().strip('"')))
    return out


class Sources:
    """Row sets named in a document: aliases and inline path{filters} specs."""

    def __init__(self, records: Records):
        self.records, self.alias, self.uniform = records, {}, []

    def parse(self, spec, base=None):
        """Returns (path, filters, index) for 'alias', 'path{...}', '{...}' (added to base)."""
        spec = spec.strip()
        m = re.match(r"^([\w./-]*)(\{[^}]*\})?(@\d+)?$", spec)
        if not m:
            raise Fail(f"bad source: {spec}")
        name, filt, idx = m.group(1), parse_filters(m.group(2) or ""), m.group(3)
        idx = int(idx[1:]) if idx else None
        if not name:
            if base is None:
                raise Fail(f"filters without a source: {spec}")
            path, bfilt, bidx = base
            return path, bfilt + filt, idx if idx is not None else bidx
        if name in self.alias:
            path, afilt, aidx = self.alias[name]
            return path, afilt + filt, idx if idx is not None else aidx
        if not RECORD_FILE.search(name):
            raise Fail(f"unknown source name: {name}")
        return name, filt, idx

    def rows(self, parsed):
        return self.records.select(*parsed)

    def is_source(self, name):
        return name in self.alias


# ---------------------------------------------------------------- expressions
def _same(values):
    vals = values if isinstance(values, list) else [values]
    if not vals:
        raise Fail("no values")
    if any(scalar_text(v) != scalar_text(vals[0]) for v in vals):
        raise Fail(f"values differ across rows: {sorted(set(map(scalar_text, vals)))[:5]}")
    return vals[0]


def _nums(values):
    vals = values if isinstance(values, list) else [values]
    try:
        return [float(v) for v in vals]
    except (TypeError, ValueError):
        raise Fail(f"not numeric: {vals[:3]}")


def _wilson(s, n, sign):
    """Two-sided 95% Wilson score bound for s successes in n trials, as a fraction."""
    z = statistics.NormalDist().inv_cdf(0.975)
    p, den = s / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return min(1.0, max(0.0, centre + sign * half))


FUNCS = {
    "median": lambda v: statistics.median(_nums(v)),
    "mean": lambda v: statistics.mean(_nums(v)),
    "min": lambda v: min(_nums(v)),
    "max": lambda v: max(_nums(v)),
    "sum": lambda v: sum(_nums(v)),
    "count": lambda v: len(v) if isinstance(v, list) else 1,
    "same": _same,
    "pct": lambda a, b: (float(a) - float(b)) / float(b) * 100.0,
    "ratio": lambda a, b: float(a) / float(b),
    "abs": lambda a: abs(float(a)),
    "wilson_lo": lambda s, n: _wilson(float(s), float(n), -1),
    "wilson_hi": lambda s, n: _wilson(float(s), float(n), 1),
}


AGGREGATES = {"median", "mean", "min", "max", "sum", "count", "same"}


def path_of(node):
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return path_of(node.value) + [node.attr]
    if isinstance(node, ast.Subscript):
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, (int, str)):
            return path_of(node.value) + [key.value]
    raise Fail("unsupported expression")


def evaluate(expr, sources: Sources, default, info=None):
    """Evaluates expr; field paths read rows of `default` or of a named source.

    Rows read by one field must agree on CONFIG["impl_keys"] and ["option_keys"], so an
    aggregate cannot pool machines or settings. info, if given, receives the field names
    read and the outer function."""
    try:
        tree = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        raise Fail(f"bad expression: {expr}")

    def field(node, pooled=False):
        parts = path_of(node)
        mark = len(sources.records.trace)
        if isinstance(parts[0], str) and sources.is_source(parts[0]) and len(parts) > 1:
            rows = sources.rows(sources.parse(parts[0]))
            parts = parts[1:]
        elif default is not None:
            rows = sources.rows(default)
        else:
            raise Fail(f"no source for {expr}")
        if pooled:  # a count may span configurations; it does not make a comparison
            del sources.records.trace[mark:]
        for k in [] if pooled else sources.uniform:
            seen = {scalar_text(_try(r, k)) for r in rows}
            if len(seen) > 1:
                raise Fail(f"the rows read for {'.'.join(map(str, parts))} differ on {k} "
                           f"({', '.join(sorted(map(str, seen)))}); select one configuration")
        vals = []
        for r in rows:
            v = lookup(r, parts)
            vals.extend(v if isinstance(v, list) else [v])
        return vals

    reads = []

    def scale(node):
        """A literal may only convert units: a power of ten in * or /."""
        v = node.value if isinstance(node, ast.Constant) else None
        if not isinstance(v, (int, float)) or v <= 0 or abs(math.log10(v) - round(math.log10(v))) > 1e-9:
            raise Fail(f"{expr}: a constant may only be a power of ten that scales a field")
        return float(v)

    def ev(node, raw=False, pooled=False):
        if isinstance(node, ast.Constant):
            raise Fail(f"{expr}: a constant may only be a power of ten that scales a field")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -float(ev(node.operand))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)) and (
                isinstance(node.left, ast.Constant) or isinstance(node.right, ast.Constant)):
            if isinstance(node.left, ast.Constant) and isinstance(node.op, ast.Mult):
                return scale(node.left) * float(ev(node.right))
            return float(ev(node.left)) * (scale(node.right) if isinstance(node.op, ast.Mult)
                                           else 1 / scale(node.right))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = float(ev(node.left)), float(ev(node.right))
            return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b,
                    ast.Div: a / b if b else float("nan")}[type(node.op)]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS:
            aggregate = node.func.id in AGGREGATES
            args = [ev(a, raw=aggregate, pooled=node.func.id == "count") for a in node.args]
            return FUNCS[node.func.id](*args)
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            vals = field(node, pooled)
            reads.append(node)
            return vals if raw else _same(vals)
        raise Fail(f"unsupported expression: {expr}")

    try:
        value = float(ev(tree))
        if not reads:
            raise Fail(f"{expr} reads no record field")
        if info is not None:
            info["fields"] = [path_of(r)[-1] for r in reads]
            info["outer"] = tree.func.id if isinstance(tree, ast.Call) and \
                isinstance(tree.func, ast.Name) else None
            info["plain"] = len(reads) == 1 and (isinstance(tree, (ast.Name, ast.Attribute, ast.Subscript))
                                                 or (info["outer"] in ("median", "mean", "min", "max")
                                                     and len(tree.args) == 1))
        return value
    except (TypeError, ValueError, ZeroDivisionError, statistics.StatisticsError) as e:
        raise Fail(f"{expr} does not give a number: {e}")


# ---------------------------------------------------------------- numbers in text
LONE_NUMBER = re.compile(r"^`\s*[−-]?[\d.,]+\s*[A-Za-zµ%×/]{0,10}\s*`$")


def mask(text):
    """Blanks comments, code spans (except a lone number such as `19 ms`), link targets,
    emphasis and HTML spaces, keeping offsets."""
    text = MARKER.sub(lambda m: " " * len(m.group(0)), text)
    text = CODE_SPAN.sub(lambda m: (" " + m.group(0)[1:-1] + " ") if LONE_NUMBER.match(m.group(0))
                         else " " * len(m.group(0)), text)
    text = LINK_TARGET.sub(lambda m: " " * len(m.group(0)), text)
    text = re.sub(r"&(nbsp|thinsp|#8201|#8239|#160);", lambda m: " " * len(m.group(0)), text)
    return re.sub(r"\*\*|\*|__", lambda m: " " * len(m.group(0)), text)


def number_value(token):
    token = token.replace("−", "-").replace(",", "")
    e = re.match(r"(-?[\d.]+)[eE]([+-]?\d+)$", token)
    if e:
        mant, exp = e.group(1), int(e.group(2))
        decimals = len(mant.split(".")[1]) if "." in mant else 0
        return float(mant) * 10 ** exp, 0.5 * 10 ** (exp - decimals)
    m = re.match(r"(-?[\d.]+)\s?×\s?10(\S+)$", token)
    if m:
        mant, exp = m.group(1), int(m.group(2).translate(SUPERSCRIPT))
        decimals = len(mant.split(".")[1]) if "." in mant else 0
        return float(mant) * 10 ** exp, 0.5 * 10 ** (exp - decimals)
    decimals = len(token.split(".")[1]) if "." in token else 0
    return float(token), 0.5 * 10 ** -decimals


def numbers(masked, cfg, context="", design=False):
    """Lists [start, end, token, is_measurement, unit] for each number in masked text.

    context is the previous line, so a version word that ends it still applies. In a design
    document (CONFIG["design_docs"]) a number without a unit or with a dimension unit is a
    design value, not a measurement."""
    units = sorted(set(cfg["units"]) | set(WORD_UNITS), key=len, reverse=True)
    unit_re = re.compile(SPACE + r"(" + "|".join(re.escape(u) for u in units) +
                         r"|[A-Za-z]+/s|[A-Za-z]+ per second)(?!\w)")
    version = re.compile(r"\b(" + "|".join(re.escape(w) for w in cfg["version_words"]) +
                         r")[\s-]*$")
    found = []
    for m in NUM.finditer(masked):
        start, end, token = m.start(), m.end(), m.group(0)
        after = masked[end:end + 40]
        um = unit_re.match(after)
        if um and um.group(1) in ("x", "×") and re.match(r"\s?\d", after[um.end():]):
            um = None  # a dimension such as 224 × 224, not a ratio
        if not um and re.match(r"[A-Za-z_]", after[:1]):
            if "." not in token:
                continue  # part of an identifier such as 31e5462 or 4090s
            um = re.match(r"([A-Za-z]+)", after)  # a decimal glued to a unit: 79.7fps
        if version.search((context + "\n" + masked[:start])[-30:]) and not um \
                and len(token.split(".")[-1]) <= 2 and token.count(".") <= 1 and "e" not in token.lower():
            continue
        unit = um.group(1) if um else ""
        found.append([start, end + (um.end() if um else 0), token, bool(unit) or "×" in token
                      or "e" in token.lower() or ("." in token and cfg.get("bare_decimals", True)),
                      unit])
    for a, b in zip(found, found[1:]):
        gap = masked[a[1]:b[0]]
        if gap.strip() == "/" or gap == " of ":
            a[3] = b[3] = True
        if gap.strip() in ("–", "—", "-", "to") and b[4] and not a[4]:
            a[3], a[4] = b[3], b[4]  # the lower end of a range such as 10 to 13 Hz
    if design:
        for x in found:
            if not x[4] or x[4] in cfg.get("dimension_units", []):
                x[3] = False
    return found


HEADER_STATS = re.compile(r"\b(p\d\d|median|mean|latency|throughput|rate|success\w*|error|"
                          r"speed|speed-?up|ratio|duration|accuracy|lag|rms|jitter|fps|cosine|score)\b", re.I)


def header_labels(header):
    """The statistics a table header names in order; "range" stands for min and max."""
    out = []
    pat = "|".join(f"(?P<{k}>{v})" for k, v in LABELS.items()) + r"|(?P<range>\b(range|spread)\b)"
    for m in re.finditer(pat, header, re.I):
        out += ["min", "max"] if m.lastgroup == "range" else [m.lastgroup]
    return out


def header_unit(header, cfg):
    """The unit a table header names, as in "p50 (ms)" or "Median, ms"."""
    for u in sorted(cfg["units"], key=len, reverse=True):
        if re.search(r"(\(|,\s|^\s*|\s)" + re.escape(u) + r"\s*(\)|$)", header):
            return u
    return ""


def header_measures(header, cfg):
    """True when a table header names a unit or a statistic, so its column is measured."""
    units = "|".join(re.escape(u) for u in sorted(cfg["units"], key=len, reverse=True)
                     if u not in ("x", "×"))  # a lone x header is a coordinate
    return bool(HEADER_STATS.search(header) or
                re.search(r"(\(|,\s|^\s*|\s)(" + units + r")\s*(\)|$)", header))


def comparison_text(masked, cfg):
    text = masked
    for pat in cfg["not_comparison"]:
        text = re.sub(pat, lambda m: " " * len(m.group(0)), text, flags=re.I)
    return COMPARE.search(text)


# ---------------------------------------------------------------- the check
class Checker:
    def __init__(self, root, rev=None, cfg=None):
        self.cfg = cfg or CONFIG
        self.tree = Tree(Path(root), rev)
        self.records = Records(self.tree)
        self.problems, self.claims = [], 0
        self._ancestors = None

    def fail(self, where, msg):
        self.problems.append(f"{where}: {msg}")

    def ancestors(self):
        if self._ancestors is None:
            self._ancestors = set(self.tree.git("rev-list", self.tree.rev or "HEAD").split())
        return self._ancestors

    def commit_ok(self, sha):
        return any(a.startswith(sha) for a in self.ancestors())

    # documents ---------------------------------------------------------------
    def run(self, base=None):
        for doc in self.tree.glob(self.cfg["docs"], self.cfg["exclude"]):
            self.check_doc(doc)
        self.check_records()
        for doc in self.tree.glob(self.cfg["leak_docs"]) + self.tree.glob([self.cfg["review_dir"] + "/*.md"]):
            self.check_leaks(doc)
        if base:
            self.check_review(base)
        return self.problems

    def lines(self, doc):
        lines = self.tree.read(doc).splitlines()
        end = self.cfg.get("scope_end")
        if end and doc in self.cfg.get("scope_end_docs", []):
            ends = [i for i, line in enumerate(lines) if line.strip() == end]
            if ends:
                return lines[:ends[0]]
        return lines

    def check_doc(self, doc):
        lines = self.lines(doc)
        sources = Sources(self.records)
        text = "\n".join(lines)
        for m in MARKER.finditer(text):
            d = re.match(r"src\s+(\w+)\s*=\s*(\S+)\s*$", m.group(1).strip())
            if d:
                try:
                    sources.alias[d.group(1)] = sources.parse(d.group(2))
                except Fail as e:
                    self.fail(f"{doc}:{text[:m.start()].count(chr(10)) + 1}", str(e))
        blocks, block, fence, comment = [], [], None, None
        for n, line in enumerate(lines, 1):
            fm = FENCE.match(line) if comment is None else None
            if fm and (fence is None or (fm.group(1)[0] == fence[0] and len(fm.group(1)) >= len(fence)
                                         and not fm.group(2))):
                if fence is None:
                    fence, lang = fm.group(1), fm.group(2).lower()
                else:
                    fence = None
                continue
            if fence is not None:
                if lang not in self.cfg.get("code_fences", []):
                    self.check_fenced(doc, n, line)
                continue
            if comment is not None:
                comment[1] += "\n" + line
                if "-->" in line:
                    block.append(tuple(comment))
                    comment = None
                continue
            plain = nocode(line)
            if "<!--" in plain and "-->" not in plain.split("<!--", 1)[1]:
                comment = [n, line]
                continue
            if line.strip():
                block.append((n, line))
            elif block:
                blocks.append(block)
                block = []
        if block:
            blocks.append(block)
        sources.uniform = self.cfg["impl_keys"] + self.cfg["option_keys"]
        compares, section = [], {"start": None, "rows": [], "cmp": False}
        for i, b in enumerate(blocks):
            if b[0][1].lstrip().startswith("#"):
                self.check_section(doc, section)
                section = {"start": b[0][0], "rows": [], "cmp": False}
            mark = len(self.records.trace)
            delim = [k for k, (_, line) in enumerate(b) if DELIM.match(nocode(line))]
            if delim and delim[0] > 0:
                k0 = delim[0] - 1
                k1 = k0
                while k1 < len(b) and "|" in nocode(b[k1][1]):
                    k1 += 1
                prose = b[:k0] + b[k1:]
                is_cmp = self.check_table(doc, b, sources, blocks[i - 1] if i else None, b[k0:k1])
                prose = [x for x in prose if not x[1].lstrip().startswith("<!--table")]
                if prose:
                    is_cmp = self.check_prose(doc, prose, sources) or is_cmp
            else:
                is_cmp = self.check_prose(doc, b, sources)
            section["rows"].extend(self.records.trace[mark:])
            if is_cmp:
                compares.append(i)
                section["cmp"] = True
        self.check_section(doc, section)
        for i in compares:
            for b in blocks[i:i + 3]:
                for n, line in b:
                    for m in CAVEATS.finditer(mask(line)):
                        self.fail(f"{doc}:{n}", f"caveat next to a comparison: '{m.group(0)}' "
                                  "(cut the comparison instead)")
        foreign = re.compile(r"\b(" + "|".join(map(re.escape, self.cfg["foreign_repos"])) +
                             r")\b[^`]{0,24}$", re.I)
        for n, line in enumerate(lines, 1):
            for m in HEX.finditer(line):
                sha = m.group(1)
                if foreign.search(line[:m.start()]):
                    continue  # another project's commit
                if re.search(r"\d", sha) and re.search(r"[a-f]", sha) and not self.commit_ok(sha):
                    self.fail(f"{doc}:{n}", f"commit {sha} is not in this revision's history")

    def check_fenced(self, doc, n, line):
        """Text in a code block cannot carry a marker, so it may not hold measurements."""
        masked = mask(line)
        for start, end, token, measured, unit in numbers(masked, self.cfg):
            if measured and unit:
                self.fail(f"{doc}:{n}", f"measurement '{masked[start:end].strip()}' in a code "
                          "block (it cannot carry a record reference; move it out or cut it)")
        cm = comparison_text(masked, self.cfg)
        if cm:
            self.fail(f"{doc}:{n}", f"comparison ('{cm.group(0)}') in a code block")

    def check_section(self, doc, section):
        """Numbers from different machines or implementations under one heading are a
        comparison, with or without comparison words."""
        impls = {}
        for r in section["rows"]:
            key = tuple(None if _try(r, k) is None else scalar_text(_try(r, k))
                        for k in self.cfg["impl_keys"])
            if any(v is not None for v in key):
                impls.setdefault(key, r)
        clash = any(a != b and b is not None and a is not None
                    for x in impls for y in impls for a, b in zip(x, y))
        if clash and not section["cmp"]:
            names = sorted("/".join(str(v) for v in key if v is not None) for key in impls)
            self.fail(f"{doc}:{section['start'] or 1}", "numbers in this section come from "
                      f"different machines or implementations ({'; '.join(names)}) with no "
                      "<!--cmp--> marker or table cmp:")

    def bind(self, doc, n, line, sources, default=None, context=""):
        """Checks rec/spec markers on one line; returns the set of covered number starts."""
        masked = mask(line)
        nums = numbers(masked, self.cfg, mask(context), design=doc in self.cfg.get("design_docs", []))
        covered = set()
        for m in MARKER.finditer(nocode(line)):
            body = m.group(1).strip()
            before = [x for x in nums if x[1] <= m.start() and x[0] not in covered]
            if body.startswith("spec:"):
                if not before or re.search(r"\S", masked[before[-1][1]:m.start()]):
                    self.fail(f"{doc}:{n}", "<!--spec:FILE--> must follow a number directly")
                elif not self.spec_in_file(before[-1][2], body[5:].strip()):
                    self.fail(f"{doc}:{n}", f"{before[-1][2]} does not appear in {body[5:].strip()} "
                              "(as written, or scaled by 1000)")
                else:
                    covered.add(before[-1][0])
                continue
            if body == "spec":
                if not before or not before[-1][4] in self.cfg["spec_units"]:
                    self.fail(f"{doc}:{n}", "<!--spec--> only marks a number with a spec unit "
                              f"({', '.join(self.cfg['spec_units'])})")
                elif re.search(r"\S", masked[before[-1][1]:m.start()]):
                    self.fail(f"{doc}:{n}", "<!--spec--> must follow the number directly")
                else:
                    covered.add(before[-1][0])
                continue
            if not body.startswith("rec:"):
                continue
            spec = body[4:]
            src = default
            sm = SOURCE.match(spec)
            if sm and (sm.group(2) or sm.group(3) or RECORD_FILE.search(sm.group(1))
                       or sources.is_source(sm.group(1))) and spec[sm.end() - 1:sm.end()] == ":":
                try:
                    src = sources.parse(spec[:sm.end() - 1])
                except Fail as e:
                    self.fail(f"{doc}:{n}", str(e))
                    continue
                spec = spec[sm.end():]
            exprs = split_top(spec, ";")
            if len(before) < len(exprs):
                self.fail(f"{doc}:{n}", f"marker has {len(exprs)} expressions but only "
                          f"{len(before)} numbers precede it")
                continue
            targets = before[-len(exprs):]
            if re.search(r"[A-Za-z0-9]", masked[targets[-1][1]:m.start()]):
                self.fail(f"{doc}:{n}", "a rec marker must follow its number (and unit) directly")
                continue
            for (start, end, token, _, unit), expr in zip(targets, exprs):
                covered.add(start)
                lab = None
                if re.search(r"\(\s*$", masked[:start]) and re.match(r"\s*[–-]\s*[\d.]", masked[end:]):
                    lab = "min"
                elif re.search(r"\([\d.]+\s*[–-]\s*$", masked[:start]) and re.match(r"\s*\)", masked[end:]):
                    lab = "max"
                self.compare(doc, n, token, expr, sources, src, unit,
                             mask(context) + " " + masked[:start], lab)
        return nums, covered

    def spec_in_file(self, token, path):
        if not self.tree.tracked(path):
            return False
        value = number_value(token)[0]
        for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", self.tree.read(path)):
            v = float(m.group(0))
            if any(abs(v * f - value) <= 1e-9 * max(1, abs(value)) for f in (1, 1000, 0.001)):
                return True
        return False

    def compare(self, doc, n, token, expr, sources, src, unit="", before="", label=None):
        self.claims += 1
        info = {}
        try:
            want = evaluate(expr, sources, src, info)
        except Fail as e:
            self.fail(f"{doc}:{n}", f"{token}: {e}")
            return
        shown, tol = number_value(token)
        if abs(want - shown) > tol * (1 + 1e-9) + 1e-12:
            self.fail(f"{doc}:{n}", f"{token} does not match the record ({expr} = {want:.6g})")
        # the statistic named in the text must be the one computed
        outer = info.get("outer") if info.get("outer") in ("median", "mean", "min", "max") else None
        kind = outer if outer in ("min", "max") else None
        if kind is None and info.get("plain"):
            for k, pat in LABELS.items():
                if re.search(pat, str(info["fields"][0]).replace("_", " "), re.I):
                    kind = k
        kind = kind or outer
        if label is None:
            near, pos = before[-40:], -1
            for k, pat in LABELS.items():
                for m in re.finditer(pat, near, re.I):
                    if m.start() > pos:
                        label, pos = k, m.start()
        if kind and label and kind != label:
            self.fail(f"{doc}:{n}", f"{token} is labelled {label} but the expression gives {kind}")
        if outer in ("min", "max") and label not in ("min", "max"):
            self.fail(f"{doc}:{n}", f"{token} picks the {info['outer']} of several rows; say so "
                      "(min, max, best, worst) next to it")
        if info.get("plain") and unit:
            for pat, want_unit in FIELD_UNITS:
                if re.search(pat, str(info["fields"][0]), re.I) and unit not in (
                        want_unit, {"µs": "us"}.get(want_unit, want_unit)):
                    self.fail(f"{doc}:{n}", f"{token} {unit}: the field {info['fields'][0]} is in "
                              f"{want_unit}")

    def uncovered(self, doc, n, line, nums, covered):
        masked = mask(line)
        for start, end, token, measured, unit in nums:
            if not measured or start in covered:
                continue
            if any(m.start() <= start < m.end() for p in self.cfg["spec_phrases"]
                   for m in re.finditer(re.escape(p), masked)):
                continue
            self.fail(f"{doc}:{n}", f"measurement '{masked[start:end].strip()}' has no record "
                      "reference (<!--rec:...-->)")

    def check_prose(self, doc, block, sources):
        cmp_found, cmp_markers = False, []
        prev = ""
        mark = len(self.records.trace)
        for n, line in block:
            nums, covered = self.bind(doc, n, line, sources, context=prev)
            prev = line
            self.uncovered(doc, n, line, nums, covered)
            if comparison_text(mask(line), self.cfg):
                cmp_found = (n, comparison_text(mask(line), self.cfg).group(0))
            for m in MARKER.finditer(nocode(line)):
                if m.group(1).strip().startswith("cmp:"):
                    cmp_markers.append((n, m.group(1).strip()[4:]))
        cited = {id(r) for r in self.records.trace[mark:]}
        for n, spec in cmp_markers:
            for name, rows in self.check_cmp_marker(doc, n, spec, sources):
                if cited and not cited & {id(r) for r in rows}:
                    self.fail(f"{doc}:{n}", f"cmp side {name} is not the source of any number "
                              "in this paragraph")
        if cmp_found and not cmp_markers:
            self.fail(f"{doc}:{cmp_found[0]}", f"comparison ('{cmp_found[1]}') without a "
                      "<!--cmp:A,B--> marker naming both records")
        return bool(cmp_found or cmp_markers)

    def check_cmp_marker(self, doc, n, spec, sources):
        parts = spec.split(" vary=")
        names = split_top(parts[0], ",")
        vary = set(split_top(parts[1], ",")) if len(parts) > 1 else set()
        if len(names) < 2:
            self.fail(f"{doc}:{n}", "cmp needs at least two record sets")
            return []
        mark = len(self.records.trace)
        try:
            sides = [(name, sources.rows(sources.parse(name))) for name in names]
        except Fail as e:
            self.fail(f"{doc}:{n}", f"cmp: {e}")
            return []
        finally:
            del self.records.trace[mark:]
        ids = [frozenset(id(r) for r in rows) for _, rows in sides]
        if len(set(ids)) < len(ids):
            self.fail(f"{doc}:{n}", "cmp sides select the same rows")
        for msg in self.cmp_problems(sides, vary):
            self.fail(f"{doc}:{n}", f"comparison: {msg}")
        return sides

    def cmp_problems(self, sides, vary):
        cfg, out = self.cfg, []
        allowed = set(cfg["impl_keys"]) | set(cfg["option_keys"])
        for k in vary - allowed:
            out.append(f"{k} cannot be varied (only {', '.join(sorted(allowed))})")
        differ = []
        for key in cfg["cmp_keys"] + cfg["impl_keys"] + cfg["option_keys"]:
            values = []
            for name, rows in sides:
                vals = set()
                for r in rows:
                    try:
                        vals.add(scalar_text(lookup(r, key)))
                    except Fail:
                        vals.add(None)
                if len(vals) > 1:
                    out.append(f"{name} is not uniform on {key}: {sorted(map(str, vals))}")
                values.append(vals.pop() if len(vals) == 1 else None)
            if all(v is None for v in values):
                if key in cfg["cmp_required"]:
                    out.append(f"{key} is not recorded")
                continue
            if any(v is None for v in values) and key not in vary:
                out.append(f"{key} is recorded on one side only")
            if len(set(values)) > 1:
                differ.append(key)
                if key not in vary:
                    out.append(f"sides differ on {key}: " + ", ".join(
                        f"{name}={v}" for (name, _), v in zip(sides, values)))
        impl = [k for k in differ if k in cfg["impl_keys"]]
        opts = [k for k in differ if k in cfg["option_keys"]]
        if impl and opts:
            out.append(f"different machine or implementation ({', '.join(impl)}) with different "
                       f"settings or work ({', '.join(opts)})")
        return out

    def check_table(self, doc, block, sources, prev, rows):
        spec_text = None
        prev_comment = prev and all(line.lstrip().startswith("<!--") for _, line in prev)
        for n, line in block + (prev if prev_comment else []):
            m = MARKER.search(line)
            if m and m.group(1).lstrip().startswith("table") and spec_text is None:
                spec_text = (n, m.group(1).strip()[5:])
        cols, base, cmp_spec = None, None, None
        if spec_text:
            n0, body = spec_text
            head, _, rest = body.partition("\n")
            try:
                base = sources.parse(head.strip()) if head.strip() else None
            except Fail as e:
                self.fail(f"{doc}:{n0}", str(e))
            for line in rest.splitlines():
                key, _, val = line.strip().partition(":")
                if key == "cols":
                    cols = [c.strip() for c in val.split("|")]
                elif key == "cmp":
                    cmp_spec = val.strip()
        cmp_word = None
        impl_seen = {}
        measured_cols = set()
        for i, (n, line) in enumerate(rows):
            cells = split_cells(line)
            is_body = i >= 2
            if i == 1:
                continue
            if i == 0:
                measured_cols = {j for j, c in enumerate(cells) if header_measures(mask(c), self.cfg)}
            if comparison_text(mask(line), self.cfg):
                cmp_word = (n, comparison_text(mask(line), self.cfg).group(0))
            row_src = None
            for m in MARKER.finditer(nocode(line)):
                if m.group(1).strip().startswith("row:"):
                    try:
                        row_src = sources.parse(m.group(1).strip()[4:], base)
                    except Fail as e:
                        self.fail(f"{doc}:{n}", str(e))
            if i == 0:
                headers = cells
            for j, cell in enumerate(cells):
                expr_spec = cols[j] if cols and j < len(cols) else "-"
                masked = mask(cell)
                nums = numbers(masked, self.cfg, design=doc in self.cfg.get("design_docs", []))
                if is_body and j in measured_cols:  # the header names a unit or statistic
                    design = doc in self.cfg.get("design_docs", [])
                    for x in nums:
                        x[3] = x[3] or not (design and (not x[4] or x[4] in self.cfg["dimension_units"]))
                covered = set()
                if is_body and expr_spec != "-" and row_src is None:
                    self.fail(f"{doc}:{n}", "table row has no <!--row:...--> marker")
                elif is_body and expr_spec != "-":
                    fm = re.match(r"\s*(\{[^}]*\})\s*(.*)$", expr_spec)
                    src = row_src
                    if fm:
                        src = (row_src[0], row_src[1] + parse_filters(fm.group(1)), row_src[2])
                        expr_spec = fm.group(2)
                    exprs = split_top(expr_spec, ",")
                    if len(nums) != len(exprs):
                        self.fail(f"{doc}:{n}", f"column {j + 1} has {len(nums)} numbers, the "
                                  f"table comment gives {len(exprs)} expressions")
                    head = mask(headers[j]) if j < len(headers) else ""
                    labels = header_labels(head)
                    if len(labels) != len(nums):
                        labels = labels[:1] * len(nums) if len(labels) == 1 else [None] * len(nums)
                    for (start, _, token, _, unit), expr, lab in zip(nums, exprs, labels):
                        covered.add(start)
                        self.compare(doc, n, token, expr, sources, src, unit or header_unit(head, self.cfg),
                                     head + " " + masked[:start], lab)
                    try:
                        rs = sources.rows(src)
                        for r in rs:
                            impl_seen.setdefault(tuple(scalar_text(_try(r, k)) for k in self.cfg["impl_keys"]), n)
                    except Fail as e:
                        self.fail(f"{doc}:{n}", str(e))
                cov2 = set()
                for m in MARKER.finditer(nocode(cell)):
                    body = m.group(1).strip()
                    if body.startswith(("rec:", "spec")):
                        _, c = self.bind(doc, n, cell, sources, row_src)
                        cov2 |= c
                        break
                self.uncovered(doc, n, cell, nums, covered | cov2)
        if cmp_spec is not None:
            self.check_table_cmp(doc, spec_text[0], cmp_spec, rows, cols, base, sources)
        elif len(impl_seen) > 1:
            self.fail(f"{doc}:{rows[0][0]}", "table rows come from different machines or "
                      "implementations; add cmp: to its table comment")
        if cmp_word and cmp_spec is None:
            self.fail(f"{doc}:{cmp_word[0]}", f"comparison ('{cmp_word[1]}') in a table without "
                      "cmp: in its table comment")
        return bool(cmp_word or cmp_spec is not None or len(impl_seen) > 1)

    def check_table_cmp(self, doc, n0, spec, rows, cols, base, sources):
        """cmp: group=k1,k2 vary=k3 -- rows equal on the group keys are compared, per column."""
        mark = len(self.records.trace)
        try:
            self._check_table_cmp(doc, n0, spec, rows, cols, base, sources)
        finally:
            del self.records.trace[mark:]

    def _check_table_cmp(self, doc, n0, spec, rows, cols, base, sources):
        opts = dict(re.findall(r"(\w+)=(\S+)", spec))
        group_keys = split_top(opts.get("group", ""), ",") if opts.get("group") else []
        vary = set(split_top(opts.get("vary", ""), ",")) if opts.get("vary") else set()
        by_col = {}
        for i, (n, line) in enumerate(rows[2:]):
            row_src = None
            for m in MARKER.finditer(nocode(line)):
                if m.group(1).strip().startswith("row:"):
                    try:
                        row_src = sources.parse(m.group(1).strip()[4:], base)
                    except Fail:
                        pass
            if row_src is None:
                continue
            filtered = any(re.match(r"\s*\{", c) for c in cols or [])
            for j, c in enumerate(cols or []):
                if c == "-" or (filtered and not re.match(r"\s*\{", c)):
                    continue  # with per-column filters, unfiltered columns describe the row
                fm = re.match(r"\s*(\{[^}]*\})", c)
                src = (row_src[0], row_src[1] + (parse_filters(fm.group(1)) if fm else []), row_src[2])
                try:
                    rs = sources.rows(src)
                except Fail:
                    continue
                gkey = tuple(scalar_text(_try(rs[0], k)) for k in group_keys)
                by_col.setdefault((j, gkey), []).append((f"row {n}", rs))
        for (j, gkey), sides in sorted(by_col.items()):
            if len(sides) < 2:
                continue
            for msg in self.cmp_problems(sides, vary):
                self.fail(f"{doc}:{n0}", f"table comparison (column {j + 1}, group {gkey}): {msg}")

    # records ---------------------------------------------------------------
    def check_records(self):
        seen = set()
        for path, row in self.records.used.values():
            commit = None
            for f in self.cfg["commit_fields"]:
                v = _try(row, f)
                if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{7,40}", v):
                    commit = v
                    break
            texts = [row["_text"]] if "_text" in row else []
            if commit is None:  # directory-style records name the build in a sibling file
                for name in self.cfg.get("commit_files", []):
                    sib = (Path(path).parent / name).as_posix()
                    if self.tree.exists(sib):
                        texts.append(self.tree.read(sib))
            for text in texts if commit is None else []:
                for pat in self.cfg["commit_patterns"]:
                    m = re.search(pat, text, re.M)
                    if m:
                        commit = m.group(1)
                        break
                if commit:
                    break
            for f in self.cfg["dirty_fields"]:
                if str(_try(row, f)).strip().lower() in ("true", "yes", "1", "dirty"):
                    key = (path, "dirty")
                    if key not in seen:
                        seen.add(key)
                        self.fail(path, "a cited row was recorded from a dirty tree")
            key = (path, commit)
            if key in seen:
                continue
            seen.add(key)
            if commit is None:
                self.fail(path, "a cited row names no commit")
            elif not self.commit_ok(commit):
                self.fail(path, f"a cited row names commit {commit}, which is not in this "
                          "revision's history")

    # wording ---------------------------------------------------------------
    def check_leaks(self, doc):
        pats = [re.compile(p, re.I) for p in self.cfg["leak"]]
        for n, line in enumerate(self.lines(doc), 1):
            for p in pats:
                for m in p.finditer(line):
                    self.fail(f"{doc}:{n}", f"wording points at unpublished evidence or at how "
                              f"the docs were written: '{m.group(0)}'")

    # review gate -----------------------------------------------------------
    def check_review(self, base):
        head = self.tree.rev or "HEAD"
        try:
            merge_base = self.tree.git("merge-base", base, head).strip()
        except Fail as e:
            self.fail("review", str(e))
            return
        names = self.tree.git("diff", "--name-only", merge_base, head).split() if self.tree.rev \
            else self.tree.git("diff", "--name-only", merge_base).split()
        docs = set(self.tree.glob(self.cfg["docs"], self.cfg["exclude"]))
        claim_files = []
        for f in names:
            if f in self.cfg["gated"]:
                claim_files.append(f)
            elif f in docs or (f not in self.tree.files() and any(
                    fnmatch.fnmatch(f, p) for p in self.cfg["docs"]) and not any(
                    fnmatch.fnmatch(f, x) for x in self.cfg["exclude"])):
                rng = [merge_base, head] if self.tree.rev else [merge_base]
                diff = self.tree.git("diff", "-U0", *rng, "--", f)
                if any(l[:1] in "+-" and not l.startswith(("+++", "---")) and l[1:].strip()
                       for l in diff.splitlines()):
                    claim_files.append(f)
        reviews = [f for f in names if f.startswith(self.cfg["review_dir"] + "/")
                   and f.endswith(".md") and f in self.tree.files()]
        if claim_files and not reviews:
            self.fail("review", f"{', '.join(claim_files)} changed; add the independent "
                      f"review under {self.cfg['review_dir']}/ in the same change")
        for f in reviews:
            text = self.tree.read(f).splitlines()
            body = [i for i, line in enumerate(text) if DELIM.match(line)]
            if not body or not any("|" in line for line in text[body[0] + 1:body[0] + 2]):
                self.fail(f, "a review lists its findings in a table (id | where | finding | "
                          "resolution), one row per finding")


def _try(row, key):
    try:
        return lookup(row, key)
    except Fail:
        return None


def split_cells(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells, buf, tick, i = [], "", False, 0
    while i < len(s):
        if s.startswith("<!--", i):
            j = s.find("-->", i)
            j = len(s) if j < 0 else j + 3
            buf += s[i:j]
            i = j
            continue
        ch = s[i]
        if ch == "`":
            tick = not tick
        if ch == "|" and not tick and (i == 0 or s[i - 1] != "\\"):
            cells.append(buf)
            buf = ""
        else:
            buf += ch
        i += 1
    cells.append(buf)
    return cells


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--rev", help="check this commit instead of the working tree")
    ap.add_argument("--base", help="also require a review file if claims changed since this ref")
    args = ap.parse_args(argv)
    try:
        checker = Checker(args.root, args.rev)
        problems = checker.run(args.base)
    except Fail as e:
        problems = [str(e)]
        checker = None
    for p in problems:
        print(p)
    count = checker.claims if checker else 0
    print(f"check_claims: {count} claim(s) checked against records, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
