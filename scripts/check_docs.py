"""Documentation gate: keep current docs free of history, issue links and dates.

Current docs describe present behaviour and its reason
(see ``docs/development/documentation.md``). History belongs in the pull
request, the issue, or git. This stdlib-only script fails on the patterns that
reliably mark history or snapshots:

``issue-ref``
    A ``#123``-style issue or pull-request number (three or more digits).
``history-word``
    Phrasing that narrates a change instead of stating behaviour:
    ``previously``, ``formerly``, ``no longer``, ``as of`` and
    ``used to <verb>`` outside the passive ``is/are/be/been used to``.
``iso-date``
    An ISO ``YYYY-MM-DD`` date in prose. Code spans and fenced blocks are
    exempt, and a line carrying ``<!-- date-ok -->`` is skipped.
``no-toc``
    A file over 400 lines with no table of contents. Pages built by MkDocs
    count as having one while ``mkdocs.yml`` enables the ``toc`` extension;
    other files need a ``Contents`` / ``Table of contents`` heading.

Scope: ``README.md``, ``CONTRIBUTING.md``, ``AGENTS.md`` and ``docs/**/*.md``,
minus the plan archive, the changelog include, and generated pages.

Usage::

    uv run python scripts/check_docs.py
"""

from __future__ import annotations

import pathlib
import re
import sys
from collections.abc import Iterator

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

ROOT_FILES = ("README.md", "CONTRIBUTING.md", "AGENTS.md")

#: Directory prefixes (repo-relative, POSIX) that are history or generated.
EXCLUDED_PREFIXES = (
    "docs/plans/",  # archived plans: history, unmaintained
    "docs/decisions/",  # decision records: dated by design
    "docs/examples/",  # rendered from examples/*.ipynb; see EXCLUDED_NAMES
)
#: Individual files exempt from every rule.
EXCLUDED_NAMES = frozenset(
    {
        "docs/development/changelog.md",  # includes CHANGELOG.md
        "CHANGELOG.md",
    }
)
#: Files under an excluded prefix that are hand-written and stay checked.
INCLUDED_NAMES = frozenset({"docs/examples/index.md"})

#: ``(path, rule)`` pairs allowed to hit, with the reason. Prefer fixing the
#: text; an entry belongs here only when the match is not what the rule targets.
ALLOWLIST: dict[tuple[str, str], str] = {}

LONG_FILE_LINES = 400

_FENCE = re.compile(r"^\s*(```|~~~)")
_CODE_SPAN = re.compile(r"(`+)(?:(?!\1).)+\1")
_LINK_TARGET = re.compile(r"\]\([^)]*\)")
_ISSUE_REF = re.compile(r"(?<![\w&/#])#\d{3,}\b")
_ISO_DATE = re.compile(r"(?<![\w.-])\d{4}-\d{2}-\d{2}(?![\w-])")
_DATE_OK = "<!-- date-ok -->"
_HISTORY = re.compile(
    r"\b(?:previously|formerly|no longer|as of)\b"
    r"|(?<!\bis )(?<!\bare )(?<!\bbe )(?<!\bbeen )(?<!\bwas )(?<!\bwere )"
    r"(?<!\bbeing )\bused to (?:be|have|do|ship|carry|require|disagree|publish|"
    r"yield|report|read|return|raise|emit|accept|reject|produce|write|treat|"
    r"default)\b",
    re.IGNORECASE,
)
_TOC_HEADING = re.compile(r"^#{1,6}\s+(?:table of )?contents\s*$", re.IGNORECASE)
_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)


def toc_enabled(mkdocs_yml: pathlib.Path) -> bool:
    """Whether ``mkdocs.yml`` lists the ``toc`` Markdown extension."""
    if not mkdocs_yml.is_file():
        return False
    text = mkdocs_yml.read_text(encoding="utf-8")
    return re.search(r"^\s*-\s*toc\s*:?\s*$", text, re.MULTILINE) is not None


def iter_files(root: pathlib.Path) -> Iterator[pathlib.Path]:
    """Yield the Markdown files the gate checks, in a stable order."""
    for name in ROOT_FILES:
        path = root / name
        if path.is_file():
            yield path
    for path in sorted((root / "docs").rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        if rel in EXCLUDED_NAMES:
            continue
        if path.name.startswith("_generated_"):
            continue
        if rel.startswith(EXCLUDED_PREFIXES) and rel not in INCLUDED_NAMES:
            continue
        yield path


def prose_lines(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield ``(line_no, no_fence_line, prose_line)`` outside fenced blocks.

    ``no_fence_line`` keeps inline code; ``prose_line`` also drops code spans
    and link targets, so URLs and identifiers cannot match a prose rule.
    Front matter lines are blanked, not removed, to keep line numbers true.
    """
    front = _FRONT_MATTER.match(text)
    skip = front.group(0).count("\n") if front else 0
    fenced = False
    marker = ""
    for number, line in enumerate(text.splitlines(), start=1):
        if number <= skip:
            continue
        fence = _FENCE.match(line)
        if fence:
            if not fenced:
                fenced, marker = True, fence.group(1)
            elif fence.group(1) == marker:
                fenced = False
            continue
        if fenced:
            continue
        prose = _CODE_SPAN.sub("", _LINK_TARGET.sub("]", line))
        yield number, _LINK_TARGET.sub("]", line), prose


def check_text(rel: str, text: str, *, has_toc: bool) -> list[tuple[str, int, str]]:
    """Return ``(rule, line_no, excerpt)`` for every violation in ``text``."""
    hits: list[tuple[str, int, str]] = []
    for number, with_code, prose in prose_lines(text):
        if _ISSUE_REF.search(with_code):
            hits.append(("issue-ref", number, with_code.strip()))
        if _HISTORY.search(prose):
            hits.append(("history-word", number, prose.strip()))
        if _DATE_OK not in with_code and _ISO_DATE.search(prose):
            hits.append(("iso-date", number, prose.strip()))
    lines = text.count("\n") + 1
    long_without_toc = lines > LONG_FILE_LINES and not has_toc
    if long_without_toc and not any(
        _TOC_HEADING.match(line) for line in text.splitlines()
    ):
        hits.append(("no-toc", 1, f"{lines} lines"))
    return [h for h in hits if (rel, h[0]) not in ALLOWLIST]


def main() -> int:
    mkdocs_toc = toc_enabled(REPO_ROOT / "mkdocs.yml")
    failures = 0
    for path in iter_files(REPO_ROOT):
        rel = path.relative_to(REPO_ROOT).as_posix()
        has_toc = mkdocs_toc and rel.startswith("docs/")
        text = path.read_text(encoding="utf-8")
        for rule, number, excerpt in check_text(rel, text, has_toc=has_toc):
            print(f"{rel}:{number}: {rule}: {excerpt}")
            failures += 1
    if failures:
        print(
            f"\n{failures} documentation gate violation(s). Current docs state "
            "behaviour and its reason; history belongs in the PR or git. See "
            "docs/development/documentation.md#drift-checks.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
