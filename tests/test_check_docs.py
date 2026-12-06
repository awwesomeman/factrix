"""The documentation gate flags history, issue links and dates, and passes the repo.

``scripts/check_docs.py`` is stdlib-only and not an importable package, so the
tests load it by path. Each rule has a case that must hit and a nearby case that
must not: the gate is only useful while its false-positive rate stays near zero.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

_SCRIPT = pathlib.Path("scripts/check_docs.py")
_spec = importlib.util.spec_from_file_location("check_docs", _SCRIPT)
assert _spec is not None and _spec.loader is not None
check_docs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_docs)


def _rules(text: str, *, has_toc: bool = True) -> list[str]:
    return [rule for rule, _, _ in check_docs.check_text("x.md", text, has_toc=has_toc)]


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ("Fixed in #1034 and shipped.\n", "issue-ref"),
        ("The key previously carried the count.\n", "history-word"),
        ("This used to carry the horizon.\n", "history-word"),
        ("A slice no longer raises.\n", "history-word"),
        ("As of v0.30 the default changed.\n", "history-word"),
        ("Released on 2026-05-07 by the maintainer.\n", "iso-date"),
    ],
)
def test_rule_flags_its_pattern(text: str, rule: str) -> None:
    assert _rules(text) == [rule]


@pytest.mark.parametrize(
    "text",
    [
        # Passive and non-narrative uses of the same words.
        "Keys used to partition the input.\n",
        "The estimator is used to fit a baseline.\n",
        "Use the `previously` flag.\n",
        # A heading anchor, a short number, and an HTML entity are not issues.
        "See [setup](a.md#install) and step #12 or &#1234;.\n",
        "Colour `#3670A0` is a hex code.\n",
        # Dates in code spans, fences and marked lines are exempt.
        "Pass `date(2024-01-31)` here.\n",
        "```python\nstart = '2024-01-31'\n```\n",
        "The sample ends 2024-01-31. <!-- date-ok -->\n",
        # Version-like and range-like strings are not dates.
        "Versions 1.2.3 and 0.2024-01 differ.\n",
    ],
)
def test_clean_prose_passes(text: str) -> None:
    assert _rules(text) == []


def test_issue_ref_inside_fence_is_ignored_but_in_code_span_is_not() -> None:
    assert _rules("```text\n#1034 in a fence\n```\n") == []
    assert _rules("Tracked as `#1034`.\n") == ["issue-ref"]


def test_long_file_needs_a_toc_unless_mkdocs_provides_one() -> None:
    body = "line\n" * (check_docs.LONG_FILE_LINES + 1)
    assert _rules(body, has_toc=False) == ["no-toc"]
    assert _rules(body, has_toc=True) == []
    assert _rules("## Contents\n" + body, has_toc=False) == []
    assert _rules("line\n" * 10, has_toc=False) == []


def test_mkdocs_toc_extension_is_detected() -> None:
    assert check_docs.toc_enabled(pathlib.Path("mkdocs.yml"))


def test_excluded_paths_are_not_scanned() -> None:
    scanned = {
        p.relative_to(check_docs.REPO_ROOT).as_posix()
        for p in check_docs.iter_files(check_docs.REPO_ROOT)
    }
    assert "README.md" in scanned
    assert "docs/development/architecture.md" in scanned
    assert "docs/examples/index.md" in scanned
    assert not any(s.startswith("docs/plans/") for s in scanned)
    assert "docs/development/changelog.md" not in scanned
    assert not any("_generated_" in s for s in scanned)
    assert "docs/examples/multi_factor_screening.md" not in scanned


def test_current_docs_pass_the_gate() -> None:
    assert check_docs.main() == 0
