# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every address the published site has had still leads somewhere.

``docs/_redirects/published.txt`` lists the pages of the site and the
anchors inside each page, one ``page.html`` or ``page.html#anchor`` per
line (``docs/_redirects/record.py`` records it from a built site). Each
must be in the built site, or have an entry in
``docs/_redirects/moved.json`` whose target is: a page the old page's
script sends the reader to. So a heading renamed or a section moved without
an entry fails here, and a link made to the old address keeps working. A
new address may pick a target's tab of a use-case tutorial,
``page.html?target=<id>#anchor``: the page is the one before the ``?``.

The test reads the site the ``docs`` preset builds and is skipped where
there is none, unless ``CUDAQ_PULSE_REQUIRE_DOCS_SITE`` is set.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SITE = _ROOT / "build" / "docs" / "docs" / "html"
_REDIRECTS = _ROOT / "docs" / "_redirects"
_REQUIRED = "CUDAQ_PULSE_REQUIRE_DOCS_SITE"
_ID = re.compile(r'\sid="([^"]+)"')


@pytest.fixture(scope="module")
def site() -> Path:
    if not (_SITE / "index.html").exists():
        if os.environ.get(_REQUIRED):
            pytest.fail(f"{_REQUIRED} is set, but there is no site at {_SITE}")
        pytest.skip("needs the site that the docs preset builds")
    return _SITE


def _published() -> list[str]:
    lines = (_REDIRECTS / "published.txt").read_text().splitlines()
    return [line for line in lines if line and not line.startswith("#")]


def _moved() -> dict[str, str]:
    moved: dict[str, str] = json.loads((_REDIRECTS / "moved.json").read_text())
    return moved


class _Site:
    """The anchors of each page of a built site, read when first asked for."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.anchors: dict[str, set[str] | None] = {}

    def has(self, address: str) -> bool:
        page, _, anchor = address.partition("#")
        page = page.partition("?")[0]
        if page not in self.anchors:
            path = self.root / page
            found = set(_ID.findall(path.read_text(errors="replace"))) if path.is_file() else None
            self.anchors[page] = found
        anchors = self.anchors[page]
        return anchors is not None and (not anchor or anchor in anchors)


def test_every_published_address_is_in_the_site_or_has_moved(site):
    built, moved = _Site(site), _moved()
    lost = [address for address in _published() if not built.has(moved.get(address, address))]
    assert not lost, (
        f"{len(lost)} published addresses lead nowhere; keep the anchor, or add each to "
        f"docs/_redirects/moved.json with its new address: {lost[:20]}"
    )


def test_every_moved_address_was_published_and_leads_to_the_site(site):
    built, published = _Site(site), set(_published())
    for old, new in _moved().items():
        assert old in published, f"{old} was never published"
        assert built.has(new), f"{old} moved to {new}, which the site does not have"


def test_a_page_with_moved_anchors_sends_its_reader_on(site):
    sys.path.insert(0, str(_ROOT / "docs" / "_ext"))
    try:
        from redirects import moved_from
    finally:
        sys.path.remove(str(_ROOT / "docs" / "_ext"))
    moved = _moved()
    pages = {old.partition("#")[0] for old in moved}
    assert pages
    for page in sorted(pages):
        html = (site / page).read_text(errors="replace")
        for anchor, target in moved_from(page, moved).items():
            assert json.dumps(anchor) + ": " + json.dumps(target) in html, (page, anchor)
        assert "window.location.replace" in html, page


def test_the_recorded_list_is_sorted_and_has_no_address_twice():
    # A wheel's tests run from a copy of ``tests/`` without ``docs/``
    # (tests/_sources.py): the list is checked where the checkout has it.
    if not (_REDIRECTS / "published.txt").is_file():
        pytest.skip("needs docs/_redirects of a checkout")
    published = _published()
    assert published == sorted(set(published))
    assert all(address.partition("#")[0].endswith(".html") for address in published)


def test_a_page_that_moved_whole_keeps_a_page_that_links_its_new_place():
    # A reader without scripts, or a search engine, finds the link there.
    if not (_REDIRECTS / "moved.json").is_file():
        pytest.skip("needs docs/_redirects of a checkout")
    docs = _REDIRECTS.parent
    whole = {old: new for old, new in _moved().items() if "#" not in old}
    for old, new in whole.items():
        source = docs / old.replace(".html", ".rst")
        assert source.is_file(), f"{old} moved to {new}: keep a page at {source.name}"
        text = source.read_text()
        assert ":orphan:" in text and ":nosearch:" in text, source
        page = new.partition("#")[0].partition("?")[0]
        target = os.path.relpath(docs / page.removesuffix(".html"), source.parent)
        assert f":doc:`{target.replace(os.sep, '/')}`" in text, (source, target)


@pytest.mark.skipif(not (_ROOT / "docs" / "_ext").is_dir(), reason="needs the source tree's docs/")
def test_a_moved_address_may_pick_a_targets_tab():
    sys.path.insert(0, str(_ROOT / "docs" / "_ext"))
    try:
        from redirects import moved_from
    finally:
        sys.path.remove(str(_ROOT / "docs" / "_ext"))
    moved = {
        "targets/cat_qubits/old.html": "tutorials/page.html?target=cat-qubits",
        "targets/cat_qubits/old.html#a-step": "tutorials/page.html?target=cat-qubits#a-step",
    }
    assert moved_from("targets/cat_qubits/old.html", moved) == {
        "": "../../tutorials/page.html?target=cat-qubits",
        "a-step": "../../tutorials/page.html?target=cat-qubits#a-step",
    }
    site = _Site(Path("/nonexistent"))
    site.anchors["tutorials/page.html"] = {"a-step"}
    assert site.has("tutorials/page.html?target=cat-qubits#a-step")
    assert not site.has("tutorials/page.html?target=cat-qubits#another-step")
