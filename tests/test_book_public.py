# SPDX-License-Identifier: Apache-2.0
"""
The split of `sections.py`: the sections read the books only through a `Book`, and no module of the
public core imports a backend.
"""
import ast
import os

import pytest

from ecai_harness import book, sections

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ecai_harness")
ENGINE_MODULES = {"db_utils", "utils", "period_view", "segment_margin", "classification_engine",
                  "centro_revenue", "hitl_section", "i18n"}


def _top_level_imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level and node.module in ("baseline", "engine_book"):
            names.add(node.module)
    return names


@pytest.mark.parametrize("module", ["sections.py", "book.py"])
def test_the_public_core_imports_no_engine_and_no_private_module(module):
    names = _top_level_imports(os.path.join(PKG, module))
    assert not names & ENGINE_MODULES, names & ENGINE_MODULES
    assert "baseline" not in names and "engine_book" not in names


def test_a_book_set_by_hand_is_the_one_the_sections_read():
    class Stub:
        def period_pnl(self, period):
            return {"has_data": False}

        def source_label(self, source):
            return None

    try:
        book.set_book(Stub())
        sec = sections.t_pnl_month("2026-03")
        assert all(v is None for v in sec["slots"].values())
    finally:
        book.set_book(None)


def test_without_a_default_and_without_a_book_the_sections_refuse():
    saved = book._DEFAULT
    try:
        book.set_book(None)
        book.set_default(None)
        with pytest.raises(RuntimeError):
            book.get_book()
    finally:
        book.set_default(saved)
        book.set_book(None)
