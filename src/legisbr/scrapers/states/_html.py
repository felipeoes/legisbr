"""Shared HTML table-cleaning helpers for state legislation scrapers."""

from __future__ import annotations

from collections.abc import Callable

from bs4 import Tag


def direct_table_rows(table: Tag) -> list[Tag]:
    """Return direct ``<tr>`` rows of *table*, stepping through direct section wrappers."""
    rows: list[Tag] = []
    for child in table.children:
        if not isinstance(child, Tag):
            continue
        if child.name == "tr":
            rows.append(child)
        elif child.name in ("tbody", "thead", "tfoot"):
            rows.extend(
                tr for tr in child.children if isinstance(tr, Tag) and tr.name == "tr"
            )
    return rows


def unwrap_single_row_layout_tables(
    root: Tag,
    *,
    is_layout: Callable[[Tag, list[Tag]], bool],
    rename_wrappers_to_div: bool = False,
) -> None:
    """Unwrap 1-row layout wrapper tables matching *is_layout* while keeping data tables."""
    for table in list(root.find_all("table")):
        if table.decomposed:
            continue
        rows = direct_table_rows(table)
        if len(rows) != 1:
            continue
        cells = [
            child
            for child in rows[0].children
            if isinstance(child, Tag) and child.name in ("td", "th")
        ]
        if not is_layout(table, cells):
            continue
        for cell in cells:
            if not cell.get_text(strip=True) and not cell.find("img"):
                cell.decompose()
            else:
                cell.name = "div"
        if rename_wrappers_to_div:
            rows[0].name = "div"
            for child in list(table.children):
                if isinstance(child, Tag) and child.name in ("tbody", "thead", "tfoot"):
                    child.name = "div"
            table.name = "div"
        else:
            rows[0].unwrap()
            for child in list(table.children):
                if isinstance(child, Tag) and child.name in ("tbody", "thead", "tfoot"):
                    child.unwrap()
            table.unwrap()
