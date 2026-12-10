"""Exercise the new injected listing/fetch contract with buffered responses."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from bs4 import BeautifulSoup
from conftest import make_mock_json_response, make_mock_response, make_scraper
from test_store import document

from legisbr.core.document import Document
from legisbr.core.http import HttpError
from legisbr.core.scraper import DEFAULT_VALID_SITUATION, BaseScraper
from legisbr.registry import SCRAPERS
from legisbr.scrapers.environment.conama import ConamaScraper
from legisbr.scrapers.environment.icmbio import ICMBioScraper
from legisbr.scrapers.states.ac import AcreLegisScraper
from legisbr.scrapers.states.am import LegislaAMScraper
from legisbr.scrapers.states.ap import AmapaAlapScraper
from legisbr.scrapers.states.ba import BahiaLegislaScraper
from legisbr.scrapers.states.ce import CearaAleceScraper
from legisbr.scrapers.states.df import DFSinjScraper
from legisbr.scrapers.states.es import ESAlesScraper
from legisbr.scrapers.states.ms import MSAlemsScraper
from legisbr.scrapers.states.pr import ParanaCVScraper
from legisbr.scrapers.states.rs import RSAlrsScraper
from legisbr.scrapers.states.sp import SaoPauloAlespScraper

TEXT = (
    "Art. 1º Esta lei estabelece regras de organização da administração pública. " * 5
)


@pytest.mark.parametrize("spec", SCRAPERS, ids=lambda s: s.name)
async def test_all_scrapers_record_listing_transport_failures(spec):
    scraper = make_scraper(spec.cls, years=range(2024, 2025), workers=1)
    scraper.http.request = AsyncMock(
        side_effect=HttpError("listing", 503, "unavailable")
    )
    scraper.fetch = AsyncMock(return_value=document())
    async with scraper.store:
        result = await scraper.run()
        assert result.errors > 0
        assert (
            scraper.store.connection.execute("SELECT count(*) FROM errors").fetchone()[
                0
            ]
            > 0
        )


_LIST_TYPE_SPECS = [
    spec
    for spec in SCRAPERS
    if spec.load_cls().list_documents is BaseScraper.list_documents
]


def test_registry_capabilities_match_all_scraper_classes():
    assert len(SCRAPERS) == 30
    for spec in SCRAPERS:
        assert spec.capabilities == spec.load_cls().capabilities, (
            f"Capabilities mismatch for {spec.name}: "
            f"spec={spec.capabilities!r} vs cls={spec.load_cls().capabilities!r}"
        )


@pytest.mark.parametrize("spec", _LIST_TYPE_SPECS, ids=lambda s: s.name)
async def test_failing_type_does_not_stop_other_types(spec):
    scraper = make_scraper(spec.cls, years=range(2024, 2025), workers=1)
    scraper.http.request = AsyncMock(
        side_effect=HttpError("listing", 503, "unavailable")
    )
    scraper.fetch = AsyncMock(return_value=document())
    async with scraper.store:
        await scraper.run()
        rows = scraper.store.connection.execute("SELECT type FROM errors")
        assert len({row[0] for row in rows}) >= 2


async def test_integration_scraper_factory_respects_insecure_tls(
    integration_scraper_factory,
):
    async with integration_scraper_factory(AcreLegisScraper, year=2024) as ac:
        assert ac.http.verify_ssl is False
        assert ac.http._disable_cookies is False
    async with integration_scraper_factory(BahiaLegislaScraper, year=2024) as ba:
        assert ba.http.verify_ssl is True
        assert ba.http.legacy_tls_ciphers is True
        assert ba.http._disable_cookies is False
    async with integration_scraper_factory(AmapaAlapScraper, year=2024) as ap:
        assert ap.http.verify_ssl is True
        assert ap.http.legacy_tls_ciphers is False
        assert ap.http._disable_cookies is False
    async with integration_scraper_factory(DFSinjScraper, year=2024) as df:
        assert df.http.verify_ssl is True
        assert df.http._disable_cookies is True


@pytest.mark.parametrize("spec", SCRAPERS, ids=lambda s: s.name)
def test_all_scrapers_accept_full_constructor_contract_without_io(spec):
    from legisbr.core.http import HttpClient
    from legisbr.core.images import ImageCache
    from legisbr.core.store import Store

    http = HttpClient(rps=1000, max_retries=1)
    http.request = AsyncMock(side_effect=AssertionError("Unexpected I/O in __init__"))
    cache = ImageCache(max_bytes=1024 * 1024)
    scraper = spec.load_cls()(
        store=Store(":memory:"),
        http=http,
        years=range(2024, 2025),
        ocr=None,
        workers=2,
        overwrite=True,
        image_cache=cache,
        on_error=None,
        pdf_executor="thread",
        pdf_workers=1,
    )
    assert scraper.workers == 2
    assert scraper.overwrite is True
    assert scraper.image_cache is cache
    assert scraper.pdf_executor == "thread"
    assert scraper.pdf_workers == 1


@pytest.mark.parametrize(
    ("cls", "html", "extra", "derives_situation"),
    [
        (
            AcreLegisScraper,
            f'<div id="body-law"><p>{TEXT}</p></div>',
            {"_html_link": "https://example.org/law"},
            False,
        ),
        (
            LegislaAMScraper,
            f'<div class="materia rounded"><p>{TEXT}</p></div>',
            {"_html_link": "/law"},
            False,
        ),
        (
            AmapaAlapScraper,
            f"<table><tr><td><p>{TEXT}</p></td></tr></table>",
            {"_html_link": "/law"},
            False,
        ),
        (
            BahiaLegislaScraper,
            f'<div class="field--name-body"><p>{TEXT}</p></div>',
            {"_html_link": "/law"},
            False,
        ),
        (
            CearaAleceScraper,
            f"<main><p>{TEXT}</p></main>",
            {"type": "Resolução"},
            False,
        ),
        (
            ESAlesScraper,
            f"<p>{TEXT}</p>",
            {"doc_link": "/law", "norm_type": "Lei"},
            False,
        ),
        (
            MSAlemsScraper,
            f"<p>{TEXT}</p>",
            {"_html_link": "https://example.org/law"},
            False,
        ),
        (
            ParanaCVScraper,
            f'<form name="pesquisarAtoForm"><p>{TEXT}</p></form>',
            {"id": "1"},
            True,
        ),
        (
            SaoPauloAlespScraper,
            f"<p>{TEXT}</p>",
            {"text_url": "https://example.org/law"},
            False,
        ),
        (ICMBioScraper, f'<div class="texto-dou"><p>{TEXT}</p></div>', {}, False),
    ],
)
async def test_html_fetch_returns_validated_document(
    cls, html, extra, derives_situation
):
    scraper = make_scraper(cls)
    body = f"<html><body>{html}</body></html>"
    scraper.http.request = AsyncMock(return_value=make_mock_response(body))
    ref = {**document().model_dump(), "_internal_probe": "drop-me", **extra}
    ref.pop("text_markdown")
    if derives_situation:
        ref.pop("situation")
    result = await scraper.fetch(ref)
    assert isinstance(result, Document)
    assert "organização da administração pública" in result.text_markdown
    assert result.year == 2024 and result.type and result.situation
    assert result.raw == body.encode() and result.raw_ext == ".html"
    assert not any(k.startswith("_") for k in result.model_dump())


async def test_rs_single_page_without_pagination_yields_records():
    scraper = make_scraper(RSAlrsScraper)
    html = """<table class="TableResultado"><tr><td>Lei</td><td><a onclick='open("123")'>123</a></td><td>01/01/2024</td><td>Summary</td></tr></table>"""
    scraper.http.request = AsyncMock(return_value=make_mock_response(html))
    refs = [r async for r in scraper.list_documents(2024)]
    assert all("constitution" not in r for r in refs)
    laws = [r for r in refs if not r.get("_constitution")]
    assert len(laws) == 1 and laws[0]["year"] == 2024
    assert "123" in laws[0]["document_url"]
    scraper.http.request.assert_awaited_once()
    scraper.http.request.return_value = make_mock_response("<html>Error</html>")
    with pytest.raises(ValueError, match="results table"):
        [r async for r in scraper.list_documents(2024)]


async def test_df_offsets_follow_page_size_even_if_first_page_is_short():
    scraper = make_scraper(DFSinjScraper, _display_length=3)
    scraper.http.request = AsyncMock(
        side_effect=[
            make_mock_json_response(
                {
                    "aaData": [
                        {
                            "_source": {
                                "ch_norma": "1",
                                "nm_tipo_norma": "Lei",
                                "nr_norma": "1",
                                "nm_situacao": "",
                            }
                        }
                    ],
                    "iTotalDisplayRecords": 7,
                }
            ),
            make_mock_json_response({"aaData": [], "iTotalDisplayRecords": 7}),
            make_mock_json_response({"aaData": [], "iTotalDisplayRecords": 7}),
        ]
    )
    refs = [r async for r in scraper.list_documents(2024)]
    assert len(refs) == 1
    offsets = [
        dict(c.kwargs["data"])["iDisplayStart"]
        for c in scraper.http.request.await_args_list
    ]
    assert sorted(offsets) == [0, 3, 6]
    assert refs[0]["situation"]


async def test_conama_html_response_is_fetched_once():
    scraper = make_scraper(ConamaScraper)
    scraper.http.request = AsyncMock(
        return_value=make_mock_response(f'<div class="texto-dou"><p>{TEXT}</p></div>')
    )
    doc = await scraper.fetch(
        {"aid": 1, "numero": "1", "nomeato": "Resolução", "ano": 2024}
    )
    assert isinstance(doc, Document) and doc.raw_ext == ".html"
    scraper.http.request.assert_awaited_once()


async def test_conama_skips_rows_without_document_id_while_listing():
    scraper = make_scraper(ConamaScraper)
    rows = [
        {"aid": None, "numero": "1", "nomeato": "Resolução"},
        {"aid": 2, "numero": "2", "nomeato": "Resolução"},
    ]
    scraper.http.request = AsyncMock(
        return_value=make_mock_json_response({"data": {"rows": rows, "total": 2}})
    )
    refs = [ref async for ref in scraper.list_documents(2024)]
    assert [ref["aid"] for ref in refs] == [2]


@pytest.mark.parametrize("status", ["", "<p>Situação: Vigente</p>"])
def test_parana_article_revocation_does_not_revoke_document(status):
    soup = BeautifulSoup(
        f"{status}<p>Revogado pelo artigo 2: apenas o dispositivo anterior.</p>", "lxml"
    )
    assert ParanaCVScraper._infer_situation(soup) == DEFAULT_VALID_SITUATION


async def test_amazonas_error_page_raises():
    scraper = make_scraper(LegislaAMScraper)
    scraper.http.request = AsyncMock(
        return_value=make_mock_response('<div id="container"><h1>Error</h1></div>')
    )
    with pytest.raises(ValueError, match="error page"):
        await scraper._get_docs_links("url")


@pytest.mark.parametrize("alias", ["PB", "PI", "RR", "RN", "RO", "PA", "MA", "TO"])
async def test_pdf_fetch_contracts(alias):
    from test_pdf_pipeline import _make_digital_pdf

    spec = next(spec for spec in SCRAPERS if alias.lower() in spec.names)
    scraper = make_scraper(spec.cls)
    pdf = _make_digital_pdf(TEXT)
    scraper.http.request = AsyncMock(
        return_value=make_mock_response(pdf, content_type="application/pdf")
    )
    ref = {
        **document().model_dump(),
        "_pdf_link": "https://example.org/law.pdf",
        "_internal_probe": "drop-me",
    }
    ref.pop("text_markdown")
    result = await scraper.fetch(ref)
    assert isinstance(result, Document) and result.raw == pdf
    assert result.raw_ext == ".pdf"
    assert "organização da administração pública" in result.text_markdown
    assert not any(k.startswith("_") for k in result.model_dump())


@pytest.mark.parametrize(
    ("alias", "html", "extra", "derives_situation"),
    [
        ("DF", f'<div id="div_texto"><p>{TEXT}</p></div>', {}, False),
        (
            "MG",
            f'<a href="/texto">Texto atualizado</a><span class="textNorma"><p>{TEXT}</p></span>',
            {"_html_link": "/details"},
            True,
        ),
        (
            "MT",
            f"<turbo-frame><p>{TEXT}</p></turbo-frame>",
            {"norm_link": "/lei/1"},
            False,
        ),
        (
            "RJ",
            f'<div id="divConteudo"><p>{TEXT}</p></div>',
            {"_html_link": "https://example.org/doc"},
            True,
        ),
        ("PE", f'<div class="WordSection1"><p>{TEXT}</p></div>', {}, True),
        ("SC", f"<p>{TEXT}</p>", {}, True),
        (
            "CamaraDep",
            f'<div class="sessao"><a href="/texto">Texto - Publicação Original</a></div><div id="content"><p>{TEXT}</p></div>',
            {"metadata_url": "https://example.org/details"},
            True,
        ),
    ],
)
async def test_other_html_fetch_contracts(alias, html, extra, derives_situation):
    spec = next(spec for spec in SCRAPERS if alias.lower() in spec.names)
    scraper = make_scraper(spec.cls)
    body = f"<html><body>{html}</body></html>"
    scraper.http.request = AsyncMock(return_value=make_mock_response(body))
    ref = {**document().model_dump(), "_internal_probe": "drop-me", **extra}
    ref.pop("text_markdown")
    if derives_situation:
        ref.pop("situation")
    result = await scraper.fetch(ref)
    assert isinstance(result, Document) and result.raw == body.encode()
    assert result.type and result.situation and result.year == 2024
    assert "organização da administração pública" in result.text_markdown
    assert not any(k.startswith("_") for k in result.model_dump())


@pytest.mark.parametrize("alias", ["AL", "GO", "SE"])
async def test_api_fetch_contracts(alias):
    import base64

    from test_pdf_pipeline import _make_digital_pdf

    scraper = make_scraper(
        next(spec.cls for spec in SCRAPERS if alias.lower() in spec.names)
    )
    if alias == "AL":
        ref = {
            "document_url": "https://example.org/al/1",
            "situation": "Vigente",
            "link": {"key": "k", "acess": "a"},
            "numeroDocumento": "1",
            "tipoDocumento": {"descricao": "Lei Ordinária"},
            "_year": 2024,
            "_internal_probe": "drop-me",
        }
        data = {
            "arquivo": {
                "nomeArquivo": "lei.pdf",
                "base64": base64.b64encode(_make_digital_pdf(TEXT)).decode(),
            }
        }
    elif alias == "GO":
        ref = {
            "id": 1,
            "numero": "1",
            "ano": 2024,
            "tipo_legislacao": {"id": 2, "nome": "Lei Ordinária"},
            "_internal_probe": "drop-me",
        }
        data = {
            **ref,
            "conteudo": f"<p>{TEXT}</p>",
            "estado_legislacao": {"nome": "Vigente"},
        }
    else:
        ref = {
            "document_url": "https://example.org/se/1",
            "title": "Lei 1",
            "year": 2024,
            "type": "Lei Ordinária",
            "_internal_probe": "drop-me",
        }
        data = {
            "data": {
                "arquivoAtualizadoPdf": None,
                "arquivo": {"caminho": "https://example.org/act.pdf"},
                "idSituacao": None,
                "ementa": "Ementa",
            }
        }
    pdf = make_mock_response(_make_digital_pdf(TEXT), content_type="application/pdf")
    scraper.http.request = AsyncMock(side_effect=[make_mock_json_response(data), pdf])
    result = await scraper.fetch(ref)
    assert isinstance(result, Document) and result.raw
    assert result.year == 2024 and result.type and result.situation
    assert "organização da administração pública" in result.text_markdown
    assert not any(k.startswith("_") for k in result.model_dump())


def test_document_strips_underscore_internal_keys():
    data = {
        **document().model_dump(),
        "custom_field": "kept",
        "_pdf_link": "https://example.org/secret.pdf",
        "_html_link": "https://example.org/secret.html",
        "_constitution": True,
        "_internal_id": 123,
    }
    doc = Document(**data)
    dumped = doc.model_dump()
    assert dumped["custom_field"] == "kept"
    assert "constitution" not in dumped
    assert not any(k.startswith("_") for k in dumped)


async def test_rs_fetch_defaults_status_and_resolves_relative_pdf():
    from test_pdf_pipeline import _make_digital_pdf

    scraper = make_scraper(RSAlrsScraper)
    pdf = _make_digital_pdf(TEXT)
    scraper.http.request = AsyncMock(
        side_effect=[
            make_mock_response(
                '<table><tr><td>Links:</td><td><a href="text.asp">Texto</a></td></tr></table>'
            ),
            make_mock_response('<iframe src="../files/lei.pdf"></iframe>'),
            make_mock_response(pdf, content_type="application/pdf"),
        ]
    )
    ref = {
        **document().model_dump(),
        "_html_link": "https://www.al.rs.gov.br/legis/M010/details.asp",
    }
    ref.pop("text_markdown")
    result = await scraper.fetch(ref)
    assert result.situation == DEFAULT_VALID_SITUATION
    assert result.document_url == "https://www.al.rs.gov.br/legis/files/lei.pdf"


@pytest.mark.parametrize(
    ("status", "expected"),
    [("", DEFAULT_VALID_SITUATION), ('<p class="situacao">Revogada</p>', "Revogada")],
)
async def test_rj_status_scoped_before_cleaning(status, expected):
    from legisbr.scrapers.states.rj import RJAlerjScraper

    scraper = make_scraper(RJAlerjScraper)
    html = f'<div id="divConteudo">{status}<p>{TEXT}</p><p>Revogado apenas o artigo anterior.</p></div>'
    scraper.http.request.side_effect = [make_mock_response(html)]
    ref = {**document().model_dump(), "_html_link": "https://example.org/doc"}
    ref.pop("text_markdown")
    assert (await scraper.fetch(ref)).situation == expected


def test_all_scraper_paginate_calls_are_wrapped_in_aclosing():
    import ast
    from pathlib import Path

    pkg_dir = Path(__file__).resolve().parents[2] / "src" / "legisbr"
    unwrapped: list[str] = []

    for path in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "paginate"
            ):
                parent = parents.get(node)
                grandparent = parents.get(parent) if parent is not None else None
                great_grandparent = (
                    parents.get(grandparent) if grandparent is not None else None
                )
                is_aclosing_call = (
                    isinstance(parent, ast.Call)
                    and (
                        (
                            isinstance(parent.func, ast.Name)
                            and parent.func.id == "aclosing"
                        )
                        or (
                            isinstance(parent.func, ast.Attribute)
                            and parent.func.attr == "aclosing"
                        )
                    )
                    and len(parent.args) == 1
                    and parent.args[0] is node
                )
                is_async_with = isinstance(grandparent, ast.withitem) and isinstance(
                    great_grandparent, ast.AsyncWith
                )
                if not (is_aclosing_call and is_async_with):
                    rel = path.relative_to(pkg_dir.parents[1])
                    unwrapped.append(f"{rel}:{node.lineno}")

    assert unwrapped == [], f"Unwrapped paginate() calls: {unwrapped}"


def test_all_beautifulsoup_calls_use_lxml_parser():
    import ast
    from pathlib import Path

    pkg_dir = Path(__file__).resolve().parents[2] / "src" / "legisbr"
    violations: list[str] = []

    for path in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            is_bs = (isinstance(fn, ast.Name) and fn.id == "BeautifulSoup") or (
                isinstance(fn, ast.Attribute) and fn.attr == "BeautifulSoup"
            )
            if not is_bs:
                continue
            parser_arg: ast.AST | None = None
            if len(node.args) >= 2:
                parser_arg = node.args[1]
            else:
                for kw in node.keywords:
                    if kw.arg == "features":
                        parser_arg = kw.value
                        break
            if not (
                isinstance(parser_arg, ast.Constant) and parser_arg.value == "lxml"
            ):
                rel = path.relative_to(pkg_dir.parents[1])
                violations.append(f"{rel}:{node.lineno}")

    assert violations == [], f"BeautifulSoup calls not using 'lxml': {violations}"


async def test_paginate_early_break_cancels_tasks_immediately():
    import asyncio

    from legisbr.core.query import Query
    from legisbr.scrapers.states.pa import ParaAlepaScraper

    scraper = make_scraper(ParaAlepaScraper, workers=8)
    page1_html = """
    <html><body>
      <span id="result-count">200</span>
      <table id="leis"><tbody id="tbody-leis">
        <tr>
          <td class="td-num">nº 1 <small>2024</small></td>
          <td class="td-ementa">Dispõe sobre teste.</td>
          <td><a class="btn-pdf-t" href="/pdfs/lei1.pdf">PDF</a></td>
        </tr>
      </tbody></table>
      <div id="paginacao"><a href="?ano=2024&amp;tipo=3&amp;p=20">20</a></div>
    </body></html>
    """
    never_finished = asyncio.Event()
    baseline_tasks = asyncio.all_tasks()

    async def fake_request(url: str, **_kwargs):
        if "p=1" in url:
            return make_mock_response(page1_html)
        await never_finished.wait()
        return make_mock_response(page1_html)

    scraper.http.request = AsyncMock(side_effect=fake_request)
    refs = [
        ref
        async for ref in scraper.search_refs(
            Query(years=2024, type="Lei Ordinária", limit=1),
            strict_native=True,
        )
    ]
    assert len(refs) == 1
    leaked = asyncio.all_tasks() - baseline_tasks
    assert leaked == set(), f"Leaked paginate tasks after early break: {leaked}"


def test_scrapers_do_not_use_non_underscore_constitution_flag():
    """Constitution marker keys must use ``_constitution`` so Document strips them."""
    import ast
    from pathlib import Path

    scrapers_dir = Path(__file__).resolve().parents[2] / "src" / "legisbr" / "scrapers"
    violations: list[str] = []

    for path in sorted(scrapers_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(scrapers_dir.parents[2])
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key in node.keys:
                    if isinstance(key, ast.Constant) and key.value == "constitution":
                        violations.append(f"{rel}:{key.lineno} (dict key)")
            elif isinstance(node, ast.Subscript):
                if (
                    isinstance(node.slice, ast.Constant)
                    and node.slice.value == "constitution"
                ):
                    violations.append(f"{rel}:{node.lineno} (subscript)")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"get", "pop", "setdefault"}
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "constitution"
            ):
                violations.append(f"{rel}:{node.lineno} (.{node.func.attr}())")

    assert violations == [], (
        f"Non-underscore 'constitution' ref flag detected (use '_constitution'): "
        f"{violations}"
    )


def test_all_paginate_module_async_for_loops_use_aclosing():
    """Indirect async-generator wrappers in paginate()-using modules must use aclosing()."""
    import ast
    from pathlib import Path

    pkg_dir = Path(__file__).resolve().parents[2] / "src" / "legisbr"
    unwrapped: list[str] = []

    for path in sorted(pkg_dir.rglob("*.py")):
        if path == pkg_dir / "core" / "scraper.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        has_paginate = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "paginate"
            for node in ast.walk(tree)
        )
        if not has_paginate:
            continue

        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        def _is_aclosing_bound(node: ast.AST, iter_expr: ast.AST) -> bool:
            if not isinstance(iter_expr, ast.Name):
                return False
            cur = parents.get(node)
            while cur is not None:
                if isinstance(cur, ast.AsyncWith):
                    for item in cur.items:
                        ctx = item.context_expr
                        if (
                            isinstance(ctx, ast.Call)
                            and (
                                (
                                    isinstance(ctx.func, ast.Name)
                                    and ctx.func.id == "aclosing"
                                )
                                or (
                                    isinstance(ctx.func, ast.Attribute)
                                    and ctx.func.attr == "aclosing"
                                )
                            )
                            and isinstance(item.optional_vars, ast.Name)
                            and item.optional_vars.id == iter_expr.id
                        ):
                            return True
                cur = parents.get(cur)
            return False

        rel = path.relative_to(pkg_dir.parents[1])
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFor):
                if not _is_aclosing_bound(node, node.iter):
                    unwrapped.append(f"{rel}:{node.lineno}")
            elif isinstance(
                node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ):
                for gen in node.generators:
                    if gen.is_async and not _is_aclosing_bound(node, gen.iter):
                        unwrapped.append(f"{rel}:{node.lineno}")

    assert unwrapped == [], (
        f"Async loops in paginate()-using modules missing aclosing(): {unwrapped}"
    )


@pytest.mark.parametrize("source_code", ["sp", "se", "mg"])
async def test_indirect_paginate_early_break_cancels_tasks_immediately(
    source_code: str,
):
    """Indirect paginate() chains (sp, se, mg) must cancel in-flight tasks on early break."""
    import asyncio
    import json
    from contextlib import aclosing
    from urllib.parse import parse_qs, urlsplit

    from legisbr.core.http import Response
    from legisbr.core.query import Query
    from legisbr.scrapers.states.mg import MGAlmgScraper
    from legisbr.scrapers.states.se import SergipeLegsonScraper

    page2_started = asyncio.Event()
    page2_cancelled = False
    never_finished = asyncio.Event()
    baseline_tasks = asyncio.all_tasks()

    if source_code == "sp":
        scraper = make_scraper(SaoPauloAlespScraper, workers=4)

        async def fake_sp(url: str, **_kwargs):
            nonlocal page2_cancelled
            page = int(parse_qs(urlsplit(url).query)["page"][0])
            if page == 0:
                return make_mock_json_response(
                    {
                        "content": [
                            {
                                "idNorma": 1,
                                "tipo": "Lei",
                                "nomeNorma": "Lei nº 1/2024",
                                "nuNorma": "1",
                                "dsEmenta": "Ementa teste.",
                                "data": "01/01/2024",
                                "urlIntegraListaPesquisa": "https://example.org/sp/1",
                            }
                        ],
                        "totalElements": 2500,
                    }
                )
            if page == 1:
                page2_started.set()
            try:
                await never_finished.wait()
            except asyncio.CancelledError:
                if page == 1:
                    page2_cancelled = True
                raise

        scraper.http.request = AsyncMock(side_effect=fake_sp)
        async with aclosing(scraper._iter_year_refs(2024, ["Lei"])) as stream:
            first = await anext(stream)
            assert first["year"] == 2024
            await asyncio.wait_for(page2_started.wait(), timeout=2.0)

        assert page2_cancelled is True

    elif source_code == "se":
        scraper = make_scraper(SergipeLegsonScraper, workers=4)

        async def fake_se(url: str, **_kwargs):
            nonlocal page2_cancelled
            page = int(parse_qs(urlsplit(url).query)["Page"][0])
            if page == 1:
                return Response(
                    url,
                    200,
                    {
                        "Content-Type": "application/json",
                        "x-pagination": json.dumps({"totalPages": 5}),
                    },
                    json.dumps(
                        {
                            "success": True,
                            "data": [
                                {
                                    "id": 10,
                                    "number": "1",
                                    "summary": "Ementa teste.",
                                    "actDate": "2024-01-01T00:00:00",
                                    "publicationDate": "2024-01-02T00:00:00",
                                }
                            ],
                        }
                    ).encode(),
                )
            if page == 2:
                page2_started.set()
            try:
                await never_finished.wait()
            except asyncio.CancelledError:
                if page == 2:
                    page2_cancelled = True
                raise

        scraper.http.request = AsyncMock(side_effect=fake_se)
        async with aclosing(
            scraper.search_refs(
                Query(years=2024, type="Lei Ordinária", limit=1),
                strict_native=True,
            )
        ) as stream:
            first = await anext(stream)
            assert first["year"] == 2024
            await asyncio.wait_for(page2_started.wait(), timeout=2.0)

        assert page2_cancelled is True

    else:
        scraper = make_scraper(MGAlmgScraper, workers=4)
        page1_html = (
            "<html><body>"
            "<p>100 artigos encontrados</p>"
            '<article><a href="/legislacao-mineira/LEI/1/2024/">Lei nº 1, de 01/01/2024</a>'
            " Ementa teste.</article>"
            "</body></html>"
        )
        html_page = 0

        async def fake_mg(url: str, **_kwargs):
            nonlocal html_page, page2_cancelled
            if "dadosabertos.almg.gov.br" in url:
                return make_mock_response("", status=404)
            html_page += 1
            cur = html_page
            if cur == 1:
                return make_mock_response(page1_html)
            if cur == 2:
                page2_started.set()
            try:
                await never_finished.wait()
            except asyncio.CancelledError:
                if cur == 2:
                    page2_cancelled = True
                raise

        scraper.http.request = AsyncMock(side_effect=fake_mg)
        async with aclosing(scraper.list_documents(2024)) as stream:
            first = await anext(stream)
            assert first["year"] == 2024
            await asyncio.wait_for(page2_started.wait(), timeout=2.0)

        assert page2_cancelled is True

    leaked = asyncio.all_tasks() - baseline_tasks
    assert leaked == set(), f"Leaked paginate tasks on {source_code}: {leaked}"
