"Parser and metadata regression tests for rondonia_scraper."

from __future__ import annotations

from bs4 import BeautifulSoup
from conftest import make_mock_response, make_scraper
from parser_assertions import (
    ScraperClassTests,
    SituationsConstantTests,
    TypesConstantTests,
)

from legisbr.core.query import Query
from legisbr.core.scraper import BaseScraper
from legisbr.scrapers.states.ro import SITUATIONS, TYPES, RondoniaCotelScraper


def _make_scraper(**kwargs) -> RondoniaCotelScraper:
    """Instantiate RondoniaCotelScraper with injected dependencies."""
    return make_scraper(RondoniaCotelScraper, **kwargs)


class TestTypesConstant(TypesConstantTests):
    TYPES = TYPES
    EXPECTED_COUNT = 5
    REQUIRED_KEYS = {
        "Constituição Estadual",
        "Decreto-Lei",
        "Lei Complementar",
        "Lei Ordinária",
        "Decreto Numerado",
    }
    REQUIRE_INT_VALUES = False


class TestSituationsConstant(SituationsConstantTests):
    SITUATIONS = SITUATIONS
    EXPECTED_TYPE = list
    EXPECTED_EMPTY = True


class TestClassAttributes(ScraperClassTests):
    SCRAPER_CLS = RondoniaCotelScraper
    STATE_NAME = "Rondônia"


class TestFormatSearchUrl:
    def test_includes_type_id(self):
        scraper = _make_scraper()
        url = scraper._format_search_url("leiord", 2023)
        assert "leiord" in url

    def test_includes_year(self):
        scraper = _make_scraper()
        url = scraper._format_search_url("leiord", 2023)
        assert "2023" in url

    def test_includes_base_url(self):
        scraper = _make_scraper()
        url = scraper._format_search_url("declei", 2020)
        assert url.startswith("https://ditel.casacivil.ro.gov.br/COTEL")

    def test_correct_pattern(self):
        scraper = _make_scraper()
        url = scraper._format_search_url("leicomp", 2022)
        assert (
            url
            == "https://ditel.casacivil.ro.gov.br/COTEL/Livros/listleicomp.aspx?ano=2022"
        )


def _make_list_soup(rows_html: str) -> BeautifulSoup:
    """Wrap rows in the expected table structure."""
    html = f'<html><body><table id="ContentPlaceHolder1_DataList1"><tbody>{rows_html}</tbody></table></body></html>'
    return BeautifulSoup(html, "lxml")


def _make_valid_row(
    title: str = "Lei Ordinária 1/2023",
    doc_id: str = "42",
    summary: str = "Dispõe sobre algo.",
    pdf_filename: str = "leiord1.pdf",
    detail_href: str = "/COTEL/Livros/detalhes.aspx?id=42",
) -> str:
    return f'<tr><td><div><a href="{detail_href}">{title}</a><a href="/COTEL/Livros/Files/{pdf_filename}">{pdf_filename}</a><span id="ementadocLabel">{summary}</span><span id="coddocLabel">{doc_id}</span></div></td></tr>'


class TestSearchRefsAndConstitution:
    async def test_search_refs_narrows_to_requested_type_only(self):
        assert RondoniaCotelScraper.list_documents is BaseScraper.list_documents
        scraper = _make_scraper(years=range(1981, 2026))
        html = f'<html><body><table id="ContentPlaceHolder1_DataList1"><tbody>{_make_valid_row(title="Lei Ordinária 1/2024")}</tbody></table></body></html>'
        scraper.http.request.side_effect = [make_mock_response(html)]

        refs = [
            ref
            async for ref in scraper.search_refs(
                Query(years=2024, type="Lei Ordinária"), strict_native=True
            )
        ]
        assert len(refs) == 1
        assert refs[0]["type"] == "Lei Ordinária"
        scraper.http.request.assert_awaited_once_with(
            "https://ditel.casacivil.ro.gov.br/COTEL/Livros/listleiord.aspx?ano=2024"
        )

    async def test_constitution_emitted_once_per_run_and_searchable_by_1989(self):
        scraper = _make_scraper(years=range(2024, 2026))
        y2024 = [
            ref
            async for ref in scraper.list_type(
                2024, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ]
        y2025 = [
            ref
            async for ref in scraper.list_type(
                2025, "Constituição Estadual", TYPES["Constituição Estadual"]
            )
        ]
        assert len(y2024) == 1 and y2024[0]["year"] == 1989
        assert y2025 == []

        # Even on a full-range scraper (like Client), searching 1989 finds the Constitution without HTTP calls.
        full_scraper = _make_scraper(years=range(1981, 2026))
        found = [
            ref
            async for ref in full_scraper.search_refs(
                Query(years=1989, type="Constituição Estadual"), strict_native=True
            )
        ]
        assert len(found) == 1
        assert found[0]["document_url"].endswith("/Livros/CE1989-2014.pdf")
        full_scraper.http.request.assert_not_awaited()

    async def test_get_docs_links_handles_uppercase_pdf_query_params_and_subdirectories(
        self,
    ):
        scraper = _make_scraper()
        row = (
            "<tr><td><div>"
            '<a href="/COTEL/Livros/detalhes.aspx?id=7">Lei Ordinária 7/2024</a>'
            '<a href="Files/2024/sub/Lei_7.PDF?v=2">PDF</a>'
            '<span id="ementadocLabel">Ementa teste.</span>'
            '<span id="coddocLabel">7</span>'
            "</div></td></tr>"
        )
        html = f'<html><body><table id="ContentPlaceHolder1_DataList1"><tbody>{row}</tbody></table></body></html>'
        scraper.http.request.side_effect = [make_mock_response(html)]
        docs = await scraper._get_docs_links(
            "https://ditel.casacivil.ro.gov.br/COTEL/Livros/listleiord.aspx?ano=2024"
        )
        assert len(docs) == 1
        assert (
            docs[0]["_pdf_link"]
            == "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/2024/sub/Lei_7.PDF?v=2"
        )


def _make_minimal_docx_bytes() -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
    return buf.getvalue()


_OLE2_DOC_BYTES = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64
_VALID_MD = (
    "Art. 1º Fica instituída a política estadual de Rondônia com texto suficiente "
    "para validação completa de markdown."
)


class TestWordSidecarFallback:
    def test_base_url_uses_https(self):
        assert (
            RondoniaCotelScraper.base_url == "https://ditel.casacivil.ro.gov.br/COTEL"
        )

    async def test_primary_pdf_path_succeeds_without_sidecar_requests(self):
        from unittest.mock import AsyncMock

        from legisbr.core.document import Document

        scraper = _make_scraper()
        pdf_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/L2741.pdf"
        expected_doc = Document(
            year=2024,
            type="Lei Ordinária",
            title="Lei Ordinária 2741/2024",
            situation="Não consta revogação expressa",
            document_url=pdf_url,
            text_markdown=_VALID_MD,
            raw=b"%PDF-1.4",
            raw_ext=".pdf",
        )
        scraper.fetch_pdf = AsyncMock(return_value=expected_doc)
        scraper.http.request = AsyncMock(
            side_effect=AssertionError(
                "Sidecar must not be requested when PDF succeeds"
            )
        )
        doc = await scraper.fetch(
            {
                "year": 2024,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária 2741/2024",
                "situation": "Não consta revogação expressa",
                "document_url": pdf_url,
                "_pdf_link": pdf_url,
            }
        )
        assert doc is expected_doc
        scraper.http.request.assert_not_awaited()

    async def test_docx_fallback_on_404(self, monkeypatch):
        from unittest.mock import AsyncMock

        from legisbr.core.http import HttpError
        from legisbr.scrapers.states import ro as ro_mod

        scraper = _make_scraper()
        pdf_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/L2741.pdf"
        docx_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/L2741.docx"
        docx_bytes = _make_minimal_docx_bytes()

        scraper.fetch_pdf = AsyncMock(side_effect=HttpError(pdf_url, 404, "Not Found"))
        monkeypatch.setattr(
            ro_mod, "bytes_to_markdown", AsyncMock(return_value=_VALID_MD)
        )
        requested: list[str] = []

        async def fake_req(url: str, **_kw):
            requested.append(url)
            if url == docx_url:
                return make_mock_response(
                    docx_bytes,
                    status=200,
                    content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            return make_mock_response(b"", status=404)

        scraper.http.request = AsyncMock(side_effect=fake_req)
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Lei Ordinária",
                "title": "Lei Ordinária 2741/2012",
                "situation": "Não consta revogação expressa",
                "document_url": pdf_url,
                "_pdf_link": pdf_url,
            }
        )
        assert doc is not None
        assert requested == [docx_url]
        assert doc.document_url == docx_url
        assert doc.raw == docx_bytes
        assert doc.raw_ext == ".docx"
        assert "Rondônia" in doc.text_markdown

    async def test_doc_fallback_for_decree_on_404_and_ocr_error(self, monkeypatch):
        from unittest.mock import AsyncMock

        from legisbr.core.http import HttpError
        from legisbr.core.ocr import OCRError
        from legisbr.scrapers.states import ro as ro_mod

        pdf_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/D16691.pdf"
        docx_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/DEC16691.docx"
        doc_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/DEC16691.doc"

        monkeypatch.setattr(ro_mod, "doc_bytes_to_markdown", lambda _data: _VALID_MD)

        for failure in (
            HttpError(pdf_url, 404, "Not Found"),
            OCRError("scanned pdf failed"),
            ValueError("PDF needs OCR"),
        ):
            scraper = _make_scraper()
            scraper.fetch_pdf = AsyncMock(side_effect=failure)
            requested: list[str] = []

            async def fake_req(url: str, **_kw):
                requested.append(url)
                if url == doc_url:
                    return make_mock_response(
                        _OLE2_DOC_BYTES, status=200, content_type="application/msword"
                    )
                return make_mock_response(b"", status=404)

            scraper.http.request = AsyncMock(side_effect=fake_req)
            doc = await scraper.fetch(
                {
                    "year": 2012,
                    "type": "Decreto Numerado",
                    "title": "Decreto 16691/2012",
                    "situation": "Não consta revogação expressa",
                    "document_url": pdf_url,
                    "_pdf_link": pdf_url,
                }
            )
            assert doc is not None
            assert requested == [docx_url, doc_url]
            assert doc.document_url == doc_url
            assert doc.raw == _OLE2_DOC_BYTES
            assert doc.raw_ext == ".doc"
            assert "Rondônia" in doc.text_markdown

    async def test_non_404_http_error_and_failed_sidecars_reraise_original(self):
        from unittest.mock import AsyncMock

        import pytest

        from legisbr.core.http import HttpError

        pdf_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/L2741.pdf"
        ref = {
            "year": 2012,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária 2741/2012",
            "situation": "Não consta revogação expressa",
            "document_url": pdf_url,
            "_pdf_link": pdf_url,
        }

        # 500 error must NOT attempt sidecar fallback.
        scraper_500 = _make_scraper()
        scraper_500.fetch_pdf = AsyncMock(
            side_effect=HttpError(pdf_url, 500, "Server Error")
        )
        scraper_500.http.request = AsyncMock(
            side_effect=AssertionError("Must not probe sidecars on HTTP 500")
        )
        with pytest.raises(HttpError) as exc_500:
            await scraper_500.fetch(ref)
        assert exc_500.value.status == 500

        # 404 with soft-404 HTML sidecar responses must re-raise original 404.
        scraper_404 = _make_scraper()
        orig_404 = HttpError(pdf_url, 404, "Not Found")
        scraper_404.fetch_pdf = AsyncMock(side_effect=orig_404)
        scraper_404.http.request = AsyncMock(
            return_value=make_mock_response(
                b"<html><body>Not found</body></html>", status=200
            )
        )
        with pytest.raises(HttpError) as exc_404:
            await scraper_404.fetch(ref)
        assert exc_404.value is orig_404

    async def test_decree_falls_back_to_original_d_stem_when_dec_sidecars_404(
        self, monkeypatch
    ):
        from unittest.mock import AsyncMock

        from legisbr.core.http import HttpError
        from legisbr.scrapers.states import ro as ro_mod

        pdf_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/D16691.pdf"
        orig_doc_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/D16691.doc"
        monkeypatch.setattr(ro_mod, "doc_bytes_to_markdown", lambda _data: _VALID_MD)

        scraper = _make_scraper()
        scraper.fetch_pdf = AsyncMock(side_effect=HttpError(pdf_url, 404, "Not Found"))
        requested: list[str] = []

        async def fake_req(url: str, **_kw):
            requested.append(url)
            if url == orig_doc_url:
                return make_mock_response(
                    _OLE2_DOC_BYTES, status=200, content_type="application/msword"
                )
            return make_mock_response(b"", status=404)

        scraper.http.request = AsyncMock(side_effect=fake_req)
        doc = await scraper.fetch(
            {
                "year": 2012,
                "type": "Decreto Numerado",
                "title": "Decreto 16691/2012",
                "situation": "Não consta",
                "document_url": pdf_url,
                "_pdf_link": pdf_url,
            }
        )
        assert doc is not None
        assert doc.document_url == orig_doc_url
        assert doc.raw_ext == ".doc"
        assert requested == [
            "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/DEC16691.docx",
            "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/DEC16691.doc",
            "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/D16691.docx",
            orig_doc_url,
        ]

    async def test_sidecar_docx_error_falls_through_to_doc_and_invalid_doc_reraises_original(
        self, monkeypatch
    ):
        from unittest.mock import AsyncMock

        import pytest

        from legisbr.core.http import HttpError
        from legisbr.scrapers.states import ro as ro_mod

        pdf_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/L2741.pdf"
        docx_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/L2741.docx"
        doc_url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/Files/L2741.doc"
        docx_bytes = _make_minimal_docx_bytes()
        ref = {
            "year": 2012,
            "type": "Lei Ordinária",
            "title": "Lei Ordinária 2741/2012",
            "situation": "Não consta",
            "document_url": pdf_url,
            "_pdf_link": pdf_url,
        }

        # (a) Corrupt .docx falls through to working .doc.
        monkeypatch.setattr(
            ro_mod,
            "bytes_to_markdown",
            AsyncMock(side_effect=ValueError("corrupt docx")),
        )
        monkeypatch.setattr(ro_mod, "doc_bytes_to_markdown", lambda _data: _VALID_MD)
        scraper = _make_scraper()
        scraper.fetch_pdf = AsyncMock(side_effect=HttpError(pdf_url, 404, "Not Found"))

        async def fake_both(url: str, **_kw):
            if url == docx_url:
                return make_mock_response(docx_bytes, status=200)
            if url == doc_url:
                return make_mock_response(_OLE2_DOC_BYTES, status=200)
            return make_mock_response(b"", status=404)

        scraper.http.request = AsyncMock(side_effect=fake_both)
        doc = await scraper.fetch(ref)
        assert doc.document_url == doc_url
        assert doc.raw_ext == ".doc"

        # (b) Too-short markdown or doc_bytes_to_markdown failure re-raises original PDF error.
        for bad_doc in (
            lambda _d: "curto",
            lambda _d: (_ for _ in ()).throw(ValueError("bad ole2")),
        ):
            monkeypatch.setattr(ro_mod, "doc_bytes_to_markdown", bad_doc)
            scraper_bad = _make_scraper()
            orig_exc = HttpError(pdf_url, 404, "Not Found")
            scraper_bad.fetch_pdf = AsyncMock(side_effect=orig_exc)
            scraper_bad.http.request = AsyncMock(side_effect=fake_both)
            with pytest.raises(HttpError) as exc_info:
                await scraper_bad.fetch(ref)
            assert exc_info.value is orig_exc

    async def test_listing_rejects_malformed_or_error_html_and_accepts_valid_empty_cotel(
        self,
    ):
        import pytest

        url = "https://ditel.casacivil.ro.gov.br/COTEL/Livros/listleiord.aspx?ano=2024"
        for bad_html in (
            "<html><body><h1>Server Error in '/COTEL' Application.</h1></body></html>",
            "<html><body><p>Unexpected gateway page</p></body></html>",
        ):
            scraper = _make_scraper()
            scraper.http.request.side_effect = [make_mock_response(bad_html)]
            with pytest.raises(ValueError, match="Malformed Rondônia COTEL"):
                await scraper._get_docs_links(url)

        valid_empty = (
            '<html><body><form method="post" action="listleiord.aspx">'
            '<input type="hidden" name="__VIEWSTATE" value="abc" />'
            "</form></body></html>"
        )
        scraper_ok = _make_scraper()
        scraper_ok.http.request.side_effect = [make_mock_response(valid_empty)]
        assert await scraper_ok._get_docs_links(url) == []
