"Parser and metadata regression tests for sapl_scraper."

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from conftest import make_scraper

from legisbr.core.sapl import SAPLBaseScraper

TYPES: dict[str, int] = {"Lei Ordinária": 2, "Lei Complementar": 1, "Decreto": 3}


def _make_scraper(**kwargs) -> SAPLBaseScraper:
    """Instantiate SAPLBaseScraper with injected dependencies."""
    kwargs.setdefault("subjects", {})
    kwargs.setdefault("_id_to_type", {v: k for k, v in TYPES.items()})
    kwargs.setdefault("_page_size", 100)
    return make_scraper(SAPLBaseScraper, **kwargs)


def _make_api_item(
    doc_id: int = 1,
    texto_integral: str | None = "https://sapl.example.leg.br/media/lei.pdf",
    tipo: int = 2,
    title_str: str = "Lei Ordinária 1/2023",
    ano: int = 2023,
    **kwargs,
) -> dict:
    """Build a single SAPL API result item."""
    return {
        "id": doc_id,
        "numero": str(doc_id),
        "__str__": title_str,
        "link_detail_backend": f"/norma/{doc_id}",
        "ementa": "Ementa da norma.",
        "assuntos": [],
        "data": "2023-01-01",
        "ano": ano,
        "esfera_federacao": None,
        "veiculo_publicacao": None,
        "texto_integral": texto_integral,
        "data_vigencia": None,
        "tipo": tipo,
        **kwargs,
    }


class TestFindContentStart:
    """Tests for _find_content_start (CC=26, ~83 lines)."""

    def _find(self, lines: list[str], expected_title: str | None = None) -> int:
        scraper = _make_scraper()
        return scraper._find_content_start(lines, expected_title)

    def test_exact_title_match(self):
        lines = [
            "GOVERNO DO ESTADO",
            "GABINETE DO GOVERNADOR",
            "Lei Ordinária nº 123/2023",
            "Art. 1º Fica criado...",
        ]
        idx = self._find(lines, expected_title="Lei Ordinária nº 123/2023")
        assert idx == 2

    def test_title_match_case_insensitive(self):
        lines = ["Cabeçalho qualquer", "LEI ORDINÁRIA Nº 123/2023", "Art. 1º Algo"]
        idx = self._find(lines, expected_title="Lei Ordinária nº 123/2023")
        assert idx == 1

    def test_fuzzy_title_score_match(self):
        """When exact match fails, token scoring picks the best candidate."""
        lines = ["Página do estado", "LEI COMPLEMENTAR 456 de 2023", "Art. 1º Texto."]
        idx = self._find(lines, expected_title="Lei Complementar nº 456/2023")
        assert idx == 1

    def test_fallback_to_numbered_sapl_title(self):
        """Without an expected title, picks the last numbered SAPL title line."""
        lines = ["GOVERNO DO ESTADO", "DECRETO 99/2022", "Art. 1º Algo qualquer."]
        idx = self._find(lines, expected_title=None)
        assert idx == 1

    def test_returns_zero_for_empty_lines(self):
        assert self._find([], expected_title="Decreto 1/2023") == 0

    def test_returns_zero_when_no_markers(self):
        """Lines with no SAPL title patterns should return 0."""
        lines = ["Algum texto qualquer", "Mais texto sem padrão"]
        assert self._find(lines, expected_title=None) == 0

    def test_prefers_candidate_before_first_article(self):
        """When multiple title-like lines exist, picks one before Art. 1º."""
        lines = [
            "LEI 10/2020",
            "Art. 1º Primeiro artigo.",
            "LEI 20/2020",
            "Art. 2º Segundo artigo.",
        ]
        idx = self._find(lines, expected_title=None)
        assert idx == 0

    def test_title_starts_with_expected(self):
        """A line that starts with the expected title should be matched."""
        lines = ["Preâmbulo", "Decreto nº 5 - Regulamenta a Lei X", "Art. 1º Texto."]
        idx = self._find(lines, expected_title="Decreto nº 5")
        assert idx == 1


class TestGetDocsLinks:
    """Tests for _get_docs_links — JSON parsing from SAPL API."""

    @pytest.mark.asyncio
    async def test_parses_single_item(self):
        scraper = _make_scraper()
        item = _make_api_item(doc_id=10, tipo=1)
        data = {"results": [item]}
        result = await scraper._get_docs_links("https://api.example.com/", data=data)
        assert len(result) == 1
        assert result[0]["id"] == 10
        assert result[0]["type"] == scraper._resolve_type_name(1)
        assert result[0]["_pdf_link"] == item["texto_integral"]
        assert result[0]["title"] == "Lei Ordinária 1/2023"

    @pytest.mark.asyncio
    async def test_infers_valid_situation_when_no_data_vigencia(self):
        scraper = _make_scraper()
        item = _make_api_item(data_vigencia=None)
        data = {"results": [item]}
        result = await scraper._get_docs_links("https://api.example.com/", data=data)
        assert result[0]["situation"] == "Não consta revogação expressa"

    @pytest.mark.asyncio
    async def test_infers_invalid_situation_when_data_vigencia_set(self):
        scraper = _make_scraper()
        item = _make_api_item(data_vigencia="2024-01-01")
        data = {"results": [item]}
        result = await scraper._get_docs_links("https://api.example.com/", data=data)
        assert result[0]["situation"] == "Revogada"


async def test_fetch_failure_names_each_variant_cause():
    """The errors table must say why every attachment variant failed."""
    scraper = _make_scraper(base_url="https://sapl.example.leg.br")
    scraper.download = AsyncMock(
        side_effect=[ValueError("Expected PDF"), ValueError("PDF OCR failed")]
    )
    ref = {"title": "Lei 1", "_pdf_link": "http://sapl.example.leg.br/media/lei.pdf"}
    with pytest.raises(ValueError) as caught:
        await scraper.fetch(ref)
    assert "Expected PDF" in str(caught.value)
    assert "PDF OCR failed" in str(caught.value)


BODY = "\n".join(
    f"Art. {n}º Fica estabelecida a disposição número {n} desta norma estadual."
    for n in range(1, 40)
)


class TestCleanSaplPdfMarkdownKeepsTheLaw:
    """Regressions from the 2012 live run: 63 PB/PI/RR documents lost most of their text."""

    def test_late_sentence_starting_with_lei_does_not_cut_the_body(self):
        # The PDF text layer splits the title across lines, so only the late sentence looks numbered.
        text = f"ESTADO DA PARAÍBA\nLEI N°\n9.725\n, DE\n29\nDE\nMAIO\nDE 2012\n{BODY}\nLei no prazo de 90 (noventa) dias.\nPALÁCIO DO GOVERNO"
        cleaned = _make_scraper()._clean_sapl_pdf_markdown(
            text, "Lei Ordinária nº 9.725, de 29 de maio de 2012"
        )
        assert "Art. 1º" in cleaned and "Art. 39º" in cleaned

    def test_title_found_late_in_a_reversed_text_layer_keeps_everything(self):
        text = f"{BODY}\nDECRETO LEGISLATIVO N° 337 DE 3 DE JULHO DE 2012\nASSEMBLEIA"
        cleaned = _make_scraper()._clean_sapl_pdf_markdown(
            text, "Decreto Legislativo nº 337, de 03 de julho de 2012"
        )
        assert "Art. 1º" in cleaned

    def test_footer_block_does_not_swallow_annex_tables(self):
        table = "\n".join(
            f"| 4313/{n} | Cargo {n} | R$ 325,00 |" for n in range(10, 30)
        )
        text = f"LEI Nº 877\n{BODY}\nAssinatura eletrônica do Presidente\n{table}"
        cleaned = _make_scraper()._clean_sapl_pdf_markdown(text, "Lei nº 877")
        assert "Cargo 29" in cleaned and "Assinatura" not in cleaned

    def test_extra_document_is_cut_only_after_the_closing_formula(self):
        text = (
            f"LEI Nº 9.884\n{BODY[:200]}\nexpediente normal na repartição fiscal, observado o § 2°\n"
            f"{BODY[200:]}\nPALÁCIO DO GOVERNO DO ESTADO, em João Pessoa\nOfício Pres. SGM nº 12/2012\nSenhor Governador"
        )
        scraper = _make_scraper(_EXTRA_DOC_START_PATTERNS=("ofício pres. sgm",))
        cleaned = scraper._clean_sapl_pdf_markdown(text, "Lei nº 9.884")
        assert "Art. 39º" in cleaned and "expediente normal" in cleaned
        assert "Senhor Governador" not in cleaned

    def test_markdown_formatted_heading_trims_preceding_diario_oficial_tail(self):
        text = (
            "§ 2º Resto de norma anterior no Diário Oficial.\n\n"
            "## LEI Nº 6.292, DE 19 DE DEZEMBRO DE 2012\n\n"
            f"{BODY}"
        )
        cleaned = _make_scraper()._clean_sapl_pdf_markdown(
            text, "Lei nº 6.292, de 19 de dezembro de 2012"
        )
        assert cleaned.startswith("## LEI Nº 6.292, DE 19 DE DEZEMBRO DE 2012")
        assert "Resto de norma anterior" not in cleaned

    def test_ocr_merged_lein0_header_is_matched_and_cross_reference_is_ignored(self):
        text = (
            '"Amazônia: Patrimônio dos Brasileiros"\n'
            "LEIN0 869 DE 13 DE NOVEMBRO DE 2012.\n"
            'Altera a redação da\nLei n° 431/2004, que "Declara área turística".\n'
            "O GOVERNADOR DO ESTADO DE RORAIMA\n"
            "Faço saber que a Assembleia aprovou e eu sanciono a seguinte\n"
            "Lei:\n"
            f"{BODY}"
        )
        cleaned = _make_scraper()._clean_sapl_pdf_markdown(
            text, "Lei Ordinária nº 869, de 13 de novembro de 2012"
        )
        assert cleaned.startswith("LEIN0 869 DE 13 DE NOVEMBRO DE 2012.")
        assert "Lei n° 431/2004" in cleaned

    def test_mid_body_promulgating_lei_colon_never_chops_header(self):
        text = (
            "ESTADO DA PARAÍBA\n"
            "LEI N°\n"
            "9.755\n"
            "Dispõe sobre utilidade pública.\n"
            "Faço saber que a Assembleia decreta e eu sanciono a seguinte\n"
            "Lei:\n"
            f"{BODY}"
        )
        cleaned = _make_scraper()._clean_sapl_pdf_markdown(
            text, "Lei Ordinária nº 9.755, de 08 de junho de 2012"
        )
        assert not cleaned.startswith("Lei:")
        assert "Dispõe sobre utilidade pública." in cleaned
        assert "Art. 1º" in cleaned

    def test_five_digit_unformatted_norm_number_does_not_conflict_with_day(self):
        scraper = _make_scraper()
        assert (
            scraper._conflicts_with_expected_number(
                "LEI Nº 13500, DE 15 DE MAIO DE 2024", "13500"
            )
            is False
        )
        assert (
            scraper._select_best_title_candidate(
                ["ESTADO DA PARAÍBA", "LEI Nº 13500"],
                [1],
                expected_title="Lei Ordinária nº 13500",
            )
            == 1
        )
        text = (
            "DIÁRIO OFICIAL DO ESTADO\n"
            "TEXTO DE ATO ANTERIOR\n"
            "LEI Nº 13500, DE 15 DE MAIO DE 2024\n"
            f"{BODY}"
        )
        cleaned = scraper._clean_sapl_pdf_markdown(
            text, "Lei Ordinária nº 13500, de 15 de maio de 2024"
        )
        assert cleaned.startswith("LEI Nº 13500, DE 15 DE MAIO DE 2024")
        assert "TEXTO DE ATO ANTERIOR" not in cleaned


async def test_ensure_subjects_is_locked_and_atomic_on_failure():
    import asyncio

    from conftest import make_mock_json_response

    scraper = _make_scraper(base_url="https://sapl.example.leg.br")
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def fake_request(url: str, **kwargs):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return make_mock_json_response(
            {
                "pagination": {"total_pages": 1},
                "results": [{"id": 1, "assunto": "Saúde"}],
            }
        )

    scraper.http.request = fake_request
    t1 = asyncio.create_task(scraper._ensure_subjects())
    t2 = asyncio.create_task(scraper._ensure_subjects())
    await started.wait()
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(t1, t2)
    assert calls == 1
    assert scraper.subjects == {1: "Saúde"}

    # Failure on page 2 must NOT leave partial subjects or mark _subjects_loaded=True.
    scraper2 = _make_scraper(base_url="https://sapl.example.leg.br")
    scraper2.http.request = AsyncMock(
        side_effect=[
            make_mock_json_response(
                {
                    "pagination": {"total_pages": 2},
                    "results": [{"id": 1, "assunto": "Parcial"}],
                }
            ),
            RuntimeError("page 2 failed"),
        ]
    )
    with pytest.raises(RuntimeError, match="page 2 failed"):
        await scraper2._ensure_subjects()
    assert scraper2.subjects == {}
    assert scraper2._subjects_loaded is False


async def test_ensure_subjects_fetches_remaining_pages_concurrently_in_deterministic_order():
    import asyncio

    from conftest import make_mock_json_response

    scraper = _make_scraper(base_url="https://sapl.example.leg.br")
    in_flight_pages: set[int] = set()
    all_remaining_started = asyncio.Event()

    async def fake_request(url: str, **kwargs):
        if "page=1&" in url:
            return make_mock_json_response(
                {
                    "pagination": {"total_pages": 4},
                    "results": [{"id": 1, "assunto": "Saúde"}],
                }
            )
        page = int(url.split("page=")[1].split("&")[0])
        in_flight_pages.add(page)
        if in_flight_pages == {2, 3, 4}:
            all_remaining_started.set()
        await asyncio.wait_for(all_remaining_started.wait(), timeout=2.0)
        # Complete page 4 before page 2 to verify deterministic page-order merge.
        if page == 2:
            await asyncio.sleep(0.02)
            return make_mock_json_response(
                {
                    "pagination": {"total_pages": 4},
                    "results": [
                        {"id": 2, "assunto": "Educação"},
                        {"id": 99, "assunto": "FromPage2"},
                    ],
                }
            )
        if page == 3:
            await asyncio.sleep(0.01)
            return make_mock_json_response(
                {
                    "pagination": {"total_pages": 4},
                    "results": [{"id": 3, "assunto": "Cultura"}],
                }
            )
        return make_mock_json_response(
            {
                "pagination": {"total_pages": 4},
                "results": [
                    {"id": 4, "assunto": "Transporte"},
                    {"id": 99, "assunto": "FromPage4"},
                ],
            }
        )

    scraper.http.request = fake_request
    await scraper._ensure_subjects()
    assert scraper._subjects_loaded is True
    assert scraper.subjects == {
        1: "Saúde",
        2: "Educação",
        3: "Cultura",
        4: "Transporte",
        99: "FromPage4",
    }


async def test_get_docs_links_defensive_fields_and_filters_empty_subjects():
    scraper = _make_scraper(
        base_url="https://sapl.example.leg.br", subjects={10: "Educação"}
    )
    data = {
        "pagination": None,
        "results": [
            _make_api_item(
                doc_id=1,
                assuntos=[10, 999],
                link_detail_backend=None,
                texto_integral=None,
            ),
            _make_api_item(doc_id=2, assuntos=None),
            _make_api_item(doc_id=3, ano=None),
            _make_api_item(doc_id=4, title_str=""),
        ],
    }
    refs = await scraper._get_docs_links("https://sapl.example.leg.br/api/", data=data)
    assert len(refs) == 2
    assert refs[0]["subject"] == ["Educação"]
    assert refs[0]["document_url"] == ""
    assert refs[1]["subject"] == []


async def test_list_documents_early_break_cancels_paginate_tasks():
    import asyncio

    from conftest import make_mock_json_response

    scraper = _make_scraper(base_url="https://sapl.example.leg.br", workers=2)
    page_2_cancelled = asyncio.Event()
    page_2_started = asyncio.Event()

    async def fake_request(url: str, **kwargs):
        if "assuntonorma" in url:
            return make_mock_json_response(
                {"pagination": {"total_pages": 1}, "results": []}
            )
        if "page=1&" in url:
            return make_mock_json_response(
                {
                    "pagination": {"total_pages": 4},
                    "results": [_make_api_item(doc_id=1)],
                }
            )
        page_2_started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            page_2_cancelled.set()
            raise
        return make_mock_json_response(
            {"pagination": {"total_pages": 4}, "results": []}
        )

    scraper.http.request = fake_request
    before_tasks = set(asyncio.all_tasks())
    gen = scraper.list_documents(2023)
    try:
        async for ref in gen:
            await asyncio.wait_for(page_2_started.wait(), timeout=2.0)
            assert ref["id"] == 1
            break
    finally:
        await gen.aclose()
    assert page_2_cancelled.is_set()
    assert not (set(asyncio.all_tasks()) - before_tasks)


async def test_sapl_search_refs_normalizes_number_and_applies_page_size_floor():
    from conftest import make_mock_json_response

    from legisbr.core.query import Query

    scraper = _make_scraper(base_url="https://sapl.example.leg.br", types=TYPES)
    seen_urls: list[str] = []

    async def fake_request(url: str, **kwargs):
        seen_urls.append(url)
        return make_mock_json_response(
            {
                "pagination": None,
                "results": [
                    _make_api_item(
                        doc_id=14133,
                        title_str="Lei Ordinária nº 14.133/2023",
                        ano=2023,
                    )
                ],
            }
        )

    scraper.http.request = fake_request
    refs = [
        ref
        async for ref in scraper.search_refs(
            Query(years=2023, number="14.133", limit=1)
        )
    ]
    assert len(refs) == 1
    assert "numero=14133" in seen_urls[0]
    assert "page_size=20" in seen_urls[0]


async def test_sapl_fetch_validation_error_does_not_retry_and_strips_underscore_keys():
    from pydantic import ValidationError

    scraper = _make_scraper(base_url="https://sapl.example.leg.br")
    # Short invalid markdown triggers Pydantic ValidationError on Document(...)
    scraper.download = AsyncMock(return_value=("too short", b"%PDF-1.4", ".pdf"))
    ref = {
        "year": 2023,
        "title": "Lei 1",
        "type": "Lei Ordinária",
        "situation": "Vigente",
        "document_url": "http://sapl.example.leg.br/media/lei.pdf",
        "_pdf_link": "http://sapl.example.leg.br/media/lei.pdf",
    }
    with pytest.raises(ValidationError):
        await scraper.fetch(ref)
    # Must NOT fall back to the HTTP variant after HTTPS already downloaded & failed validation!
    assert scraper.download.await_count == 1

    # Valid markdown succeeds, sets document_url to the winning URL, strips _pdf_link,
    # and works when _pdf_link is absent (fallback to document_url attachment).
    valid_md = "LEI ORDINÁRIA Nº 1/2023\n\n" + "Art. 1º Texto completo da norma. " * 4
    scraper.download = AsyncMock(return_value=(valid_md, b"%PDF-1.4", ".pdf"))
    doc = await scraper.fetch(
        {
            "year": 2023,
            "title": "Lei 1",
            "type": "Lei Ordinária",
            "situation": "Vigente",
            "document_url": "http://sapl.example.leg.br/media/lei.pdf",
        }
    )
    assert doc.document_url == "https://sapl.example.leg.br/media/lei.pdf"
    assert not hasattr(doc, "_pdf_link")

    # Detail-page fallback URL without attachment must fail clearly.
    with pytest.raises(ValueError, match="texto_integral"):
        await scraper.fetch(
            {
                "year": 2023,
                "title": "Lei 1",
                "document_url": "https://sapl.example.leg.br/norma/123",
            }
        )


async def test_sapl_search_refs_splits_slash_qualified_number():
    from urllib.parse import parse_qs, urlsplit

    from conftest import make_mock_json_response

    from legisbr.core.query import Query

    scraper = _make_scraper(base_url="https://sapl.example.leg.br", types=TYPES)
    seen_urls: list[str] = []

    async def fake_request(url: str, **kwargs):
        seen_urls.append(url)
        return make_mock_json_response(
            {
                "pagination": {"total_pages": 1},
                "results": [
                    _make_api_item(
                        doc_id=42,
                        title_str="Lei Ordinária nº 42/2021",
                        ano=2021,
                    )
                ],
            }
        )

    scraper.http.request = fake_request
    refs = [
        ref
        async for ref in scraper.search_refs(
            Query(years=2021, number="42/2021", limit=5)
        )
    ]
    assert len(refs) == 1
    assert refs[0]["id"] == 42
    qs = parse_qs(urlsplit(seen_urls[0]).query)
    assert qs["numero"] == ["42"]
    assert qs["ano"] == ["2021"]


async def test_sapl_setup_is_noop_and_list_documents_loads_subjects_once():
    from conftest import make_mock_json_response

    scraper = _make_scraper(base_url="https://sapl.example.leg.br", types=TYPES)
    requested: list[str] = []

    async def fake_request(url: str, **kwargs):
        requested.append(url)
        if "assuntonorma" in url:
            return make_mock_json_response(
                {
                    "pagination": {"total_pages": 1},
                    "results": [{"id": 7, "assunto": "Saúde"}],
                }
            )
        return make_mock_json_response(
            {
                "pagination": {"total_pages": 1},
                "results": [_make_api_item(doc_id=1, ano=2023, assuntos=[7])],
            }
        )

    scraper.http.request = fake_request

    # setup() must perform zero HTTP requests so single-norm get()/fetch_ref() stay fast.
    await scraper.setup()
    assert requested == []
    assert scraper.subjects == {}

    # list_documents() lazily loads subjects once and reuses them across years.
    refs_2023 = [ref async for ref in scraper.list_documents(2023)]
    refs_2024 = [ref async for ref in scraper.list_documents(2024)]
    assert refs_2023[0]["subject"] == ["Saúde"]
    assert refs_2024[0]["subject"] == ["Saúde"]
    assert sum(1 for u in requested if "assuntonorma" in u) == 1


@pytest.mark.parametrize(
    "error_cls_name", ["ResponseTooLargeError", "_BlockedAddressError"]
)
async def test_sapl_fetch_never_downgrades_https_to_http_on_security_or_size_error(
    error_cls_name,
):
    from legisbr.core import http as http_mod

    error_cls = getattr(http_mod, error_cls_name)
    scraper = _make_scraper(base_url="https://sapl.example.leg.br")
    seen_urls: list[str] = []

    async def fake_download(url: str):
        seen_urls.append(url)
        raise error_cls(f"blocked or too large: {url}")

    scraper.download = fake_download  # type: ignore[method-assign]
    ref = {
        "year": 2024,
        "title": "Lei 1",
        "type": "Lei Ordinária",
        "situation": "Vigente",
        "document_url": "http://sapl.example.leg.br/media/big.pdf",
        "_pdf_link": "http://sapl.example.leg.br/media/big.pdf",
    }
    with pytest.raises(error_cls):
        await scraper.fetch(ref)
    assert seen_urls == ["https://sapl.example.leg.br/media/big.pdf"]


def test_find_exact_title_match_requires_word_boundary():
    scraper = _make_scraper()
    lines = [
        "LEI Nº 10/2024",
        "Art. 1º Texto da lei anterior no Diário Oficial.",
        "LEI Nº 1/2024",
        "Art. 1º Texto da lei correta.",
    ]
    assert scraper._find_content_start(lines, "Lei nº 1") == 2

    lines_dec = [
        "DECRETO Nº 50/2024",
        "Art. 1º Decreto anterior.",
        "Decreto nº 5 - Regulamenta matéria estadual",
        "Art. 1º Decreto correto.",
    ]
    assert scraper._find_content_start(lines_dec, "Decreto nº 5") == 2


@pytest.mark.parametrize(
    "payloads",
    [
        [{"detail": "throttled"}],
        [["not", "a", "dict"]],
        [
            {
                "pagination": {"total_pages": 2},
                "results": [{"id": 1, "assunto": "Saúde"}],
            },
            {"detail": "page 2 malformed"},
        ],
    ],
    ids=["missing-results-p1", "non-dict-p1", "missing-results-p2"],
)
async def test_ensure_subjects_rejects_malformed_http_200_json(payloads):
    from conftest import make_mock_json_response

    scraper = _make_scraper(base_url="https://sapl.example.leg.br")
    scraper.http.request = AsyncMock(
        side_effect=[make_mock_json_response(p) for p in payloads]
    )
    with pytest.raises(ValueError, match="Malformed SAPL assuntonorma"):
        await scraper._ensure_subjects()
    assert scraper._subjects_loaded is False
    assert scraper.subjects == {}


async def test_sapl_iter_year_refs_narrows_by_type_and_preserves_unfiltered_listing():
    import asyncio
    from urllib.parse import parse_qs, urlsplit

    from conftest import make_mock_json_response

    from legisbr.core.http import HttpError
    from legisbr.core.scraper import _search_error_handler

    scraper = _make_scraper(base_url="https://sapl.example.leg.br", types=TYPES)
    seen_urls: list[str] = []

    async def fake_request(url: str, **kwargs):
        seen_urls.append(url)
        if "assuntonorma" in url:
            return make_mock_json_response(
                {"pagination": {"total_pages": 1}, "results": []}
            )
        qs = parse_qs(urlsplit(url).query)
        tipo = int(qs["tipo"][0]) if "tipo" in qs else 2
        if tipo == 3:
            raise HttpError(url, 503, "down")
        return make_mock_json_response(
            {
                "pagination": {"total_pages": 1},
                "results": [_make_api_item(doc_id=tipo, tipo=tipo, ano=2024)],
            }
        )

    scraper.http.request = fake_request  # type: ignore[method-assign]

    # 1. Filtered types passes native &tipo=<id> (case/diacritic-insensitive).
    refs = [ref async for ref in scraper._iter_year_refs(2024, ["lei ordinaria"])]
    assert len(refs) == 1 and refs[0]["type"] == "Lei Ordinária"
    norma_urls = [u for u in seen_urls if "normajuridica" in u]
    assert len(norma_urls) == 1
    assert parse_qs(urlsplit(norma_urls[0]).query)["tipo"] == ["2"]

    # 2. Unknown or empty types make zero normajuridica requests.
    seen_urls.clear()
    assert [ref async for ref in scraper._iter_year_refs(2024, ["Desconhecida"])] == []
    assert [ref async for ref in scraper._iter_year_refs(2024, [])] == []
    assert seen_urls == []

    # 3. Unfiltered (types=None) preserves all-types single-query listing without tipo=.
    refs_all = [ref async for ref in scraper._iter_year_refs(2024, None)]
    assert len(refs_all) == 1
    assert "tipo=" not in seen_urls[-1]

    # 4. Failing type among multiple types is isolated and routes to _search_error_handler when active.
    seen_errors: list[tuple[dict, Exception]] = []

    async def on_err(ref: dict, exc: Exception) -> None:
        seen_errors.append((ref, exc))

    token = _search_error_handler.set(on_err)
    try:
        refs_multi = [
            ref
            async for ref in scraper._iter_year_refs(
                2024, ["Decreto", "Lei Complementar"]
            )
        ]
    finally:
        _search_error_handler.reset(token)
    assert [r["type"] for r in refs_multi] == ["Lei Complementar"]
    assert len(seen_errors) == 1
    assert seen_errors[0][0] == {"year": 2024, "type": "Decreto"}

    # 5. Early aclose() during narrowed listing cancels paginate tasks cleanly.
    page_2_started = asyncio.Event()
    page_2_cancelled = asyncio.Event()

    async def slow_request(url: str, **kwargs):
        if "assuntonorma" in url:
            return make_mock_json_response(
                {"pagination": {"total_pages": 1}, "results": []}
            )
        if "page=1&" in url:
            return make_mock_json_response(
                {
                    "pagination": {"total_pages": 3},
                    "results": [_make_api_item(doc_id=1, tipo=2, ano=2024)],
                }
            )
        page_2_started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            page_2_cancelled.set()
            raise
        return make_mock_json_response(
            {"pagination": {"total_pages": 3}, "results": []}
        )

    scraper2 = _make_scraper(
        base_url="https://sapl.example.leg.br", types=TYPES, workers=2
    )
    scraper2.http.request = slow_request  # type: ignore[method-assign]
    before_tasks = set(asyncio.all_tasks())
    gen = scraper2._iter_year_refs(2024, ["Lei Ordinária"])
    try:
        async for ref in gen:
            await asyncio.wait_for(page_2_started.wait(), timeout=2.0)
            assert ref["id"] == 1
            break
    finally:
        await gen.aclose()
    assert page_2_cancelled.is_set()
    assert not (set(asyncio.all_tasks()) - before_tasks)
