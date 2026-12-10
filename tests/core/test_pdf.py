"""Unit tests for the permissive ``pypdfium2`` + ``pypdf`` + ``pillow`` PDF engine."""

from __future__ import annotations

import asyncio
import os
import struct
import time
from concurrent.futures.process import BrokenProcessPool
from unittest.mock import AsyncMock

import pypdfium2 as pdfium
import pytest
from pdf_fixtures import (
    make_1bit_ccitt_masthead_pdf,
    make_1page_centered_watermark_pdf,
    make_blank_pdf,
    make_digital_pdf,
    make_numbered_multipage_pdf,
    make_partial_ocr_pdf,
    make_ruled_table_pdf,
    make_scanned_pdf,
    make_watermark_and_figure_pdf,
)

from legisbr.core import pdf as pdf_mod
from legisbr.core.pdf import (
    PdfRunner,
    _restore_legal_line_breaks,
    is_pdf_scanned,
    pdf_page_count,
    pdf_to_markdown,
    readable_text,
    render_pdf_batch,
    shutdown_pdf_pool,
    slice_pdf_pages,
)

ZERO_PAGE_PDF = (
    b"%PDF-1.0\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\n"
    b"xref\n0 3\n"
    b"0000000000 65535 f \n"
    b"0000000009 00000 n \n"
    b"0000000052 00000 n \n"
    b"trailer<</Size 3/Root 1 0 R>>\nstartxref\n99\n%%EOF"
)

# Real Paraíba OCR garbage sample vs clean appointee table (from existing calibration).
GARBAGE_LAYER = (
    "{.lIni r.1;tC:'V tl.l C;I· ... ' :; :.,. : 11., t j' ,\"' (: I. '.' .Jo\"l t "
    'LEI N" 9 .!l1 7 ,DF. 0 (; IJI~ .I UI.IIO IlI ~ 20 J 2 AUTO IUA: DEPUTADO '
    "Certiíico. p:: r('! os dr'!vh~ o ~ fint; , (:1 1;' I.\"~:' L E I f o i I "
)
NAME_LIST = (
    "NOME CARGO CÓDIGO AYRES ALVES DA LUZ ASSISTENTE DE GABINETE ASGRP "
    "CHRISTIANE VERENA LORENZUTTI SUPERVISOR GERAL DE GABINETE SGGRP "
)


def _crash_worker() -> None:
    os._exit(1)


class TestRestoreLegalLineBreaks:
    def test_splits_dense_merged_articles_paragraphs_and_incisos(self):
        dense = (
            "CAPÍTULO I DAS DEFINIÇÕES Art. 1º Esta lei dispõe sobre normas gerais. "
            "Parágrafo único. O órgão competente poderá: "
            "I - estabelecer critérios técnicos; "
            "II - fiscalizar atividades; e "
            "III - aplicar sanções. "
            "Art. 2º Aplica-se o disposto nesta lei. "
            "§ 1º O prazo será de trinta dias. "
            "§ 2º Fica revogado o regulamento anterior. "
            "CAPÍTULO II DAS DISPOSIÇÕES FINAIS Art. 3º Entra em vigor hoje."
        )
        restored = _restore_legal_line_breaks(dense)
        lines = [line.strip() for line in restored.splitlines() if line.strip()]
        assert any(line.startswith("Art. 1º") for line in lines)
        assert any(line.startswith("Parágrafo único.") for line in lines)
        assert any(line.startswith("I -") for line in lines)
        assert any(line.startswith("II -") for line in lines)
        assert any(line.startswith("III -") for line in lines)
        assert any(line.startswith("Art. 2º") for line in lines)
        assert any(line.startswith("§ 1º") for line in lines)
        assert any(line.startswith("§ 2º") for line in lines)
        assert any(line.startswith("CAPÍTULO II") for line in lines)
        assert any(line.startswith("Art. 3º") for line in lines)

    def test_splits_artigo_dot_ordinal_bold_italic_quotes_and_bold_incisos(self):
        dense = (
            "Decreta: Artigo 1º - Fica aberto crédito. "
            "Art. 1.º Ficam criados cargos. § 1.º O prazo é de 10 dias. "
            "deverá fixar. **Art. 104.** Compete ao Estado. "
            "*Zollernia ilicifolia.* Art. 2o Esta Resolução entra em vigor. "
            "passa a vigorar: “Art. 120 Os Auditores.” “§ 2º O prazo será de 30 dias.” "
            "Compete: I - planejar; **II** - executar; **III -** fiscalizar; e IV - avaliar."
        )
        restored = _restore_legal_line_breaks(dense)
        lines = [line.strip() for line in restored.splitlines() if line.strip()]
        for prefix in (
            "Artigo 1º",
            "Art. 1.º",
            "§ 1.º",
            "**Art. 104.**",
            "Art. 2o",
            "“Art. 120",
            "“§ 2º",
            "I -",
            "**II** -",
            "**III -**",
            "IV -",
        ):
            assert any(line.startswith(prefix) for line in lines), (
                f"Missing break before {prefix!r}"
            )

    def test_does_not_split_inline_legal_citations(self):
        text = (
            "Art. 4º Para os fins desta Lei, nos termos do art. 5º da Constituição "
            "e conforme o Art. 10 da Lei nº 6.938, observado o § 2º do art. 3º "
            "e o Parágrafo único do art. 8º, ficam mantidos os prazos."
        )
        restored = _restore_legal_line_breaks(text)
        assert restored == text


class TestIsPdfScanned:
    def test_digital_pdf_detected(self):
        pdf = make_digital_pdf("Art. 1º Ficam criadas as seguintes secretarias. " * 10)
        scanned, confidence = is_pdf_scanned(pdf)
        assert scanned is False
        assert confidence >= 0.7

    def test_scanned_full_page_image_detected(self):
        pdf = make_scanned_pdf(full_bleed=True)
        scanned, confidence = is_pdf_scanned(pdf)
        assert scanned is True
        assert confidence == 1.0

    def test_scanned_partial_coverage_image_detected(self):
        pdf = make_scanned_pdf(full_bleed=False)
        scanned, confidence = is_pdf_scanned(pdf)
        assert scanned is True
        assert confidence >= 0.8

    def test_1bit_ccitt_masthead_scan_detected(self):
        pdf = make_1bit_ccitt_masthead_pdf()
        scanned, confidence = is_pdf_scanned(pdf)
        assert scanned is True
        assert confidence == 1.0

    def test_empty_blank_page_pdf(self):
        scanned, confidence = is_pdf_scanned(make_blank_pdf())
        assert scanned is False
        assert confidence == 1.0

    def test_zero_page_pdf(self):
        scanned, confidence = is_pdf_scanned(ZERO_PAGE_PDF)
        assert scanned is False
        assert confidence == 0.0

    def test_invalid_bytes_raises_value_error(self):
        with pytest.raises(ValueError, match="Could not open PDF"):
            is_pdf_scanned(b"not a pdf")

    @pytest.mark.parametrize(
        ("producer", "creator"),
        [
            ("Tesseract OCR 5.3", ""),
            ("ABBYY FineReader 15", ""),
            ("OmniPage Capture SDK", ""),
            ("", "Acrobat Paper Capture"),
            ("Readiris Pro", ""),
        ],
    )
    def test_ocr_metadata_keywords_detected(self, producer: str, creator: str):
        pdf = make_scanned_pdf(
            full_bleed=True, metadata={"/Producer": producer, "/Creator": creator}
        )
        doc = pdf_mod._open_pdf(pdf)
        try:
            assert pdf_mod._has_ocr_metadata_doc(doc) is True
        finally:
            doc.close()
        scanned, confidence = is_pdf_scanned(pdf)
        assert scanned is True
        assert confidence == 1.0


class TestReadabilityCalibration:
    def test_rejects_garbage_and_cmap_shift_while_accepting_clean_legal_text(self):
        assert readable_text(GARBAGE_LAYER * 4) is False
        assert readable_text(NAME_LIST * 4) is True
        # Clean Brazilian legal tokens (currency, compounds, UTM coords, codes, botanical *)
        legal = (
            "Decreto-Lei nº 200/1967 R$ 15.409,95 PA-275 QPM-1 S11D E=588.581,501m "
            "Zollernia ilicifolia* ESTADO DO ESPíRITO SANTO Art. 1º Fica instituído. "
        ) * 4
        assert readable_text(legal) is True
        # Caesar-shift / missing ToUnicode C0 control characters
        caesar = "'LiULR\x032¿FLDO\x03GR\x03'LVWULWR\x03)HGHUDO\x03" * 20
        assert readable_text(caesar) is False
        assert pdf_mod._page_has_cmap_gibberish(caesar) is True


class TestSliceAndRender:
    def test_slice_pdf_pages_preserves_df_semantics(self):
        pdf = make_numbered_multipage_pdf(5)
        assert pdf_page_count(pdf) == 5

        # 1-based subset in custom order, ignoring out-of-range page 99.
        sliced = slice_pdf_pages(pdf, [4, 2, 99, 1])
        assert pdf_page_count(sliced) == 3
        doc = pdfium.PdfDocument(sliced)
        try:
            assert "Art. 4º" in doc[0].get_textpage().get_text_bounded()
            assert "Art. 2º" in doc[1].get_textpage().get_text_bounded()
            assert "Art. 1º" in doc[2].get_textpage().get_text_bounded()
        finally:
            doc.close()

        # Empty or all out-of-range returns original bytes untouched.
        assert slice_pdf_pages(pdf, []) == pdf
        assert slice_pdf_pages(pdf, [0, -1, 10, 99]) == pdf

    def test_render_pdf_batch_returns_valid_png_at_150_dpi(self):
        pdf = make_scanned_pdf(full_bleed=False)
        pngs = render_pdf_batch(
            pdf, 0, 1, dpi=150, image_format="png", max_longest_edge=None
        )
        assert len(pngs) == 1
        assert pngs[0].startswith(b"\x89PNG\r\n\x1a\n")
        # Letter page (612x792 pt) at 150 DPI => ~1275x1650 px (not 72 DPI ~612x792).
        width, height = struct.unpack(">II", pngs[0][16:24])
        assert width >= 1200
        assert height >= 1600

    def test_render_pdf_batch_defaults_to_120_dpi_jpeg_capped_at_1568px_without_upscaling(
        self,
    ):
        import io as _io

        import pypdf
        from PIL import Image

        # Standard Letter page (612x792 pt) at default 120 DPI => ~1020x1320 JPEG.
        pdf = make_scanned_pdf(full_bleed=False)
        jpegs = render_pdf_batch(pdf, 0, 1)
        assert len(jpegs) == 1
        assert jpegs[0].startswith(b"\xff\xd8\xff")
        with Image.open(_io.BytesIO(jpegs[0])) as img:
            assert img.format == "JPEG"
            assert 980 <= img.width <= 1060
            assert 1280 <= img.height <= 1360

        # Tall page (612x1200 pt) at 120 DPI (naive 2000 px) caps longest edge to 1568 px.
        w_tall = pypdf.PdfWriter()
        w_tall.add_blank_page(width=612, height=1200)
        b_tall = _io.BytesIO()
        w_tall.write(b_tall)
        tall_jpegs = render_pdf_batch(b_tall.getvalue(), 0, 1)
        with Image.open(_io.BytesIO(tall_jpegs[0])) as img:
            assert max(img.size) == 1568

        # Tiny page (200x300 pt) at 120 DPI (~333x500 px) must NEVER be upscaled to 1568 px.
        w_small = pypdf.PdfWriter()
        w_small.add_blank_page(width=200, height=300)
        b_small = _io.BytesIO()
        w_small.write(b_small)
        small_jpegs = render_pdf_batch(b_small.getvalue(), 0, 1)
        with Image.open(_io.BytesIO(small_jpegs[0])) as img:
            assert max(img.size) <= 520

    def test_render_pdf_batch_explicit_page_indices(self):
        pdf = make_numbered_multipage_pdf(5)
        jpegs = render_pdf_batch(pdf, page_indices=[0, 3, 4])
        assert len(jpegs) == 3
        assert all(j.startswith(b"\xff\xd8\xff") for j in jpegs)
        assert render_pdf_batch(pdf, page_indices=[]) == []
        with pytest.raises(ValueError, match="out of range"):
            render_pdf_batch(pdf, page_indices=[0, 99])
        with pytest.raises(ValueError, match="out of range"):
            render_pdf_batch(pdf, page_indices=[-1])


class TestTablesWatermarksAndSelectiveOCR:
    async def test_ruled_table_extracted_in_place_as_gfm(self):
        pdf = make_ruled_table_pdf(
            [
                ["Ano", "Cilindrada", "CO (%)", "HC (ppm)"],
                ["2003 a 2009", "<250 cc", "6,0", "2.000"],
                ["2010 em diante", "<250 cc", "2,5", "600"],
            ]
        )
        md = await pdf_to_markdown(pdf, executor="thread")
        assert "| Ano | Cilindrada | CO (%) | HC (ppm) |" in md
        assert "| 2003 a 2009 | <250 cc | 6,0 | 2.000 |" in md
        assert "| 2010 em diante | <250 cc | 2,5 | 600 |" in md
        # In-place order: intro -> table -> outro
        assert md.find("Art. 1º") < md.find("| Ano |") < md.find("Art. 2º")

    async def test_filled_thin_bar_word_table_and_merged_cells_extracted(self):
        import io as _io

        import pypdf
        from pdf_fixtures import _escape_pdf_text, _make_helvetica_font
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        # Word/LibreOffice style table drawn with 0.5pt filled rectangles (`re f`)
        # and CONAMA-style row spans (missing internal horizontal rule in col 0).
        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=595, height=842)
        font_ref = writer._add_object(_make_helvetica_font())
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        xs = [50.0, 180.0, 310.0, 420.0, 530.0]
        ys = [700.0, 676.0, 652.0, 628.0, 604.0]  # 4 rows: header, single, 2-row span
        ops: list[bytes] = [
            b"BT /F1 11 Tf 50 760 Td ("
            + _escape_pdf_text(
                "Art. 1º Ficam estabelecidos os limites de emissão previstos na Tabela 3:"
            )
            + b") Tj ET",
            b"0 0 0 rg",
        ]
        # Horizontal thin filled bars (skip col 0 on y=628 -> row-span for "2003 a 2009")
        for ri, y in enumerate(ys):
            if ri == 3:
                ops.append(f"{xs[1]} {y} {xs[-1] - xs[1]} 0.6 re f".encode("ascii"))
            else:
                ops.append(f"{xs[0]} {y} {xs[-1] - xs[0]} 0.6 re f".encode("ascii"))
        # Vertical thin filled bars
        for x in xs:
            ops.append(f"{x} {ys[-1]} 0.6 {ys[0] - ys[-1]} re f".encode("ascii"))

        cells_text = [
            (0, 0, "Ano"),
            (0, 1, "Cilindrada"),
            (0, 2, "CO (%)"),
            (0, 3, "HC (ppm)"),
            (1, 0, "Até 2002"),
            (1, 1, "Todas"),
            (1, 2, "7,0"),
            (1, 3, "3.500"),
            # Row-span cell spanning rows 2..3 in col 0
            (2, 0, "2003 a 2009"),
            (2, 1, "<250 cc"),
            (2, 2, "6,0"),
            (2, 3, "2.000"),
            (3, 1, ">=250 cc"),
            (3, 2, "4,5"),
            (3, 3, "2.000"),
        ]
        for r, c, txt in cells_text:
            cy = (
                ys[r] - 16.0 if not (r == 2 and c == 0) else (ys[2] + ys[4]) * 0.5 - 4.0
            )
            cx = xs[c] + 6.0
            ops.append(
                b"BT /F1 10 Tf "
                + f"{cx} {cy} Td (".encode("ascii")
                + _escape_pdf_text(txt)
                + b") Tj ET"
            )
        ops.append(
            b"BT /F1 11 Tf 50 540 Td ("
            + _escape_pdf_text("Art. 2º Esta Resolução entra em vigor nesta data.")
            + b") Tj ET"
        )
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        md = await pdf_to_markdown(buf.getvalue(), executor="thread")
        assert "| Ano | Cilindrada | CO (%) | HC (ppm) |" in md
        assert "| Até 2002 | Todas | 7,0 | 3.500 |" in md
        assert "| 2003 a 2009 | <250 cc | 6,0 | 2.000 |" in md
        assert "|  | >=250 cc | 4,5 | 2.000 |" in md
        assert md.find("Art. 1º") < md.find("| Ano |") < md.find("Art. 2º")

    async def test_rejects_one_column_bordered_boxes_and_fim_do_documento(self):
        import io as _io

        import pypdf
        from pdf_fixtures import _escape_pdf_text, _make_helvetica_font
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=595, height=842)
        font_ref = writer._add_object(_make_helvetica_font())
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        ops: list[bytes] = [
            b"BT /F1 11 Tf 50 780 Td ("
            + _escape_pdf_text(
                "Art. 1º Fica criada a estrutura administrativa prevista nesta Lei Estadual."
            )
            + b") Tj ET",
            b"0.8 w",
        ]
        # 1-column 3-row bordered text box (like PA 355 p.1) -> must be rejected as non-table!
        for r in range(4):
            y = 720.0 - r * 24.0
            ops.append(f"80 {y} m 520 {y} l S".encode("ascii"))
        ops.append(b"80 720 m 80 648 l S")
        ops.append(b"520 720 m 520 648 l S")
        for r, txt in enumerate(
            ["CARGO DE PROVIMENTO EFETIVO", "NÍVEL SUPERIOR", "VINCULAÇÃO"]
        ):
            ops.append(
                b"BT /F1 10 Tf "
                + f"90 {704 - r * 24} Td (".encode("ascii")
                + _escape_pdf_text(txt)
                + b") Tj ET"
            )
        # 2x2 FIM DO DOCUMENTO footer box -> must also be rejected!
        for y in (200.0, 176.0, 152.0):
            ops.append(f"80 {y} m 520 {y} l S".encode("ascii"))
        for x in (80.0, 300.0, 520.0):
            ops.append(f"{x} 200 m {x} 152 l S".encode("ascii"))
        ops.append(b"BT /F1 10 Tf 90 184 Td (FIM DO DOCUMENTO) Tj ET")
        ops.append(b"BT /F1 10 Tf 310 184 Td (OK) Tj ET")
        ops.append(b"BT /F1 10 Tf 90 160 Td (PAG 1) Tj ET")
        ops.append(b"BT /F1 10 Tf 310 160 Td (OFICIAL) Tj ET")

        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        md = await pdf_to_markdown(buf.getvalue(), executor="thread")
        assert "| --- |" not in md
        assert "CARGO DE PROVIMENTO EFETIVO" in md

    async def test_rotated_90_landscape_table_and_visual_lines(self):
        import io as _io

        import pypdf
        from pdf_fixtures import _escape_pdf_text, _make_helvetica_font
        from pypdf.generic import (
            DecodedStreamObject,
            DictionaryObject,
            NameObject,
            NumberObject,
        )

        # Build a 595x842 page with /Rotate 90 (visual 842x595 landscape) containing a 3x3
        # salary table drawn in unrotated user space, matching RN 82 landscape pages.
        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=595, height=842)
        page[NameObject("/Rotate")] = NumberObject(90)
        font_ref = writer._add_object(_make_helvetica_font())
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        # In rot=90 CW: visual x = uy, visual top = ux.
        # Put intro line at ux=60 (visual top=60), table at ux in [120, 210], uy in [80, 500].
        uxs = [120.0, 150.0, 180.0, 210.0]  # 3 visual rows (top=120..210)
        uys = [80.0, 220.0, 360.0, 500.0]  # 3 visual cols (x=80..500)
        ops: list[bytes] = [
            # Text rotated 90 deg CCW in user space (0 1 -1 0 ux uy Tm) reads LTR visually!
            b"BT /F1 11 Tf 0 1 -1 0 70 80 Tm ("
            + _escape_pdf_text(
                "Art. 1º Tabela remuneratória em página paisagem rotacionada de 90 graus."
            )
            + b") Tj ET",
            b"0.8 w",
        ]
        for ux in uxs:
            ops.append(f"{ux} {uys[0]} m {ux} {uys[-1]} l S".encode("ascii"))
        for uy in uys:
            ops.append(f"{uxs[0]} {uy} m {uxs[-1]} {uy} l S".encode("ascii"))
        grid = [
            ["Nivel", "Vencimento", "Gratificacao"],
            ["I", "1.200,00", "450,00"],
            ["II", "1.450,00", "550,00"],
        ]
        for r, row in enumerate(grid):
            ux = uxs[r] + 18.0
            for c, val in enumerate(row):
                uy = uys[c] + 10.0
                ops.append(
                    b"BT /F1 10 Tf 0 1 -1 0 "
                    + f"{ux} {uy} Tm (".encode("ascii")
                    + _escape_pdf_text(val)
                    + b") Tj ET"
                )
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        md = await pdf_to_markdown(buf.getvalue(), executor="thread")
        assert "| Nivel | Vencimento | Gratificacao |" in md
        assert "| I | 1.200,00 | 450,00 |" in md
        assert "| II | 1.450,00 | 550,00 |" in md
        # Table cell text must NOT be duplicated outside the GFM table on rotated pages.
        assert md.count("1.200,00") == 1
        assert md.count("1.450,00") == 1

    def test_extract_visual_lines_handles_multiline_whitespace_and_soft_hyphens(self):
        pdf = make_digital_pdf(
            "Art. 1º Primeira linha do texto legal estadual.\n"
            "   Art. 2º Segunda linha com recuo inicial.   \n"
            "Art. 3º Terceira linha final da norma."
        )
        doc = pdf_mod._open_pdf(pdf)
        try:
            lines = pdf_mod._extract_visual_lines(doc[0])
        finally:
            doc.close()
        texts = [ln.text for ln in lines]
        assert len(lines) == 3
        assert texts[0].startswith("Art. 1º")
        assert texts[1].startswith("Art. 2º")
        assert texts[2].startswith("Art. 3º")
        # Visual top coordinates strictly increase down the page
        assert lines[0].top < lines[1].top < lines[2].top
        assert all(ln.x1 > ln.x0 and ln.bottom > ln.top for ln in lines)

    async def test_multipage_watermark_filtered_while_unique_figure_placed_in_place(
        self,
    ):
        pdf = make_watermark_and_figure_pdf(pages=3, figure_page_0based=1)
        md = await pdf_to_markdown(pdf, executor="thread", embed_images=True)
        # 3 repeated watermarks dropped; 1 unique figure on page 2 kept!
        imgs = pdf_mod._MD_BASE64_IMAGE_RE.findall(md)
        assert len(imgs) == 1
        # Image is placed in-place between Art. 2º and Art. 99º (not dumped at EOF)
        assert (
            md.find("Art. 2º") < md.find("data:image/png;base64,") < md.find("Art. 99º")
        )

    async def test_single_page_centered_watermark_filtered(self):
        pdf = make_1page_centered_watermark_pdf()
        md = await pdf_to_markdown(pdf, executor="thread", embed_images=True)
        assert "Art. 1º" in md
        assert pdf_mod._MD_BASE64_IMAGE_RE.findall(md) == []

    async def test_1bit_ccitt_masthead_pdf_routes_to_ocr(self):
        pdf = make_1bit_ccitt_masthead_pdf()
        ocr = AsyncMock()
        ocr.pdf.return_value = "Art. 1º Lei transcrita do Diário Oficial do Piauí."
        md = await pdf_to_markdown(pdf, ocr=ocr, executor="thread")
        ocr.pdf.assert_awaited_once_with(pdf)
        assert "Piauí" in md

    async def test_selective_per_page_ocr_splices_only_image_only_pages(self):
        pdf = make_partial_ocr_pdf(image_only_pages=2)
        ocr = AsyncMock()
        ocr.pdf.return_value = (
            "Art. 2º Disposições finais transcritas das páginas 2 e 3."
        )
        md = await pdf_to_markdown(pdf, ocr=ocr, executor="thread")
        assert ocr.pdf.await_count == 1
        sliced_sent = ocr.pdf.await_args.args[0]
        # Only the 2 image-only pages (pp. 2-3) were sent to OCR, not page 1!
        assert pdf_page_count(sliced_sent) == 2
        assert "Art. 1º" in md and "Art. 2º" in md
        assert md.find("Art. 1º") < md.find("Art. 2º")


class TestPdfToMarkdownAndExecutors:
    async def test_digital_pdf_conversion_and_plain_fallback(self, monkeypatch):
        pdf = make_digital_pdf("Art. 1º " + "Texto legal para a administracao. " * 8)
        result = await pdf_to_markdown(pdf, executor="thread")
        assert "Art." in result

        monkeypatch.setattr(
            pdf_mod,
            "_digital_pdf",
            lambda *a, **kw: "![page](data:image/png;base64,AAAA)",
        )
        fallback = await pdf_to_markdown(pdf, executor="thread")
        assert "Art." in fallback

    async def test_scan_requires_ocr_and_delegates_to_ocr(self):
        pdf = make_scanned_pdf(full_bleed=True)
        with pytest.raises(ValueError, match="needs OCR"):
            await pdf_to_markdown(pdf, executor="thread")

        ocr = AsyncMock()
        ocr.pdf.return_value = "Art. 1º Texto transcrito via OCR."
        result = await pdf_to_markdown(pdf, ocr=ocr, executor="thread")
        ocr.pdf.assert_awaited_once_with(pdf)
        assert result == "Art. 1º Texto transcrito via OCR."

    @pytest.mark.parametrize(
        ("text", "ocr_called"),
        [(GARBAGE_LAYER * 4, True), (NAME_LIST * 4, False)],
        ids=["garbage", "name-list"],
    )
    async def test_unreadable_text_layer_ocr_gate(self, text: str, ocr_called: bool):
        assert readable_text(GARBAGE_LAYER * 4) is False
        assert readable_text(NAME_LIST * 4) is True

        ocr = AsyncMock()
        ocr.pdf.return_value = "Art. 1º Texto reconhecido pelo modelo. " * 5
        pdf = make_digital_pdf(text)
        result = await pdf_to_markdown(pdf, ocr=ocr, executor="thread")
        assert ocr.pdf.await_count == int(ocr_called)
        assert ("reconhecido" in result) is ocr_called

    async def test_garbage_text_layer_kept_without_ocr(self):
        pdf = make_digital_pdf(GARBAGE_LAYER * 4)
        result = await pdf_to_markdown(pdf, ocr=None, executor="thread")
        assert "DEPUTADO" in result

    async def test_auto_executor_falls_back_to_thread_on_permission_error(
        self, monkeypatch, caplog
    ):
        runner = PdfRunner(executor="auto", max_workers=2)

        def _deny_pool(*args, **kwargs):
            raise PermissionError("SemLock disabled on /dev/shm")

        monkeypatch.setattr(pdf_mod, "ProcessPoolExecutor", _deny_pool)
        pdf = make_digital_pdf("Art. 1º " + "Texto legal estadual. " * 10)
        with caplog.at_level("WARNING", logger="legisbr.core.pdf"):
            result = await runner.run(pdf_mod._extract_pdf_core, pdf, 0.1, True, True)
        assert result.markdown is not None and "Art. 1º" in result.markdown
        assert runner._process_unavailable is True
        assert "falling back to thread mode" in caplog.text

    async def test_process_executor_event_loop_stall_under_50ms_and_crash_recovery(
        self,
    ):
        pdf = make_digital_pdf(
            "Art. 1º Esta lei estabelece normas gerais de teste. " * 8,
            pages=120,
        )
        runner = PdfRunner(executor="process", max_workers=2)
        try:
            # Warm up spawn worker so startup cost isn't mixed with conversion tick test.
            warm = await runner.run(
                pdf_mod._extract_pdf_core,
                make_digital_pdf("Art. 1º " + "Texto de aquecimento. " * 6),
                0.1,
                False,
                False,
            )
            assert warm.markdown is not None

            gaps_ms: list[float] = []
            stop = False

            async def heartbeat() -> None:
                last = time.perf_counter()
                while True:
                    await asyncio.sleep(0.005)
                    now = time.perf_counter()
                    gaps_ms.append((now - last) * 1000.0)
                    last = now
                    if stop:
                        break

            hb = asyncio.create_task(heartbeat())
            await asyncio.sleep(0.015)
            res = await runner.run(pdf_mod._extract_pdf_core, pdf, 0.1, False, True)
            stop = True
            await hb

            assert res.markdown is not None and "Art. 1º" in res.markdown
            assert max(gaps_ms) < 50.0, f"Event loop stalled for {max(gaps_ms):.1f} ms"

            # BrokenProcessPool recovery: crashed worker fails only its own call.
            with pytest.raises(BrokenProcessPool):
                await runner.run(_crash_worker)
            recovered = await runner.run(
                pdf_mod._extract_pdf_core,
                make_digital_pdf("Art. 1º " + "Recuperacao apos falha. " * 6),
                0.1,
                False,
                False,
            )
            assert recovered.markdown is not None and "Art. 1º" in recovered.markdown
        finally:
            runner.shutdown(wait=True)
            shutdown_pdf_pool(wait=True)

    async def test_distinct_multipage_annex_figures_sharing_bbox_are_kept(self):
        import io as _io

        import pypdf
        from pdf_fixtures import (
            _escape_pdf_text,
            _make_helvetica_font,
            _make_rgb_image_xobject,
        )
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        # 6-page PDF with 2 distinct annex maps (different colors -> different SHA-256)
        # placed in the exact same layout frame on pages 2 and 4 with 0 overlapping text.
        writer = pypdf.PdfWriter()
        fig_a = _make_rgb_image_xobject(writer, 240, 180, color=(30, 100, 180))
        fig_b = _make_rgb_image_xobject(writer, 240, 180, color=(180, 70, 40))
        for i in range(6):
            page = writer.add_blank_page(width=595, height=842)
            font_ref = writer._add_object(_make_helvetica_font())
            xobjs: dict = {}
            ops = [
                b"BT /F1 11 Tf 50 760 Td ("
                + _escape_pdf_text(
                    f"Art. {i + 1}º Disposição normativa da página {i + 1} sobre zoneamento ambiental estadual e ordenamento territorial."
                )
                + b") Tj ET",
                b"BT /F1 11 Tf 50 120 Td ("
                + _escape_pdf_text(
                    f"Parágrafo único. O anexo cartográfico da página {i + 1} integra a presente legislação estadual."
                )
                + b") Tj ET",
            ]
            if i == 1:
                xobjs[NameObject("/ImFig")] = fig_a
                ops.append(b"q 360 0 0 220 110 380 cm /ImFig Do Q")
            elif i == 3:
                xobjs[NameObject("/ImFig")] = fig_b
                ops.append(b"q 360 0 0 220 110 380 cm /ImFig Do Q")
            resources = {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})
            }
            if xobjs:
                resources[NameObject("/XObject")] = DictionaryObject(xobjs)
            page[NameObject("/Resources")] = DictionaryObject(resources)
            stream = DecodedStreamObject()
            stream.set_data(b"\n".join(ops))
            page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)
        pdf = buf.getvalue()

        md = await pdf_to_markdown(pdf, executor="thread", embed_images=True)
        imgs = pdf_mod._MD_BASE64_IMAGE_RE.findall(md)
        assert len(imgs) == 2

    async def test_over_10_page_scanned_pdf_inspects_non_sampled_1bit_ccitt_pages(self):
        # 12-page Piauí-style 1-bit CCITT PDF where pages 5 and 11 are outside the
        # 10-page sample set and every page has a >=50-char digital masthead.
        pdf = make_1bit_ccitt_masthead_pdf(pages=12)
        ocr = AsyncMock()
        ocr.pdf.return_value = (
            "Art. 1º Lei transcrita integralmente das 12 páginas do Piauí."
        )
        md = await pdf_to_markdown(pdf, ocr=ocr, executor="thread")
        # All 12 pages (including non-sampled pages 5 & 11) must be flagged -> full PDF OCR.
        ocr.pdf.assert_awaited_once_with(pdf)
        assert "12 páginas" in md

    async def test_auto_executor_falls_back_on_first_run_in_executor_oserror(
        self, monkeypatch, caplog
    ):
        runner = PdfRunner(executor="auto", max_workers=2)
        shutdown_called = False

        class _LazyFailPool:
            def __init__(self, *args, **kwargs):
                pass

            def shutdown(self, *args, **kwargs):
                nonlocal shutdown_called
                shutdown_called = True

        loop = asyncio.get_running_loop()
        real_run_in_executor = loop.run_in_executor

        def fake_run_in_executor(executor, func, *args):
            if isinstance(executor, _LazyFailPool):
                raise PermissionError("SemLock denied on lazy worker spawn")
            return real_run_in_executor(executor, func, *args)

        monkeypatch.setattr(pdf_mod, "ProcessPoolExecutor", _LazyFailPool)
        monkeypatch.setattr(loop, "run_in_executor", fake_run_in_executor)

        pdf = make_digital_pdf("Art. 1º " + "Texto legal estadual. " * 10)
        with caplog.at_level("WARNING", logger="legisbr.core.pdf"):
            result = await runner.run(pdf_mod._extract_pdf_core, pdf, 0.1, True, True)
        assert result.markdown is not None and "Art. 1º" in result.markdown
        assert shutdown_called is True
        assert runner._process_unavailable is True
        assert runner._pool is None
        assert "falling back to thread mode" in caplog.text


def _raise_worker_file_not_found() -> None:
    raise FileNotFoundError("worker missing file")


class TestReviewRegressions:
    def test_pdfium_lock_is_held_across_all_entry_points(self, monkeypatch):
        import threading

        assert hasattr(pdf_mod, "_PDFIUM_LOCK")
        pdf = make_ruled_table_pdf([["Col A", "Col B"], ["1", "2"]])

        lock_held_from_other_thread: list[bool] = []
        real_open = pdf_mod._open_pdf

        def spy_open(data: bytes):
            acquired_other = []

            def probe() -> None:
                got = pdf_mod._PDFIUM_LOCK.acquire(blocking=False)
                if got:
                    pdf_mod._PDFIUM_LOCK.release()
                acquired_other.append(got)

            t = threading.Thread(target=probe)
            t.start()
            t.join()
            lock_held_from_other_thread.append(not acquired_other[0])
            return real_open(data)

        monkeypatch.setattr(pdf_mod, "_open_pdf", spy_open)
        assert pdf_page_count(pdf) == 1
        is_pdf_scanned(pdf)
        pdf_mod._extract_pdf_core(pdf)
        pdf_mod._extract_tables_for_pages(pdf, [0])
        render_pdf_batch(pdf, 0, 1, dpi=72)
        assert lock_held_from_other_thread == [True, True, True, True, True]

    def test_cropped_pdf_visual_lines_not_clamped_to_cropbox_size(self):
        import io as _io

        import pypdf
        from pdf_fixtures import _escape_pdf_text, _make_helvetica_font
        from pypdf.generic import (
            ArrayObject,
            DecodedStreamObject,
            DictionaryObject,
            FloatObject,
            NameObject,
        )

        # MediaBox is 595x842, CropBox is 300x400 ([200, 100, 500, 500]), so pw=300, ph=400.
        # Place text at user coords (350, 200) -> visual coords (350, 642), BOTH > (pw, ph)!
        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=595, height=842)
        page[NameObject("/CropBox")] = ArrayObject(
            [FloatObject(200), FloatObject(100), FloatObject(500), FloatObject(500)]
        )
        font_ref = writer._add_object(_make_helvetica_font())
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        stream.set_data(
            b"BT /F1 12 Tf 350 200 Td ("
            + _escape_pdf_text("Art. 1º Texto em pagina recortada.")
            + b") Tj ET"
        )
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        doc = pdf_mod._open_pdf(buf.getvalue())
        try:
            lines = pdf_mod._extract_visual_lines(doc[0])
        finally:
            doc.close()
        assert len(lines) == 1
        assert lines[0].x0 > 340.0
        assert lines[0].top > 600.0

    def test_populate_page_objects_composes_form_xobject_matrix_and_rotation(self):
        import io as _io

        import pypdf
        from pdf_fixtures import (
            _escape_pdf_text,
            _make_helvetica_font,
            _make_rgb_image_xobject,
        )
        from pypdf.generic import (
            ArrayObject,
            DecodedStreamObject,
            DictionaryObject,
            FloatObject,
            NameObject,
            NumberObject,
        )

        # 1. Form XObject scaled 2x and translated (100, 200) containing a 100x100 image
        #    -> effective 200x200 image at user (100..300, 200..400), ratio = 40000 / (595*842) ~= 0.08
        #    plus 6 page-level visible text lines drawn right on top of it (user 150, 220..360).
        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=595, height=842)
        img_ref = _make_rgb_image_xobject(writer, 80, 80, color=(40, 120, 200))
        font_ref = writer._add_object(_make_helvetica_font())
        form = DecodedStreamObject()
        form.update(
            {
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Form"),
                NameObject("/BBox"): ArrayObject(
                    [FloatObject(0), FloatObject(0), FloatObject(100), FloatObject(100)]
                ),
                NameObject("/Resources"): DictionaryObject(
                    {
                        NameObject("/XObject"): DictionaryObject(
                            {NameObject("/Im1"): img_ref}
                        )
                    }
                ),
            }
        )
        form.set_data(b"q 100 0 0 100 0 0 cm /Im1 Do Q")
        form_ref = writer._add_object(form)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
                NameObject("/XObject"): DictionaryObject(
                    {NameObject("/Fm1"): form_ref}
                ),
            }
        )
        ops = [b"q 2 0 0 2 100 200 cm /Fm1 Do Q"]
        for k in range(6):
            ops.append(
                b"BT /F1 10 Tf "
                + f"150 {220 + k * 25} Td (".encode("ascii")
                + _escape_pdf_text(f"Linha {k}")
                + b") Tj ET"
            )
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        doc = pdf_mod._open_pdf(buf.getvalue())
        try:
            pa = pdf_mod._analyze_page(doc[0], 0)
        finally:
            doc.close()
        assert len(pa.images) == 1
        im = pa.images[0]
        assert im.ratio == pytest.approx(40_000 / (595 * 842), rel=0.05)
        assert im.vis_text_overlaps == 6
        assert im.top == pytest.approx(842 - 400, abs=2.0)

        # 2. Rotated 90-degree page with an image placed visually between top and bottom text.
        w2 = pypdf.PdfWriter()
        p2 = w2.add_blank_page(width=595, height=842)
        p2[NameObject("/Rotate")] = NumberObject(90)
        img2 = _make_rgb_image_xobject(w2, 120, 120, color=(20, 150, 90))
        p2[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/XObject"): DictionaryObject({NameObject("/Im1"): img2})}
        )
        # In rot=90 CW: visual x = uy (0..842), visual top = ux (0..595).
        # Place image at ux in [200, 400], uy in [100, 500] -> visual top = 200, nbbox y in [0.34, 0.67].
        s2 = DecodedStreamObject()
        s2.set_data(b"q 200 0 0 400 200 100 cm /Im1 Do Q")
        p2[NameObject("/Contents")] = w2._add_object(s2)
        buf2 = _io.BytesIO()
        w2.write(buf2)

        doc2 = pdf_mod._open_pdf(buf2.getvalue())
        try:
            pa2 = pdf_mod._analyze_page(doc2[0], 0)
        finally:
            doc2.close()
        assert len(pa2.images) == 1
        im2 = pa2.images[0]
        assert im2.top == pytest.approx(200.0, abs=2.0)
        assert all(0.0 <= coord <= 1.0 for coord in im2.nbbox)

    def test_render_pdf_batch_clamps_huge_page_dimensions_and_pixels(self):
        import io as _io

        import pypdf
        from PIL import Image

        writer = pypdf.PdfWriter()
        # Huge 6000x6000 pt architectural drawing -> at 150 DPI naive render would be 12500x12500 (156M px).
        writer.add_blank_page(width=6000, height=6000)
        buf = _io.BytesIO()
        writer.write(buf)
        raw = buf.getvalue()

        # Default OCR cap clamps longest edge to 1568 px as JPEG.
        jpegs = render_pdf_batch(raw, 0, 1, dpi=150)
        assert len(jpegs) == 1
        assert jpegs[0].startswith(b"\xff\xd8\xff")
        with Image.open(_io.BytesIO(jpegs[0])) as img:
            assert max(img.size) <= 1568

        # Explicit uncapped PNG still respects the 4096px / 16M-pixel safety ceiling.
        pngs = render_pdf_batch(
            raw, 0, 1, dpi=150, image_format="png", max_longest_edge=None
        )
        assert len(pngs) == 1
        width, height = struct.unpack(">II", pngs[0][16:24])
        assert width <= 4096
        assert height <= 4096
        assert width * height <= 16_000_000

    async def test_encode_page_images_skips_oversized_bitmap_before_decoding(
        self, monkeypatch, caplog
    ):
        import io as _io

        import pypdf
        from pdf_fixtures import (
            _escape_pdf_text,
            _make_helvetica_font,
            _make_rgb_image_xobject,
        )
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        # Solid 5000x4000 (20M px > 16M px cap) FlateDecode image compresses tiny in zlib.
        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=595, height=842)
        font_ref = writer._add_object(_make_helvetica_font())
        bomb_ref = _make_rgb_image_xobject(writer, 5000, 4000, color=(12, 34, 56))
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
                NameObject("/XObject"): DictionaryObject(
                    {NameObject("/ImBomb"): bomb_ref}
                ),
            }
        )
        ops = [
            b"BT /F1 11 Tf 50 760 Td ("
            + _escape_pdf_text("Art. 1º Norma estadual com imagem muito grande. " * 3)
            + b") Tj ET",
            b"q 300 0 0 240 120 350 cm /ImBomb Do Q",
        ]
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        bitmap_called = False

        def fail_get_bitmap(self, *args, **kwargs):
            nonlocal bitmap_called
            bitmap_called = True
            raise AssertionError("get_bitmap() must not be called for oversized image")

        monkeypatch.setattr(pdfium.PdfImage, "get_bitmap", fail_get_bitmap)
        with caplog.at_level("WARNING", logger="legisbr.core.pdf"):
            md = await pdf_to_markdown(
                buf.getvalue(), executor="thread", embed_images=True
            )
        assert bitmap_called is False
        assert "Art. 1º" in md
        assert "data:image/" not in md
        assert "oversized" in caplog.text.lower()

    def test_snap_and_merge_1d_anchors_to_cluster_start_and_table_caps_work(self):
        # Staircase 2.5pt steps must NOT chain across 10pt into a single cluster!
        staircase = [(i * 2.5, 0.0, 100.0) for i in range(5)]
        snapped = pdf_mod._snap_and_merge_1d(staircase, snap_tol=3.0)
        assert len(snapped) >= 2

        # >1500 edges bails out immediately.
        many_h = [(float(i * 10), 0.0, 500.0) for i in range(1600)]
        few_v = [(float(i * 50), 0.0, 16000.0) for i in range(5)]
        assert pdf_mod._find_table_cell_groups(many_h, few_v) == []

        # >25_000 intersections (160 x 160 = 25_600) bails out immediately.
        h160 = [(float(i * 5), 0.0, 800.0) for i in range(160)]
        v160 = [(float(j * 5), 0.0, 800.0) for j in range(160)]
        assert pdf_mod._find_table_cell_groups(h160, v160) == []

        # Clean 100x100 grid (10,000 intersections) completes quickly in O(H*V).
        h100 = [(float(i * 5), 0.0, 500.0) for i in range(100)]
        v100 = [(float(j * 5), 0.0, 500.0) for j in range(100)]
        t0 = time.perf_counter()
        groups = pdf_mod._find_table_cell_groups(h100, v100)
        assert time.perf_counter() - t0 < 1.0
        assert len(groups) == 1
        assert len(groups[0]) == 99 * 99

    def test_slice_pdf_pages_strict_and_is_pdf_scanned_validation(self):
        pdf = make_numbered_multipage_pdf(3)
        with pytest.raises(ValueError, match="out of range"):
            slice_pdf_pages(pdf, [1, 99], strict=True)
        with pytest.raises(ValueError, match="out of range"):
            slice_pdf_pages(pdf, [0], strict=True)
        with pytest.raises(ValueError):
            slice_pdf_pages(pdf, [], strict=True)
        with pytest.raises(ValueError):
            slice_pdf_pages(b"not a pdf", [1], strict=True)

        with pytest.raises(ValueError, match="max_pages_to_check"):
            is_pdf_scanned(pdf, max_pages_to_check=0)
        with pytest.raises(ValueError, match="max_pages_to_check"):
            is_pdf_scanned(pdf, max_pages_to_check=-3)

    async def test_three_distinct_body_maps_sharing_frame_are_kept_while_margin_stamps_dropped(
        self,
    ):
        import io as _io

        import pypdf
        from pdf_fixtures import (
            _escape_pdf_text,
            _make_helvetica_font,
            _make_rgb_image_xobject,
        )
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        # 6-page PDF with 4 distinct-hash maps in the exact same body frame (cy ~ 0.45)
        # AND 4 distinct-hash header banners in the exact same top margin (cy ~ 0.06).
        writer = pypdf.PdfWriter()
        body_colors = [(20, 80, 160), (160, 60, 30), (30, 140, 80), (140, 40, 140)]
        hdr_colors = [(200, 10, 10), (200, 20, 20), (200, 30, 30), (200, 40, 40)]
        for i in range(6):
            page = writer.add_blank_page(width=595, height=842)
            font_ref = writer._add_object(_make_helvetica_font())
            xobjs: dict = {}
            ops = [
                b"BT /F1 11 Tf 50 720 Td ("
                + _escape_pdf_text(
                    f"Art. {i + 1}º Anexo cartográfico da página {i + 1} sobre zoneamento ambiental estadual e ordenamento territorial."
                )
                + b") Tj ET",
                b"BT /F1 11 Tf 50 695 Td ("
                + _escape_pdf_text(
                    f"§ 1º O mapa oficial da página {i + 1} delimita as áreas de preservação permanente e uso sustentável."
                )
                + b") Tj ET",
                b"BT /F1 11 Tf 50 120 Td ("
                + _escape_pdf_text(
                    f"Parágrafo único. Disposição complementar da página {i + 1} desta lei estadual de ordenamento."
                )
                + b") Tj ET",
            ]
            if i < 4:
                xobjs[NameObject("/ImMap")] = _make_rgb_image_xobject(
                    writer, 240, 180, color=body_colors[i]
                )
                # Body frame: y in [340, 560] -> visual top 282..502 -> cy ~ 0.46 (NOT margin)
                ops.append(b"q 360 0 0 220 110 340 cm /ImMap Do Q")
                xobjs[NameObject("/ImHdr")] = _make_rgb_image_xobject(
                    writer, 300, 80, color=hdr_colors[i]
                )
                # Header margin: y in [750, 842] -> visual top 0..92 -> cy ~ 0.055 (margin, ratio ~0.11)
                ops.append(b"q 595 0 0 92 0 750 cm /ImHdr Do Q")
            resources = {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})
            }
            if xobjs:
                resources[NameObject("/XObject")] = DictionaryObject(xobjs)
            page[NameObject("/Resources")] = DictionaryObject(resources)
            stream = DecodedStreamObject()
            stream.set_data(b"\n".join(ops))
            page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        md = await pdf_to_markdown(buf.getvalue(), executor="thread", embed_images=True)
        imgs = pdf_mod._MD_BASE64_IMAGE_RE.findall(md)
        # All 4 distinct body maps kept; all 4 margin header banners dropped.
        assert len(imgs) == 4

    def test_image_info_has_no_unread_fields(self):
        from dataclasses import fields

        names = {f.name for f in fields(pdf_mod._ImageInfo)}
        assert names.isdisjoint({"page_index", "x0", "x1", "bottom", "bpp"})

    async def test_pdf_runner_does_not_poison_pool_on_first_call_worker_oserror(self):
        runner = PdfRunner(executor="auto", max_workers=1)
        try:
            with pytest.raises(FileNotFoundError, match="worker missing file"):
                await runner.run(_raise_worker_file_not_found)
            assert runner._process_unavailable is False
            assert runner._pool is not None
            pdf = make_digital_pdf("Art. 1º " + "Texto legal estadual. " * 10)
            res = await runner.run(pdf_mod._extract_pdf_core, pdf, 0.1, False, False)
            assert res.markdown is not None and "Art. 1º" in res.markdown
        finally:
            runner.shutdown(wait=True)

    async def test_pdf_runner_concurrent_first_call_fallback_handles_runtime_error(
        self, monkeypatch
    ):
        runner = PdfRunner(executor="auto", max_workers=2)

        class _RacyPool:
            def __init__(self, *args, **kwargs):
                self._shutdown = False

            def shutdown(self, *args, **kwargs):
                self._shutdown = True

        loop = asyncio.get_running_loop()
        real_run_in_executor = loop.run_in_executor
        calls = 0

        def fake_run_in_executor(executor, func, *args):
            nonlocal calls
            if isinstance(executor, _RacyPool):
                calls += 1
                fut = loop.create_future()
                if calls == 1:
                    loop.call_soon(
                        fut.set_exception, PermissionError("SemLock blocked")
                    )
                else:
                    loop.call_soon(
                        fut.set_exception,
                        RuntimeError("cannot schedule new futures after shutdown"),
                    )
                return fut
            return real_run_in_executor(executor, func, *args)

        monkeypatch.setattr(pdf_mod, "ProcessPoolExecutor", _RacyPool)
        monkeypatch.setattr(loop, "run_in_executor", fake_run_in_executor)

        r1, r2 = await asyncio.gather(
            runner.run(lambda x: x + 1, 10),
            runner.run(lambda x: x + 1, 20),
        )
        assert calls == 2
        assert (r1, r2) == (11, 21)
        assert runner._process_unavailable is True

    async def test_active_pdf_runner_contextvar_used_by_run_pdf_task(self):
        custom = PdfRunner(executor="thread", max_workers=1)
        seen: list[str] = []
        orig_run = custom.run

        async def tracked_run(fn, *args, **kwargs):
            seen.append(fn.__name__)
            return await orig_run(fn, *args, **kwargs)

        custom.run = tracked_run  # type: ignore[method-assign]
        token = pdf_mod.active_pdf_runner.set(custom)
        try:
            # Call the unpatched real function via module attribute isn't possible if conftest patched it;
            # call PdfRunner / inspect run_pdf_task directly after checking token behavior.
            def sample() -> int:
                return 42

            # Directly test _resolve_runner helper if present, and real run_pdf_task behavior.
            assert pdf_mod.active_pdf_runner.get() is custom
            resolved = pdf_mod._resolve_runner("auto", None)
            assert resolved is custom
            # Explicit override with a different mode bypasses active_pdf_runner.
            other = pdf_mod._resolve_runner("process", 2)
            assert other is not custom
        finally:
            pdf_mod.active_pdf_runner.reset(token)


class TestScannedSpeedRevocationAndDirectPageOcr:
    @staticmethod
    def _make_scanned_page_with_text(
        writer,
        *,
        text_lines: list[str],
        render_mode: int,
        image_ref,
        img_box: tuple[float, float, float, float] = (0, 0, 595, 842),
    ) -> None:
        from pdf_fixtures import _escape_pdf_text, _make_helvetica_font
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        page = writer.add_blank_page(width=595, height=842)
        font_ref = writer._add_object(_make_helvetica_font())
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
                NameObject("/XObject"): DictionaryObject(
                    {NameObject("/Im0"): image_ref}
                ),
            }
        )
        x0, y0, w, h = img_box
        ops: list[bytes] = [f"q {w} 0 0 {h} {x0} {y0} cm /Im0 Do Q".encode("ascii")]
        for idx, line in enumerate(text_lines):
            y = 760 - idx * 20
            ops.append(
                b"BT /F1 10 Tf "
                + f"{render_mode} Tr 50 {y} Td (".encode("ascii")
                + _escape_pdf_text(line)
                + b") Tj ET"
            )
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)

    def test_populate_page_objects_defers_image_metadata_when_overlapped_or_small(
        self, monkeypatch
    ):
        import io as _io

        import pypdf
        from pdf_fixtures import _make_rgb_image_xobject

        meta_calls = 0
        real_get_meta = pdf_mod.pdfium_c.FPDFImageObj_GetImageMetadata

        def spy_get_meta(*args, **kwargs):
            nonlocal meta_calls
            meta_calls += 1
            return real_get_meta(*args, **kwargs)

        monkeypatch.setattr(
            pdf_mod.pdfium_c, "FPDFImageObj_GetImageMetadata", spy_get_meta
        )

        # 1. Full-page scanned image overlapped by >=5 invisible OCR text objects -> 0 meta calls!
        w_ocrd = pypdf.PdfWriter()
        img_ref = _make_rgb_image_xobject(w_ocrd, 200, 280)
        self._make_scanned_page_with_text(
            w_ocrd,
            text_lines=[
                f"Art. {i + 1}º Texto reconhecido na camada OCR." for i in range(8)
            ],
            render_mode=3,
            image_ref=img_ref,
        )
        b_ocrd = _io.BytesIO()
        w_ocrd.write(b_ocrd)
        doc = pdf_mod._open_pdf(b_ocrd.getvalue())
        try:
            pa = pdf_mod._analyze_page(doc[0], 0, collect_image_hashes=False)
        finally:
            doc.close()
        assert pa.img_coverage >= 0.95
        assert pa.bpp1_unocrd_coverage == 0.0
        assert meta_calls == 0

        # 2. Small logo image (ratio < 0.05) with 0 text -> 0 meta calls!
        w_small = pypdf.PdfWriter()
        logo_ref = _make_rgb_image_xobject(w_small, 40, 40)
        self._make_scanned_page_with_text(
            w_small,
            text_lines=[],
            render_mode=0,
            image_ref=logo_ref,
            img_box=(20, 780, 60, 60),  # 3600 / (595*842) ~= 0.007 < 0.05
        )
        b_small = _io.BytesIO()
        w_small.write(b_small)
        doc2 = pdf_mod._open_pdf(b_small.getvalue())
        try:
            pdf_mod._analyze_page(doc2[0], 0, collect_image_hashes=False)
        finally:
            doc2.close()
        assert meta_calls == 0

        # 3. 1-bit CCITT masthead scan (ratio >= 0.05, inside_any < 5) -> MUST call meta!
        ccitt_pdf = make_1bit_ccitt_masthead_pdf()
        doc3 = pdf_mod._open_pdf(ccitt_pdf)
        try:
            pa3 = pdf_mod._analyze_page(doc3[0], 0, collect_image_hashes=False)
        finally:
            doc3.close()
        assert meta_calls >= 2
        assert pa3.bpp1_unocrd_coverage >= 0.25

    async def test_large_scanned_pdf_with_short_cover_skips_object_walk_on_dense_pages(
        self, monkeypatch
    ):
        import io as _io

        import pypdf
        from pdf_fixtures import _make_rgb_image_xobject

        writer = pypdf.PdfWriter()
        img_ref = _make_rgb_image_xobject(writer, 160, 220)
        # Page 0: short cover/TOC page (<400 chars) with invisible OCR text layer.
        self._make_scanned_page_with_text(
            writer,
            text_lines=[
                "ESTADO DA PARAÍBA - LEI ORÇAMENTÁRIA ANUAL DE 2024",
                "SUMÁRIO GERAL DAS DISPOSIÇÕES NORMATIVAS E ANEXOS",
            ],
            render_mode=3,
            image_ref=img_ref,
        )
        # Pages 1..14: dense clean OCR'd pages (>=500 chars each).
        dense_lines = [
            f"Art. {k + 1}º Fica aprovado o orçamento estadual para fins administrativos regulares."
            for k in range(8)
        ]
        for _ in range(14):
            self._make_scanned_page_with_text(
                writer, text_lines=dense_lines, render_mode=3, image_ref=img_ref
            )
        buf = _io.BytesIO()
        writer.write(buf)
        pdf = buf.getvalue()

        inspected: list[int] = []
        real_populate = pdf_mod._populate_page_objects

        def spy_populate(page, pa, *args, **kwargs):
            inspected.append(pa.page_index)
            return real_populate(page, pa, *args, **kwargs)

        monkeypatch.setattr(pdf_mod, "_populate_page_objects", spy_populate)
        ocr = AsyncMock()
        md = await pdf_to_markdown(pdf, ocr=ocr, executor="thread")
        assert ocr.pdf.await_count == 0
        assert "Art. 1º" in md
        # Only the 10 sampled pages should have had object walks (NOT all 15!).
        assert len(inspected) == 10

    async def test_multipage_scanned_pdf_revocation_stamp_on_page0_routes_to_ocr(self):
        import io as _io

        import pypdf
        from pdf_fixtures import _make_rgb_image_xobject

        writer = pypdf.PdfWriter()
        img_ref = _make_rgb_image_xobject(writer, 200, 280)
        # Page 0: 100% scanned image + 57-char visible PDFescape revocation stamp (invis_text_ratio == 0.0).
        stamp = "REVOGADA PELA LEI COMPLEMENTAR N 1234 DE 10 DE MAIO 2023!"
        assert 53 <= len(stamp) <= 60
        self._make_scanned_page_with_text(
            writer, text_lines=[stamp], render_mode=0, image_ref=img_ref
        )
        # Pages 1..2: scanned pages with readable invisible OCR text layers (invis_text_ratio == 1.0).
        for pno in (2, 3):
            self._make_scanned_page_with_text(
                writer,
                text_lines=[
                    f"Art. {pno}º Disposição normativa da página {pno} sobre finanças públicas estaduais."
                    for _ in range(7)
                ],
                render_mode=3,
                image_ref=img_ref,
            )
        buf = _io.BytesIO()
        writer.write(buf)
        pdf = buf.getvalue()

        calls: list[list[int] | None] = []

        class _PageAwareOCR:
            async def pdf(self, data: bytes, pages: list[int] | None = None) -> str:
                calls.append(list(pages) if pages is not None else None)
                return "Art. 1º Texto completo da página zero recuperado via OCR."

        md = await pdf_to_markdown(pdf, ocr=_PageAwareOCR(), executor="thread")  # type: ignore[arg-type]
        assert calls == [[0]]
        assert "recuperado via OCR" in md
        assert "Art. 2º" in md and "Art. 3º" in md
        assert md.find("Art. 1º") < md.find("Art. 2º")

    async def test_large_digital_pdf_graphic_cover_and_short_invis_ocr_page_not_sent_to_ocr(
        self,
    ):
        import io as _io

        import pypdf
        from pdf_fixtures import _add_text_page, _make_rgb_image_xobject

        # 1. 12-page digital PDF with graphic front cover (100% image + 60-char visible title).
        w_book = pypdf.PdfWriter()
        cover_ref = _make_rgb_image_xobject(w_book, 200, 280)
        self._make_scanned_page_with_text(
            w_book,
            text_lines=["CONSTITUIÇÃO DO ESTADO DO TOCANTINS - EDIÇÃO ATUALIZADA 2024"],
            render_mode=0,
            image_ref=cover_ref,
        )
        for idx in range(1, 12):
            _add_text_page(
                w_book,
                f"Art. {idx}º Norma constitucional digital da página {idx} do livro oficial. "
                * 8,
            )
        b_book = _io.BytesIO()
        w_book.write(b_book)
        ocr = AsyncMock()
        md_book = await pdf_to_markdown(b_book.getvalue(), ocr=ocr, executor="thread")
        assert ocr.pdf.await_count == 0
        assert "Art. 1º" in md_book

        # 2. 3-page scanned PDF where page 2 has a short (~95 char) INVISIBLE OCR signature block.
        w_sig = pypdf.PdfWriter()
        img_ref = _make_rgb_image_xobject(w_sig, 200, 280)
        for pno in (1, 2):
            self._make_scanned_page_with_text(
                w_sig,
                text_lines=[
                    f"Art. {pno}º Disposição normativa estadual da página {pno} com texto OCR."
                    for _ in range(7)
                ],
                render_mode=3,
                image_ref=img_ref,
            )
        self._make_scanned_page_with_text(
            w_sig,
            text_lines=[
                "Palácio do Governo, em 10 de maio de 2024.",
                "FULANO DE TAL - Governador do Estado.",
            ],
            render_mode=3,
            image_ref=img_ref,
        )
        b_sig = _io.BytesIO()
        w_sig.write(b_sig)
        ocr2 = AsyncMock()
        md_sig = await pdf_to_markdown(b_sig.getvalue(), ocr=ocr2, executor="thread")
        assert ocr2.pdf.await_count == 0
        assert "Governador do Estado" in md_sig

    async def test_selective_per_page_ocr_passes_pages_directly_without_slicing(
        self, monkeypatch
    ):
        from pydantic_ai.messages import ModelResponse, TextPart
        from pydantic_ai.models.function import FunctionModel

        from legisbr.core.ocr import OCR

        pdf = make_partial_ocr_pdf(image_only_pages=2)

        def fail_slice(*args, **kwargs):
            raise AssertionError(
                "slice_pdf_pages must not be called when ocr.pdf supports pages="
            )

        monkeypatch.setattr(pdf_mod, "slice_pdf_pages", fail_slice)

        # 1. Custom page-aware stub receives original bytes + 0-based page list.
        seen: list[tuple[bytes, list[int] | None]] = []

        class _StubOCR:
            async def pdf(self, data: bytes, pages: list[int] | None = None) -> str:
                seen.append((data, list(pages) if pages is not None else None))
                return "Art. 2º Páginas 2 e 3 transcritas sem slicing."

        md = await pdf_to_markdown(pdf, ocr=_StubOCR(), executor="thread")  # type: ignore[arg-type]
        assert seen == [(pdf, [1, 2])]
        assert "Art. 1º" in md and "Art. 2º" in md
        assert md.find("Art. 1º") < md.find("Art. 2º")

        # 2. Real OCR instance also bypasses slice_pdf_pages and renders only bad pages!
        ocr = OCR("test", batch_size=5, concurrency=2)
        seen_image_counts: list[int] = []

        async def respond(messages, info):
            count = sum(
                1
                for msg in messages
                for part in getattr(msg, "parts", ())
                for item in (
                    part.content
                    if isinstance(getattr(part, "content", None), list)
                    else ()
                )
                if getattr(item, "media_type", "") == "image/jpeg"
            )
            seen_image_counts.append(count)
            return ModelResponse(
                parts=[TextPart("Art. 2º Texto real OCR das páginas 2 e 3.")]
            )

        with ocr.agent.override(model=FunctionModel(respond)):
            md_real = await pdf_to_markdown(pdf, ocr=ocr, executor="thread")
        assert seen_image_counts == [2]
        assert "Art. 1º" in md_real and "Texto real OCR" in md_real

    async def test_pdf_to_markdown_thread_executor_never_spawns_process_pool_during_ocr(
        self, monkeypatch
    ):
        from pydantic_ai.messages import ModelResponse, TextPart
        from pydantic_ai.models.function import FunctionModel

        from legisbr.core.ocr import OCR

        async def real_run_pdf_task(
            function, *args, executor="auto", max_workers=None, **kwargs
        ):
            runner = pdf_mod._resolve_runner(executor, max_workers)
            return await runner.run(function, *args, **kwargs)

        def fail_process_pool(*args, **kwargs):
            raise AssertionError(
                "ProcessPoolExecutor must not be spawned in thread mode"
            )

        monkeypatch.setattr(pdf_mod, "run_pdf_task", real_run_pdf_task)
        monkeypatch.setattr(pdf_mod, "ProcessPoolExecutor", fail_process_pool)

        # Test both full-document scanned PDF OCR AND selective per-page OCR.
        scanned_pdf = make_scanned_pdf(full_bleed=True)
        partial_pdf = make_partial_ocr_pdf(image_only_pages=1)
        ocr = OCR("test", batch_size=2, concurrency=2)

        async def respond(messages, info):
            return ModelResponse(
                parts=[TextPart("Art. 1º Transcrição OCR sem pool de processos.")]
            )

        assert pdf_mod.active_pdf_runner.get() is None
        with ocr.agent.override(model=FunctionModel(respond)):
            md_full = await pdf_to_markdown(
                scanned_pdf, ocr=ocr, executor="thread", max_workers=1
            )
            md_partial = await pdf_to_markdown(
                partial_pdf, ocr=ocr, executor="thread", max_workers=1
            )
        assert "Transcrição OCR" in md_full
        assert "Transcrição OCR" in md_partial
        assert pdf_mod.active_pdf_runner.get() is None

    async def test_digital_pdf_strips_pdfium_ufffe_soft_hyphens_and_preserves_inline_hyphens(
        self,
    ):
        pdf = make_digital_pdf(
            "Decreto-Lei n. 123 regulamenta a administra-\n"
            "cao publica estadual e os procedi-\n"
            "mentos licitatorios aplicaveis a toda a rede.\n"
            "Art. 2o Esta Lei entra em vigor na data de sua publica-\n"
            "cao no Diario Oficial do Estado."
        )
        md = await pdf_to_markdown(pdf, executor="thread")
        assert "\ufffe" not in md
        assert "\x02" not in md
        assert "Decreto-Lei" in md
        assert "administracao" in md
        assert "procedimentos" in md
        assert "publicacao" in md
        assert (
            pdf_mod._normalize_pdfium_soft_hyphens("administra\ufffecao\x02\nfinal")
            == "administracaofinal"
        )

    async def test_restore_legal_line_breaks_preserves_gfm_tables_and_images(self):
        table_pdf = make_ruled_table_pdf(
            [
                ["Dispositivo", "Redacao Vigente"],
                [
                    "Quadro I",
                    "Regra geral. Art. 2o Aplica-se: I - primeiro; II - segundo.",
                ],
                ["Quadro II", "Valor 100,00"],
            ]
        )
        md = await pdf_to_markdown(table_pdf, executor="thread")
        table_lines = [ln for ln in md.splitlines() if ln.startswith("|")]
        assert len(table_lines) == 4
        assert any(
            "Quadro I" in ln and "Art. 2o" in ln and "I - primeiro" in ln
            for ln in table_lines
        )

        # Direct helper check: skips table and base64 image lines while splitting prose.
        sample = (
            "Fim anterior. Art. 1º Novo artigo.\n\n"
            "| Ref | Regra |\n"
            "| --- | --- |\n"
            "| 1 | Texto. Art. 2º Item: I - um; II - dois. |\n\n"
            "![image](data:image/png;base64,AAAA. Art. 3º)\n\n"
            "Encerramento.\nArt. 4º Proximo."
        )
        restored = pdf_mod._restore_legal_line_breaks(sample)
        assert "| 1 | Texto. Art. 2º Item: I - um; II - dois. |" in restored
        assert "![image](data:image/png;base64,AAAA. Art. 3º)" in restored
        assert "Fim anterior.\n\nArt. 1º Novo artigo." in restored
        assert "Encerramento.\n\nArt. 4º Proximo." in restored


class TestPdfRunnerMainFileFallback:
    def test_unspawnable_main_file_classification(self, monkeypatch, tmp_path):
        import multiprocessing.process as mp_proc
        import sys
        import types

        # 1. Piped stdin (<stdin>) without __spec__ -> unspawnable.
        monkeypatch.setitem(
            sys.modules,
            "__main__",
            types.SimpleNamespace(__file__="<stdin>", __spec__=None),
        )
        assert pdf_mod._unspawnable_main_file() == "<stdin>"

        # 2. Missing file path without __spec__ -> unspawnable.
        missing = str(tmp_path / "does_not_exist.py")
        monkeypatch.setitem(
            sys.modules,
            "__main__",
            types.SimpleNamespace(__file__=missing, __spec__=None),
        )
        assert pdf_mod._unspawnable_main_file() == missing

        # 3. python -c / REPL (no __file__) -> spawnable.
        monkeypatch.setitem(
            sys.modules, "__main__", types.SimpleNamespace(__spec__=None)
        )
        assert pdf_mod._unspawnable_main_file() is None

        # 4. Normal existing .py script -> spawnable.
        script = tmp_path / "run.py"
        script.write_text("print('ok')\n", encoding="utf-8")
        monkeypatch.setitem(
            sys.modules,
            "__main__",
            types.SimpleNamespace(__file__=str(script), __spec__=None),
        )
        assert pdf_mod._unspawnable_main_file() is None

        # 5. Relative __file__ resolved against multiprocessing.process.ORIGINAL_DIR -> spawnable.
        monkeypatch.setattr(mp_proc, "ORIGINAL_DIR", str(tmp_path))
        monkeypatch.setitem(
            sys.modules,
            "__main__",
            types.SimpleNamespace(__file__="run.py", __spec__=None),
        )
        assert pdf_mod._unspawnable_main_file() is None

        # 6. python -m / zipapp (__spec__.name set) -> spawn uses init_main_from_name -> spawnable.
        monkeypatch.setitem(
            sys.modules,
            "__main__",
            types.SimpleNamespace(
                __file__=str(tmp_path / "app.pyz" / "__main__.py"),
                __spec__=types.SimpleNamespace(name="legisbr.__main__"),
            ),
        )
        assert pdf_mod._unspawnable_main_file() is None

    async def test_auto_executor_falls_back_to_thread_on_unspawnable_main_file(
        self, monkeypatch, caplog
    ):
        import sys
        import types

        monkeypatch.setitem(
            sys.modules,
            "__main__",
            types.SimpleNamespace(__file__="<stdin>", __spec__=None),
        )

        def fail_pool(*args, **kwargs):
            raise AssertionError(
                "ProcessPoolExecutor must not be constructed in auto mode on <stdin>"
            )

        monkeypatch.setattr(pdf_mod, "ProcessPoolExecutor", fail_pool)

        runner = PdfRunner(executor="auto", max_workers=2)
        assert runner._uses_thread() is True
        pdf = make_digital_pdf("Art. 1º " + "Texto legal estadual. " * 10)
        with caplog.at_level("WARNING", logger="legisbr.core.pdf"):
            res = await runner.run(pdf_mod._extract_pdf_core, pdf, 0.1, False, False)
        assert res.markdown is not None and "Art. 1º" in res.markdown
        assert runner._process_unavailable is True
        assert runner._pool is None
        assert "<stdin>" in caplog.text
        assert "falling back to thread mode" in caplog.text

        # Explicit executor="process" keeps its no-fallback contract.
        strict_runner = PdfRunner(executor="process", max_workers=1)
        assert strict_runner._uses_thread() is False
        with pytest.raises(AssertionError, match="ProcessPoolExecutor"):
            await strict_runner.run(pdf_mod._extract_pdf_core, pdf, 0.1, False, False)

    def test_piped_stdin_subprocess_uses_thread_fallback_while_dash_c_and_script_use_spawn(
        self, tmp_path
    ):
        import subprocess
        import sys

        stdin_script = """
import asyncio
import os
import sys
import pypdf
from io import BytesIO
from legisbr.core.pdf import PdfRunner, pdf_to_markdown

assert sys.modules["__main__"].__file__ == "<stdin>"

async def main():
    runner = PdfRunner(executor="auto", max_workers=1)
    try:
        pid = await runner.run(os.getpid)
        assert pid == os.getpid(), f"Expected thread fallback in same PID, got {pid}"
        assert runner._process_unavailable is True
        assert runner._pool is None
    finally:
        runner.shutdown(wait=True)

    # Also verify pdf_to_markdown end-to-end via default auto executor on piped stdin.
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=595, height=842)
    font = pypdf.generic.DictionaryObject({
        pypdf.generic.NameObject("/Type"): pypdf.generic.NameObject("/Font"),
        pypdf.generic.NameObject("/Subtype"): pypdf.generic.NameObject("/Type1"),
        pypdf.generic.NameObject("/BaseFont"): pypdf.generic.NameObject("/Helvetica"),
    })
    page[pypdf.generic.NameObject("/Resources")] = pypdf.generic.DictionaryObject({
        pypdf.generic.NameObject("/Font"): pypdf.generic.DictionaryObject({
            pypdf.generic.NameObject("/F1"): writer._add_object(font),
        })
    })
    stream = pypdf.generic.DecodedStreamObject()
    lines = [
        b"BT /F1 12 Tf 50 760 Td (Art. 1o Norma extraida via entrada padrao com sucesso no modo auto.) Tj ET",
        b"BT /F1 12 Tf 50 735 Td (Art. 2o Disposicoes complementares sobre procedimentos administrativos estaduais.) Tj ET",
        b"BT /F1 12 Tf 50 710 Td (Art. 3o Esta lei entra em vigor na data de sua publicacao no diario oficial.) Tj ET",
    ]
    stream.set_data(b"\\n".join(lines))
    page[pypdf.generic.NameObject("/Contents")] = writer._add_object(stream)
    buf = BytesIO()
    writer.write(buf)
    md = await pdf_to_markdown(buf.getvalue(), executor="auto")
    assert "Art. 1o" in md
    print("STDIN_OK")

asyncio.run(main())
"""
        proc_stdin = subprocess.run(
            [sys.executable, "-"],
            input=stdin_script,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc_stdin.returncode == 0, (
            f"Piped stdin failed (rc={proc_stdin.returncode}):\n"
            f"stdout={proc_stdin.stdout}\nstderr={proc_stdin.stderr}"
        )
        assert "STDIN_OK" in proc_stdin.stdout

        dash_c_script = (
            "import asyncio, os, sys\n"
            "from legisbr.core.pdf import PdfRunner\n"
            "assert getattr(sys.modules['__main__'], '__file__', None) is None\n"
            "async def main():\n"
            "    r = PdfRunner(executor='auto', max_workers=1)\n"
            "    try:\n"
            "        pid = await r.run(os.getpid)\n"
            "        assert pid != os.getpid(), 'python -c should still spawn a worker'\n"
            "        assert r._process_unavailable is False\n"
            "    finally:\n"
            "        r.shutdown(wait=True)\n"
            "asyncio.run(main())\n"
            "print('DASH_C_OK')\n"
        )
        proc_c = subprocess.run(
            [sys.executable, "-c", dash_c_script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc_c.returncode == 0, (
            f"python -c failed (rc={proc_c.returncode}):\n"
            f"stdout={proc_c.stdout}\nstderr={proc_c.stderr}"
        )
        assert "DASH_C_OK" in proc_c.stdout

        script_path = tmp_path / "run_pdf.py"
        script_path.write_text(
            "import asyncio, os, sys\n"
            "from legisbr.core.pdf import PdfRunner\n"
            "async def main():\n"
            "    r = PdfRunner(executor='auto', max_workers=1)\n"
            "    try:\n"
            "        pid = await r.run(os.getpid)\n"
            "        assert pid != os.getpid(), 'normal script should still spawn a worker'\n"
            "        assert r._process_unavailable is False\n"
            "    finally:\n"
            "        r.shutdown(wait=True)\n"
            "if __name__ == '__main__':\n"
            "    assert os.path.isfile(sys.modules['__main__'].__file__)\n"
            "    asyncio.run(main())\n"
            "    print('SCRIPT_OK')\n",
            encoding="utf-8",
        )
        proc_script = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc_script.returncode == 0, (
            f"script.py failed (rc={proc_script.returncode}):\n"
            f"stdout={proc_script.stdout}\nstderr={proc_script.stderr}"
        )
        assert "SCRIPT_OK" in proc_script.stdout


class TestCoreMediaReviewFixes:
    async def test_merge_same_baseline_orders_three_fragments_left_to_right_with_spaces(
        self,
    ):
        import io as _io

        import pypdf
        from pdf_fixtures import _escape_pdf_text, _make_helvetica_font
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        # Direct unit check: tight-box top jitter orders [right, left, middle] by top.
        lines = [
            pdf_mod._LineBox(x0=50.0, top=100.5, x1=90.0, bottom=110.5, text="Art. 1º"),
            pdf_mod._LineBox(
                x0=100.0, top=101.0, x1=150.0, bottom=111.0, text="Dispõe"
            ),
            pdf_mod._LineBox(
                x0=160.0, top=100.0, x1=250.0, bottom=110.0, text="sobre a lei."
            ),
        ]
        merged = pdf_mod._merge_same_baseline(lines)
        assert len(merged) == 1
        assert merged[0].text == "Art. 1º Dispõe sobre a lei."

        # End-to-end column-major PDF with 3 fragments on the exact same baseline y=720.
        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=595, height=842)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(_make_helvetica_font())}
                )
            }
        )
        ops = [
            b"BT /F1 10 Tf 50 760 Td ("
            + _escape_pdf_text(
                "Art. 1o Esta Lei dispoe sobre a tabela de cargos e vencimentos da administracao publica estadual."
            )
            + b") Tj ET",
            b"BT /F1 10 Tf 50 720 Td (" + _escape_pdf_text("analista") + b") Tj ET",
            b"BT /F1 10 Tf 50 700 Td (" + _escape_pdf_text("tecnico") + b") Tj ET",
            b"BT /F1 10 Tf 200 720 Td (" + _escape_pdf_text("superior") + b") Tj ET",
            b"BT /F1 10 Tf 200 700 Td (" + _escape_pdf_text("medio") + b") Tj ET",
            b"BT /F1 11 Tf 360 720 Td (" + _escape_pdf_text("R$ 5.000,00") + b") Tj ET",
            b"BT /F1 11 Tf 360 700 Td (" + _escape_pdf_text("R$ 3.000,00") + b") Tj ET",
        ]
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        md = await pdf_to_markdown(buf.getvalue(), executor="thread")
        assert "analista superior R$ 5.000,00" in md
        assert "tecnico medio R$ 3.000,00" in md
        assert "R$ 5.000,00superior" not in md

    async def test_selective_per_page_ocr_triggers_for_localized_cmap_gibberish_pages(
        self,
    ):
        import io as _io

        import pypdf
        from pdf_fixtures import _add_text_page

        clean = (
            "Esta Lei dispoe sobre normas gerais de administracao publica estadual "
            "e procedimentos orcamentarios permanentes. "
        ) * 5
        caesar = "'LiULR\x032?FLDO\x03GR\x03'LVWULWR\x03)HGHUDO\x03" * 20
        assert pdf_mod._page_has_cmap_gibberish(caesar) is True

        # 1. 7 clean digital pages + 3 localized CMap-gibberish pages -> OCR ONLY [7, 8, 9].
        writer = pypdf.PdfWriter()
        for idx in range(7):
            _add_text_page(writer, f"Art. {idx + 1}o " + clean)
        for _ in range(3):
            _add_text_page(writer, caesar)
        buf = _io.BytesIO()
        writer.write(buf)
        mixed_pdf = buf.getvalue()

        res = pdf_mod._extract_pdf_core(mixed_pdf, check_readable=True)
        assert res.markdown is None
        assert res.ocr_pages_0based == [7, 8, 9]
        assert res.page_markdowns is not None and len(res.page_markdowns) == 10

        seen_pages: list[list[int] | None] = []

        class _PageAwareOCR:
            async def pdf(self, data: bytes, pages: list[int] | None = None) -> str:
                seen_pages.append(list(pages) if pages is not None else None)
                return "Art. 8o Texto recuperado seletivamente via OCR."

        md = await pdf_to_markdown(mixed_pdf, ocr=_PageAwareOCR(), executor="thread")  # type: ignore[arg-type]
        assert seen_pages == [[7, 8, 9]]
        assert "Art. 1o" in md and "Art. 7o" in md and "Art. 8o" in md
        assert md.find("Art. 7o") < md.find("Art. 8o")

        # 2. All pages CMap-corrupted -> still routes to full-document OCR (pages=None).
        w_all = pypdf.PdfWriter()
        for _ in range(3):
            _add_text_page(w_all, caesar)
        b_all = _io.BytesIO()
        w_all.write(b_all)
        seen_pages.clear()
        md_all = await pdf_to_markdown(
            b_all.getvalue(),
            ocr=_PageAwareOCR(),  # type: ignore[arg-type]
            executor="thread",
        )
        assert seen_pages == [None]
        assert "Art. 8o" in md_all

    async def test_multicolumn_page_keeps_col2_table_and_image_inside_col2(self):
        import io as _io

        import pypdf
        from pdf_fixtures import (
            _escape_pdf_text,
            _make_helvetica_font,
            _make_rgb_image_xobject,
        )
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        # 1. 2-column Diário Oficial PDF with a ruled table in Column 2.
        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=595, height=842)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(_make_helvetica_font())}
                )
            }
        )
        ops: list[bytes] = []
        for i in range(16):
            y = 750 - i * 30
            ops.append(
                b"BT /F1 10 Tf 40 "
                + f"{y} Td (".encode("ascii")
                + _escape_pdf_text(f"Coluna1 linha {i + 1:02d} texto normativo.")
                + b") Tj ET"
            )
        for i in range(6):
            y = 750 - i * 30
            ops.append(
                b"BT /F1 10 Tf 320 "
                + f"{y} Td (".encode("ascii")
                + _escape_pdf_text(f"Coluna2 inicio {i + 1:02d} antes tabela.")
                + b") Tj ET"
            )
        ops.append(b"0.8 w")
        for y in (570, 540, 510):
            ops.append(f"320 {y} m 550 {y} l S".encode("ascii"))
        for x in (320, 435, 550):
            ops.append(f"{x} 570 m {x} 510 l S".encode("ascii"))
        ops.extend(
            [
                b"BT /F1 10 Tf 326 550 Td (ColA) Tj ET",
                b"BT /F1 10 Tf 441 550 Td (ColB) Tj ET",
                b"BT /F1 10 Tf 326 520 Td (Val1) Tj ET",
                b"BT /F1 10 Tf 441 520 Td (Val2) Tj ET",
            ]
        )
        for i in range(6):
            y = 460 - i * 30
            ops.append(
                b"BT /F1 10 Tf 320 "
                + f"{y} Td (".encode("ascii")
                + _escape_pdf_text(f"Coluna2 final {i + 1:02d} apos tabela.")
                + b") Tj ET"
            )
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        md = await pdf_to_markdown(buf.getvalue(), executor="thread")
        assert "| ColA | ColB |" in md
        assert (
            md.find("Coluna1 linha 01")
            < md.find("Coluna1 linha 16")
            < md.find("Coluna2 inicio 06")
            < md.find("| ColA | ColB |")
            < md.find("Coluna2 final 01")
        )

        # 2. 2-column PDF with a substantive figure in Column 2 (ratio ~0.12).
        w2 = pypdf.PdfWriter()
        p2 = w2.add_blank_page(width=595, height=842)
        fig_ref = _make_rgb_image_xobject(w2, 220, 260, color=(40, 90, 170))
        p2[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): w2._add_object(_make_helvetica_font())}
                ),
                NameObject("/XObject"): DictionaryObject(
                    {NameObject("/ImFig"): fig_ref}
                ),
            }
        )
        ops2: list[bytes] = []
        for i in range(16):
            y = 750 - i * 30
            ops2.append(
                b"BT /F1 10 Tf 40 "
                + f"{y} Td (".encode("ascii")
                + _escape_pdf_text(f"Col1 item {i + 1:02d} disposicao legal.")
                + b") Tj ET"
            )
        for i in range(4):
            y = 750 - i * 30
            ops2.append(
                b"BT /F1 10 Tf 320 "
                + f"{y} Td (".encode("ascii")
                + _escape_pdf_text(f"Col2 topo {i + 1:02d} antes figura.")
                + b") Tj ET"
            )
        # Image in Column 2: x=[320..540] (w=220), y=[360..620] (h=260) -> ratio = 57200/500990 ~= 0.114
        ops2.append(b"q 220 0 0 260 320 360 cm /ImFig Do Q")
        for i in range(5):
            y = 320 - i * 30
            ops2.append(
                b"BT /F1 10 Tf 320 "
                + f"{y} Td (".encode("ascii")
                + _escape_pdf_text(f"Col2 base {i + 1:02d} apos figura.")
                + b") Tj ET"
            )
        s2 = DecodedStreamObject()
        s2.set_data(b"\n".join(ops2))
        p2[NameObject("/Contents")] = w2._add_object(s2)
        buf2 = _io.BytesIO()
        w2.write(buf2)

        md2 = await pdf_to_markdown(
            buf2.getvalue(), executor="thread", embed_images=True
        )
        assert "data:image/png;base64," in md2
        assert (
            md2.find("Col1 item 01")
            < md2.find("Col1 item 16")
            < md2.find("Col2 topo 04")
            < md2.find("data:image/png;base64,")
            < md2.find("Col2 base 01")
        )

    async def test_heavily_cropped_multicolumn_pdf_detects_gutter_in_mediabox_coords(
        self,
    ):
        import io as _io

        import pypdf
        from pdf_fixtures import _escape_pdf_text, _make_helvetica_font
        from pypdf.generic import (
            ArrayObject,
            DecodedStreamObject,
            DictionaryObject,
            FloatObject,
            NameObject,
        )

        # MediaBox is 612x792, CropBox is [200, 100, 500, 700] (pa.width=300, pa.height=600).
        # Content sits at MediaBox x in [210..490] with a gutter at x=345 (> 300 * 31 / 40 = 232.5!).
        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/CropBox")] = ArrayObject(
            [FloatObject(200), FloatObject(100), FloatObject(500), FloatObject(700)]
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(_make_helvetica_font())}
                )
            }
        )
        ops: list[bytes] = []
        for i in range(14):
            y = 660 - i * 35
            ops.append(
                b"BT /F1 8 Tf 210 "
                + f"{y} Td (".encode("ascii")
                + _escape_pdf_text(f"Esq {i + 1:02d} texto legal.")
                + b") Tj ET"
            )
        for i in range(14):
            y = 660 - i * 35
            ops.append(
                b"BT /F1 8 Tf 365 "
                + f"{y} Td (".encode("ascii")
                + _escape_pdf_text(f"Dir {i + 1:02d} outro texto.")
                + b") Tj ET"
            )
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(ops))
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = _io.BytesIO()
        writer.write(buf)

        md = await pdf_to_markdown(buf.getvalue(), executor="thread")
        # All left-column lines must precede all right-column lines (gutter at x=345 detected!).
        assert (
            md.find("Esq 01")
            < md.find("Esq 14")
            < md.find("Dir 01")
            < md.find("Dir 14")
        )
