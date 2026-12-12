"""Unit tests for pure-Python OLE2 Word97 (.doc) extraction in ``legisbr.core.convert``."""

from __future__ import annotations

import struct

import pytest

from legisbr.core.convert import bytes_to_markdown, doc_bytes_to_markdown
from legisbr.core.http import HttpClient

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_FREESECT = 0xFFFFFFFF
_ENDOFCHAIN = 0xFFFFFFFE
_FATSECT = 0xFFFFFFFD
_DIFSECT = 0xFFFFFFFC
_NOSTREAM = 0xFFFFFFFF


def _dir_entry(
    name: str,
    obj_type: int,
    *,
    left_sid: int = _NOSTREAM,
    right_sid: int = _NOSTREAM,
    child_sid: int = _NOSTREAM,
    start_sector: int = _ENDOFCHAIN,
    size: int = 0,
    major_version: int = 3,
) -> bytes:
    encoded = (name + "\x00").encode("utf-16le") if name else b""
    assert len(encoded) <= 64
    buf = bytearray(128)
    buf[0 : len(encoded)] = encoded
    struct.pack_into("<H", buf, 0x40, len(encoded))
    buf[0x42] = obj_type
    buf[0x43] = 1  # black node
    struct.pack_into("<III", buf, 0x44, left_sid, right_sid, child_sid)
    struct.pack_into("<I", buf, 0x74, start_sector)
    if major_version >= 4:
        struct.pack_into("<Q", buf, 0x78, size)
    else:
        struct.pack_into("<I", buf, 0x78, size)
        # Put non-zero garbage in upper 32 bits to verify v3 reader ignores it (MS-CFB 2.6.1).
        struct.pack_into("<I", buf, 0x7C, 0xDEADBEEF)
    return bytes(buf)


def _build_word97_streams(
    pieces: list[tuple[str, bool]],
    *,
    table_name: str = "1Table",
    ccp_text: int | None = None,
    prc_bytes: bytes = b"",
    w_ident: int = 0xA5EC,
    encrypted: bool = False,
) -> tuple[bytes, bytes]:
    """Build synthetic Word97 ``WordDocument`` and ``1Table``/``0Table`` streams."""
    fib_size = 0x0200  # 512 bytes covers FibBase + FibRgW + FibRgLw + FibRgFcLcb
    word_doc = bytearray(fib_size)

    # Place piece payload bytes starting after the FIB.
    cps: list[int] = [0]
    pcds: list[bytes] = []
    for text, compressed in pieces:
        if compressed:
            raw = text.encode("cp1252")
            byte_off = len(word_doc)
            fc = (byte_off * 2) | 0x40000000
        else:
            raw = text.encode("utf-16le")
            byte_off = len(word_doc)
            fc = byte_off
        word_doc.extend(raw)
        cps.append(cps[-1] + len(text))
        pcds.append(struct.pack("<HIH", 0, fc, 0))

    total_chars = cps[-1] if ccp_text is None else ccp_text

    # Build CLX: optional Prc(s) + Pcdt(PlcPcd)
    clx = bytearray()
    if prc_bytes:
        clx.append(0x01)
        clx.extend(struct.pack("<H", len(prc_bytes)))
        clx.extend(prc_bytes)
    plcpcd = struct.pack(f"<{len(cps)}I", *cps) + b"".join(pcds)
    clx.append(0x02)
    clx.extend(struct.pack("<I", len(plcpcd)))
    clx.extend(plcpcd)

    table_stream = b"\x00" * 16 + bytes(clx)
    fc_clx = 16
    lcb_clx = len(clx)

    # Populate Word97 FIB header fields
    flags = 0x0200 if table_name == "1Table" else 0x0000
    if encrypted:
        flags |= 0x0100
    struct.pack_into("<H", word_doc, 0x0000, w_ident)
    struct.pack_into("<H", word_doc, 0x0002, 0x00C1)  # nFib Word97
    struct.pack_into("<H", word_doc, 0x000A, flags)
    struct.pack_into("<H", word_doc, 0x0020, 0x000E)  # csw
    struct.pack_into("<H", word_doc, 0x003E, 0x0016)  # cslw
    struct.pack_into("<I", word_doc, 0x004C, total_chars)  # ccpText
    struct.pack_into("<H", word_doc, 0x0098, 0x005D)  # cbRgFcLcb
    struct.pack_into("<II", word_doc, 0x01A2, fc_clx, lcb_clx)

    return bytes(word_doc), table_stream


def _build_ole2_compound(
    entries_spec: list[dict],
    *,
    major_version: int = 3,
    mini_stream_cutoff: int = 4096,
    use_difat: bool = False,
) -> bytes:
    """Build a valid MS-CFB OLE2 binary with FAT, optional MiniFAT, and optional DIFAT.

    Each item in ``entries_spec`` (starting at index 1; index 0 is Root Entry) has:
      - name: str
      - obj_type: int (1=storage, 2=stream)
      - data: bytes (for streams)
      - left_sid, right_sid, child_sid: int (optional)
    Root entry's ``child_sid`` defaults to 1 if entries exist.
    """
    sector_shift = 12 if major_version >= 4 else 9
    sector_size = 1 << sector_shift
    mini_shift = 6
    mini_size = 1 << mini_shift
    ints_per_sector = sector_size // 4

    sectors: list[bytes] = []
    fat: list[int] = []

    def alloc_chain(payload: bytes) -> int:
        if not payload:
            return _ENDOFCHAIN
        first = len(sectors)
        n = (len(payload) + sector_size - 1) // sector_size
        for i in range(n):
            chunk = payload[i * sector_size : (i + 1) * sector_size]
            sectors.append(chunk.ljust(sector_size, b"\x00"))
            fat.append(first + i + 1 if i + 1 < n else _ENDOFCHAIN)
        return first

    # Allocate MiniStream and MiniFAT for streams smaller than cutoff.
    mini_stream = bytearray()
    minifat: list[int] = []

    def alloc_mini_chain(payload: bytes) -> int:
        if not payload:
            return _ENDOFCHAIN
        first = len(minifat)
        n = (len(payload) + mini_size - 1) // mini_size
        for i in range(n):
            chunk = payload[i * mini_size : (i + 1) * mini_size]
            mini_stream.extend(chunk.ljust(mini_size, b"\x00"))
            minifat.append(first + i + 1 if i + 1 < n else _ENDOFCHAIN)
        return first

    built_entries: list[bytes] = []
    for spec in entries_spec:
        obj_type = spec["obj_type"]
        raw = spec.get("data", b"")
        if obj_type == 2 and raw:
            if len(raw) < mini_stream_cutoff:
                start = alloc_mini_chain(raw)
            else:
                start = alloc_chain(raw)
        else:
            start = _ENDOFCHAIN
        built_entries.append(
            _dir_entry(
                spec["name"],
                obj_type,
                left_sid=spec.get("left_sid", _NOSTREAM),
                right_sid=spec.get("right_sid", _NOSTREAM),
                child_sid=spec.get("child_sid", _NOSTREAM),
                start_sector=start,
                size=len(raw) if obj_type == 2 else 0,
                major_version=major_version,
            )
        )

    # Write MiniStream + MiniFAT if used.
    if mini_stream:
        root_start = alloc_chain(bytes(mini_stream))
        minifat_bytes = struct.pack(f"<{len(minifat)}I", *minifat)
        first_minifat_sector = alloc_chain(minifat_bytes)
        num_minifat_sectors = (len(minifat_bytes) + sector_size - 1) // sector_size
    else:
        root_start = _ENDOFCHAIN
        first_minifat_sector = _ENDOFCHAIN
        num_minifat_sectors = 0

    root_child = entries_spec[0].get("root_child", 1) if entries_spec else _NOSTREAM
    root_entry = _dir_entry(
        "Root Entry",
        5,
        child_sid=root_child,
        start_sector=root_start,
        size=len(mini_stream),
        major_version=major_version,
    )
    dir_bytes = root_entry + b"".join(built_entries)
    first_dir_sector = alloc_chain(dir_bytes)

    # Optionally pad FAT beyond 109 FAT sectors or place a DIFAT sector explicitly.
    first_difat_sector = _ENDOFCHAIN
    num_difat_sectors = 0
    fat_sids: list[int] = []

    if use_difat:
        # Allocate 1 DIFAT sector holding the FAT sector ID(s) so header DIFAT can stay empty
        # or hold dummy/partial entries and force the parser to follow first_difat_sector.
        difat_sid = len(sectors)
        sectors.append(b"\x00" * sector_size)
        fat.append(_DIFSECT)
        first_difat_sector = difat_sid
        num_difat_sectors = 1

    # Allocate FAT sectors iteratively until all sectors (including FAT sectors themselves) fit.
    while True:
        needed = max(1, (len(fat) + ints_per_sector - 1) // ints_per_sector)
        if len(fat_sids) >= needed:
            break
        sid = len(sectors)
        sectors.append(b"\x00" * sector_size)
        fat.append(_FATSECT)
        fat_sids.append(sid)

    # Fill FAT sectors.
    padded_fat = fat + [_FREESECT] * (len(fat_sids) * ints_per_sector - len(fat))
    for i, sid in enumerate(fat_sids):
        chunk = padded_fat[i * ints_per_sector : (i + 1) * ints_per_sector]
        sectors[sid] = struct.pack(f"<{ints_per_sector}I", *chunk)

    header_difat = [_FREESECT] * 109
    if use_difat:
        difat_entries = fat_sids + [_FREESECT] * (ints_per_sector - 1 - len(fat_sids))
        difat_entries.append(_ENDOFCHAIN)
        sectors[first_difat_sector] = struct.pack(
            f"<{ints_per_sector}I", *difat_entries
        )
    else:
        for i, sid in enumerate(fat_sids):
            header_difat[i] = sid

    header = bytearray(sector_size)
    header[0:8] = _OLE2_MAGIC
    struct.pack_into("<H", header, 0x18, 0x003E)  # minor version
    struct.pack_into("<H", header, 0x1A, major_version)
    struct.pack_into("<H", header, 0x1C, 0xFFFE)  # little-endian
    struct.pack_into("<H", header, 0x1E, sector_shift)
    struct.pack_into("<H", header, 0x20, mini_shift)
    struct.pack_into("<I", header, 0x2C, len(fat_sids))
    struct.pack_into("<I", header, 0x30, first_dir_sector)
    struct.pack_into("<I", header, 0x38, mini_stream_cutoff)
    struct.pack_into("<I", header, 0x3C, first_minifat_sector)
    struct.pack_into("<I", header, 0x40, num_minifat_sectors)
    struct.pack_into("<I", header, 0x44, first_difat_sector)
    struct.pack_into("<I", header, 0x48, num_difat_sectors)
    struct.pack_into("<109I", header, 0x4C, *header_difat)

    return bytes(header) + b"".join(sectors)


def _simple_word_doc(
    pieces: list[tuple[str, bool]],
    *,
    table_name: str = "1Table",
    ccp_text: int | None = None,
    prc_bytes: bytes = b"",
    major_version: int = 3,
    mini_stream_cutoff: int = 4096,
    use_difat: bool = False,
    w_ident: int = 0xA5EC,
    encrypted: bool = False,
) -> bytes:
    word_doc, table_stream = _build_word97_streams(
        pieces,
        table_name=table_name,
        ccp_text=ccp_text,
        prc_bytes=prc_bytes,
        w_ident=w_ident,
        encrypted=encrypted,
    )
    entries = [
        {
            "name": "WordDocument",
            "obj_type": 2,
            "data": word_doc,
            "right_sid": 2,
        },
        {
            "name": table_name,
            "obj_type": 2,
            "data": table_stream,
        },
    ]
    return _build_ole2_compound(
        entries,
        major_version=major_version,
        mini_stream_cutoff=mini_stream_cutoff,
        use_difat=use_difat,
    )


def test_doc_bytes_to_markdown_cp1252_utf16le_minifat_and_0table():
    # Mixed compressed cp1252 + uncompressed UTF-16LE + Prc prefix + trailing header past ccpText.
    body_part1 = "LEI Nº 14.133 – Art. 1º Legislação estadual.\r"
    body_part2 = "§ 1º Disposição com “aspas” e travessão — vigente.\r"
    trailing_header = "CABEÇALHO IGNORADO APÓS CCPTEXT\r"

    doc_1table_mini = _simple_word_doc(
        [
            (body_part1, True),
            (body_part2, False),
            (trailing_header, True),
        ],
        table_name="1Table",
        ccp_text=len(body_part1) + len(body_part2),
        prc_bytes=b"\x01\x02\x03\x04",
        mini_stream_cutoff=4096,  # Both streams < 4096 -> stored in MiniStream/MiniFAT!
    )
    md = doc_bytes_to_markdown(doc_1table_mini)
    assert "LEI Nº 14.133 – Art. 1º Legislação estadual." in md
    assert "§ 1º Disposição com “aspas” e travessão — vigente." in md
    assert "CABEÇALHO IGNORADO" not in md

    # 0Table (fWhichTblStm=0) + regular FAT storage (mini_stream_cutoff=0 forces regular FAT).
    doc_0table_fat = _simple_word_doc(
        [("Decreto nº 55/1998.\rArt. 1º Fica regulamentado.\r", True)],
        table_name="0Table",
        mini_stream_cutoff=0,
    )
    md0 = doc_bytes_to_markdown(doc_0table_fat)
    assert md0 == "Decreto nº 55/1998.\nArt. 1º Fica regulamentado."


def test_doc_bytes_to_markdown_tables_and_control_character_cleanup():
    text = (
        "\x01\x08LEI ESTADUAL Nº 999/2001\r"
        'Art. 1º Consulte a \x13 HYPERLINK "https://gov.br/lei" \x14Lei nº 100\x15'
        '\x13 XE "índice oculto" \x15 e \x13 OUTER \x13 INNER \x14x\x15 \x14Anexo I\x15.\x02\r'
        "Soft\x1fhyphen e não\x1equebra.\x0bSegunda linha.\r"
        "Cargo\x07Vagas\x07Vencimento\x07\x07"
        "Analista\x0710\x07R$ 5.000,00\x07\x07"
        "Técnico | A\x075\x07Linha 1\rLinha 2\x07\x07"
        "Art. 2º Esta Lei entra em vigor na data de sua publicação.\r"
    )
    data = _simple_word_doc([(text, False)])
    md = doc_bytes_to_markdown(data)

    assert "HYPERLINK" not in md
    assert "índice oculto" not in md
    assert "OUTER" not in md
    assert "INNER" not in md
    assert "\x01" not in md and "\x07" not in md and "\x13" not in md
    assert "Art. 1º Consulte a Lei nº 100 e Anexo I." in md
    assert "Softhyphen e não-quebra.\nSegunda linha." in md
    assert "| Cargo | Vagas | Vencimento |" in md
    assert "| --- | --- | --- |" in md
    assert "| Analista | 10 | R$ 5.000,00 |" in md
    assert "| Técnico \\| A | 5 | Linha 1 Linha 2 |" in md
    assert "Art. 2º Esta Lei entra em vigor na data de sua publicação." in md

    # Two separate tables with prose in between + empty trailing cell (A\x07\x07\x07).
    two_tables = (
        "Col1\x07Col2\x07\x07A\x07\x07\x07"
        "Parágrafo intermediário.\r"
        "X\x07Y\x07\x071\x072\x07\x07"
    )
    md2 = doc_bytes_to_markdown(_simple_word_doc([(two_tables, True)]))
    assert "| Col1 | Col2 |\n| --- | --- |\n| A |  |" in md2
    assert "Parágrafo intermediário." in md2
    assert "| X | Y |\n| --- | --- |\n| 1 | 2 |" in md2


def test_doc_bytes_to_markdown_ignores_nested_objectpool_decoy_streams():
    """Directory entries under ObjectPool appear FIRST linearly, but MUST be ignored."""
    decoy_word, decoy_table = _build_word97_streams(
        [("BRASÃO DECOY EMBEDDED OLE OBJECT\r", True)]
    )
    real_word, real_table = _build_word97_streams(
        [("Art. 1º Texto autêntico da lei estadual do root.\r", True)]
    )

    # Directory layout:
    # 0: Root Entry -> child_sid = 1 (ObjectPool)
    # 1: ObjectPool (storage) -> child_sid = 2 (nested _1234), right_sid = 5 (real WordDocument)
    # 2: _1234 (storage) -> child_sid = 3 (decoy WordDocument)
    # 3: WordDocument (DECOY, earlier in directory table!) -> right_sid = 4 (decoy 1Table)
    # 4: 1Table (DECOY)
    # 5: WordDocument (REAL root child) -> right_sid = 6 (real 1Table)
    # 6: 1Table (REAL root child)
    entries = [
        {"name": "ObjectPool", "obj_type": 1, "child_sid": 2, "right_sid": 5},
        {"name": "_1234567890", "obj_type": 1, "child_sid": 3},
        {"name": "WordDocument", "obj_type": 2, "data": decoy_word, "right_sid": 4},
        {"name": "1Table", "obj_type": 2, "data": decoy_table},
        {"name": "WordDocument", "obj_type": 2, "data": real_word, "right_sid": 6},
        {"name": "1Table", "obj_type": 2, "data": real_table},
    ]
    data = _build_ole2_compound(entries)
    md = doc_bytes_to_markdown(data)
    assert md == "Art. 1º Texto autêntico da lei estadual do root."
    assert "DECOY" not in md


def test_doc_bytes_to_markdown_handles_difat_and_v4_4096_sectors():
    doc_difat = _simple_word_doc(
        [("Art. 1º Documento com cadeia DIFAT.\r", True)],
        use_difat=True,
    )
    assert doc_bytes_to_markdown(doc_difat) == "Art. 1º Documento com cadeia DIFAT."

    doc_v4 = _simple_word_doc(
        [("Art. 1º Documento CFBF versão 4 com setores de 4096 bytes.\r", False)],
        major_version=4,
    )
    assert (
        doc_bytes_to_markdown(doc_v4)
        == "Art. 1º Documento CFBF versão 4 com setores de 4096 bytes."
    )


def test_doc_bytes_to_markdown_rejects_invalid_truncated_encrypted_non_word97():
    # 1. Invalid magic / empty / truncated header
    for bad in (b"", b"not ole2", _OLE2_MAGIC + b"\x00" * 100):
        with pytest.raises(ValueError):
            doc_bytes_to_markdown(bad)

    # 2. Valid OLE2 without WordDocument (e.g., Excel Workbook)
    excel_ole2 = _build_ole2_compound(
        [{"name": "Workbook", "obj_type": 2, "data": b"\x09\x08\x10\x00" * 40}]
    )
    with pytest.raises(ValueError, match="WordDocument"):
        doc_bytes_to_markdown(excel_ole2)

    # 3. Non-Word97 wIdent (Word 6/95 = 0xA5DC)
    word95 = _simple_word_doc([("Texto Word 95\r", True)], w_ident=0xA5DC)
    with pytest.raises(ValueError, match="Word97"):
        doc_bytes_to_markdown(word95)

    # 4. Encrypted Word97 document
    encrypted = _simple_word_doc([("Segredo\r", True)], encrypted=True)
    with pytest.raises(ValueError, match="Encrypted"):
        doc_bytes_to_markdown(encrypted)

    # 5. Truncated valid OLE2 file
    valid = _simple_word_doc([("Art. 1º Texto completo.\r", True)])
    with pytest.raises(ValueError):
        doc_bytes_to_markdown(valid[:-200])

    # 6. Corrupt cyclic FAT chain
    cyclic = bytearray(valid)
    fat_sid = struct.unpack_from("<I", cyclic, 0x4C)[0]
    first_dir = struct.unpack_from("<I", cyclic, 0x30)[0]
    # Point directory sector to itself in the FAT to force a cycle.
    struct.pack_into("<I", cyclic, (fat_sid + 1) * 512 + first_dir * 4, first_dir)
    with pytest.raises(ValueError, match="Cyclic"):
        doc_bytes_to_markdown(bytes(cyclic))


async def test_bytes_to_markdown_still_rejects_ole2_doc_by_default():
    valid_doc = _simple_word_doc([("Art. 1º Norma em Word 97.\r", True)])
    http = HttpClient()
    with pytest.raises(ValueError, match="Legacy Word"):
        await bytes_to_markdown(
            valid_doc, "application/msword", "https://example.org/lei.doc", http
        )


def test_doc_bytes_to_markdown_blocks_difat_and_piece_table_amplification():
    valid = _simple_word_doc([("Art. 1º Texto normal.\r", True)])

    # 1. Duplicate FAT sector IDs in header DIFAT are rejected immediately.
    dup_header = bytearray(valid)
    fat_sid = struct.unpack_from("<I", dup_header, 0x4C)[0]
    struct.pack_into("<I", dup_header, 0x4C + 4, fat_sid)
    struct.pack_into("<I", dup_header, 0x2C, 2)
    with pytest.raises(ValueError, match="Duplicate OLE2 FAT sector"):
        doc_bytes_to_markdown(bytes(dup_header))

    # 2. Duplicate FAT sector IDs inside a DIFAT chain are rejected.
    valid_difat = _simple_word_doc(
        [("Art. 1º Documento com DIFAT.\r", True)], use_difat=True
    )
    dup_difat = bytearray(valid_difat)
    difat_sid = struct.unpack_from("<I", dup_difat, 0x44)[0]
    difat_off = (difat_sid + 1) * 512
    first_fat_in_difat = struct.unpack_from("<I", dup_difat, difat_off)[0]
    struct.pack_into("<I", dup_difat, difat_off + 4, first_fat_in_difat)
    struct.pack_into("<I", dup_difat, 0x2C, 2)
    with pytest.raises(ValueError, match="Duplicate OLE2 FAT sector"):
        doc_bytes_to_markdown(bytes(dup_difat))

    # 3. Distinct FAT sector IDs exceeding len(data) // sector_size are rejected.
    excess_fat = bytearray(valid)
    max_sectors = len(excess_fat) // 512
    assert max_sectors < 109
    for idx in range(max_sectors + 1):
        struct.pack_into("<I", excess_fat, 0x4C + idx * 4, idx)
    struct.pack_into("<I", excess_fat, 0x2C, max_sectors + 1)
    with pytest.raises(ValueError, match="exceeds file size"):
        doc_bytes_to_markdown(bytes(excess_fat))

    # 4. Crafted overlapping PlcPcd piece table amplifying small WordDocument is rejected.
    base_chunk = b"A" * 500
    word_doc = bytearray(0x0200 + len(base_chunk))
    struct.pack_into("<H", word_doc, 0x0000, 0xA5EC)
    struct.pack_into("<H", word_doc, 0x000A, 0x0200)  # 1Table
    word_doc[0x0200 : 0x0200 + len(base_chunk)] = base_chunk
    n_pieces = 100
    total_amplified_chars = n_pieces * len(base_chunk)  # 50,000 >> len(word_doc) * 2
    struct.pack_into("<I", word_doc, 0x004C, total_amplified_chars)
    cps = [i * len(base_chunk) for i in range(n_pieces + 1)]
    fc_compressed = (0x0200 * 2) | 0x40000000
    pcds = b"".join(struct.pack("<H I H", 0, fc_compressed, 0) for _ in range(n_pieces))
    plcpcd = struct.pack(f"<{n_pieces + 1}I", *cps) + pcds
    table_stream = b"\x02" + struct.pack("<I", len(plcpcd)) + plcpcd
    struct.pack_into("<II", word_doc, 0x01A2, 0, len(table_stream))
    crafted_doc = _build_ole2_compound(
        [
            {
                "name": "WordDocument",
                "obj_type": 2,
                "data": bytes(word_doc),
                "right_sid": 2,
            },
            {"name": "1Table", "obj_type": 2, "data": table_stream},
        ],
        mini_stream_cutoff=0,
    )
    with pytest.raises(ValueError, match="exceeds safe maximum"):
        doc_bytes_to_markdown(crafted_doc)

    # 5. Truncated MiniStream tail (chunk shorter than mini_size) raises cleanly instead of
    # over-counting total += mini_size.
    mini_doc = bytearray(
        _simple_word_doc([("Art. 1º MiniStream.\r", True)], mini_stream_cutoff=4096)
    )
    first_dir = struct.unpack_from("<I", mini_doc, 0x30)[0]
    root_dir_off = (first_dir + 1) * 512
    orig_root_size = struct.unpack_from("<I", mini_doc, root_dir_off + 0x78)[0]
    # Shrink Root Entry's MiniStream size so the final mini-sector read is partial (< 64B).
    assert orig_root_size > 100
    struct.pack_into("<I", mini_doc, root_dir_off + 0x78, 90)
    with pytest.raises(ValueError, match="Truncated OLE2"):
        doc_bytes_to_markdown(bytes(mini_doc))


def test_sniff_extension_bounds_mimetype_reads_and_handles_corrupt_or_encrypted_zips():
    import io
    import tracemalloc
    import zipfile

    from legisbr.core.convert import sniff_extension

    # 1. Valid ODT identified by streamed mimetype head.
    odt_buf = io.BytesIO()
    with zipfile.ZipFile(odt_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", b"application/vnd.oasis.opendocument.text")
    assert sniff_extension(odt_buf.getvalue()) == ".odt"

    # 2. Deflate ZIP bomb in `mimetype` (20 MiB zeros -> ~20 KB compressed) never expands
    #    the full entry in memory before checking the 128-byte prefix.
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", b"\x00" * (20 * 1024 * 1024))
    bomb = bomb_buf.getvalue()
    tracemalloc.start()
    try:
        assert sniff_extension(bomb) == ".zip"
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024 * 1024

    # 3. Corrupted deflate stream in `mimetype` returns ".zip" instead of raising zlib.error.
    corrupt_buf = io.BytesIO()
    with zipfile.ZipFile(corrupt_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", b"A" * 1000)
    corrupt = bytearray(corrupt_buf.getvalue())
    corrupt[40] ^= 0xFF
    corrupt[41] ^= 0xFF
    assert sniff_extension(bytes(corrupt)) == ".zip"

    # 4. Encrypted `mimetype` entry returns ".zip" instead of raising RuntimeError.
    enc_buf = io.BytesIO()
    with zipfile.ZipFile(enc_buf, "w") as zf:
        zf.writestr("mimetype", b"application/vnd.oasis.opendocument.text")
    enc = bytearray(enc_buf.getvalue())
    enc[6] |= 1
    cd_off = enc.find(b"PK\x01\x02")
    enc[cd_off + 8] |= 1
    assert sniff_extension(bytes(enc)) == ".zip"


def test_doc_bytes_to_markdown_empty_middle_leading_cells_and_stray_bel():
    # 1. Empty middle cell in a 3-column table stays aligned on one row.
    mid_empty = (
        "Cargo\x07Simbolo\x07Valor\x07\x07"
        "Diretor\x07\x07R$ 5.000\x07\x07"
        "Art. 2º Vigência imediata.\r"
    )
    md_mid = doc_bytes_to_markdown(_simple_word_doc([(mid_empty, False)]))
    assert (
        "| Cargo | Simbolo | Valor |\n| --- | --- | --- |\n| Diretor |  | R$ 5.000 |"
        in md_mid
    )
    assert "Art. 2º Vigência imediata." in md_mid

    # 2. Empty leading cell on row 2 preserves 2-column width (never shifts to 3 columns).
    lead_empty = "Col1\x07Col2\x07\x07\x07Val2\x07\x07"
    md_lead = doc_bytes_to_markdown(_simple_word_doc([(lead_empty, True)]))
    assert "| Col1 | Col2 |\n| --- | --- |\n|  | Val2 |" in md_lead

    # 3. Unterminated stray \x07 in prose does not collapse subsequent paragraphs.
    stray_only = (
        "Art. 1º Texto com \x07 marcador isolado.\r"
        "Art. 2º Próximo artigo preservado.\r"
        "Art. 3º Artigo final.\r"
    )
    md_stray = doc_bytes_to_markdown(_simple_word_doc([(stray_only, False)]))
    assert md_stray == (
        "Art. 1º Texto com marcador isolado.\n"
        "Art. 2º Próximo artigo preservado.\n"
        "Art. 3º Artigo final."
    )

    # 4. Stray \x07 followed by blank-line prose and a real table preserves both.
    stray_before_table = (
        "Art. 1º Aviso \x07 isolado.\r\r"
        "Art. 2º Tabela abaixo:\r"
        "A\x07B\x07\x071\x072\x07\x07"
    )
    md_both = doc_bytes_to_markdown(_simple_word_doc([(stray_before_table, False)]))
    assert "Art. 1º Aviso isolado." in md_both
    assert "Art. 2º Tabela abaixo:" in md_both
    assert "| A | B |\n| --- | --- |\n| 1 | 2 |" in md_both


async def test_bytes_to_markdown_bounds_html_image_fetches_with_max_bytes():
    from unittest.mock import AsyncMock

    from legisbr.core.http import Response
    from legisbr.core.images import DEFAULT_MAX_IMAGE_BYTES

    png = b"\x89PNG\r\n\x1a\n" + b"X" * 120
    http = HttpClient()
    http.request = AsyncMock(
        return_value=Response(
            "https://example.org/img.png", 200, {"Content-Type": "image/png"}, png
        )
    )
    md = await bytes_to_markdown(
        b'<html><body><p>Art. 1o</p><img src="/img.png"></body></html>',
        "text/html",
        "https://example.org/lei.html",
        http,
    )
    assert "data:image/png;base64," in md
    http.request.assert_awaited_once_with(
        "https://example.org/img.png", max_bytes=DEFAULT_MAX_IMAGE_BYTES
    )


def test_strip_boilerplate_preserves_short_norms_inside_div_containers():
    from bs4 import BeautifulSoup

    from legisbr.core.convert import clean_norm_soup

    # 1. Short (<300 char) norm with Art. 1º wrapped in a <div> alongside a disclaimer <p>.
    short_with_art = (
        '<html><body><div class="norm-body">'
        "<p>LEI Nº 123/2024. Art. 1º Fica revogada a Lei nº 100/2020. "
        "Art. 2º Esta Lei entra em vigor na data de sua publicação.</p>"
        "<p>Este texto não substitui o publicado no Diário Oficial do Estado.</p>"
        "</div></body></html>"
    )
    soup1 = clean_norm_soup(BeautifulSoup(short_with_art, "lxml"))
    text1 = soup1.get_text(" ", strip=True)
    assert "LEI Nº 123/2024" in text1
    assert "Art. 1º Fica revogada" in text1
    assert "não substitui" not in text1

    # 2. Short (<300 char) norm WITHOUT Art. (e.g. exoneration decree) inside a <div> + disclaimer <p>.
    short_no_art = (
        '<div class="norm-body">'
        "<p>DECRETO Nº 50/2024. Exonera Fulano de Tal do cargo de Diretor.</p>"
        "<p>Este texto não substitui o publicado no DOE.</p>"
        "</div>"
    )
    soup2 = clean_norm_soup(BeautifulSoup(short_no_art, "lxml"))
    text2 = soup2.get_text(" ", strip=True)
    assert "Exonera Fulano de Tal" in text2
    assert "não substitui" not in text2

    # 3. Short norm with unwrapped disclaimer text node inside <div> must NOT destroy operative text.
    unwrapped = (
        '<div class="norm-body">'
        "Art. 1º Fica revogada a Portaria nº 9/2021.<br/>"
        "Este texto não substitui o publicado no Diário Oficial."
        "</div>"
    )
    soup3 = clean_norm_soup(BeautifulSoup(unwrapped, "lxml"))
    assert "Art. 1º Fica revogada" in soup3.get_text(" ", strip=True)

    # 4. Standalone disclaimer container without operative text is still removed.
    standalone = (
        "<div>"
        "<p>Art. 1º Norma preservada.</p>"
        '<div class="rodape"><span>Este texto não substitui</span><span> o publicado.</span></div>'
        "</div>"
    )
    soup4 = clean_norm_soup(BeautifulSoup(standalone, "lxml"))
    text4 = soup4.get_text(" ", strip=True)
    assert "Art. 1º Norma preservada." in text4
    assert "não substitui" not in text4


async def test_bytes_to_markdown_blocks_docx_zip_bombs_and_forged_headers(monkeypatch):
    import io
    import tracemalloc
    import zipfile

    import legisbr.core.convert as convert_mod

    def _make_docx_zip(
        document_body: str,
        *,
        extra_files: dict[str, bytes] | None = None,
        compression: int = zipfile.ZIP_DEFLATED,
    ) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=compression) as zf:
            zf.writestr(
                "[Content_Types].xml",
                '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
            )
            zf.writestr(
                "_rels/.rels",
                '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
            )
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f"<w:body><w:p><w:r><w:t>{document_body}</w:t></w:r></w:p></w:body></w:document>",
            )
            for name, payload in (extra_files or {}).items():
                zf.writestr(name, payload)
        return buf.getvalue()

    # 1. Declared uncompressed size exceeding default 64 MiB limit is rejected with tiny RAM.
    bomb_70m = _make_docx_zip(
        "A" * 100, extra_files={"word/media/pad.bin": b"\x00" * (70 * 1024 * 1024)}
    )
    assert len(bomb_70m) < 200_000
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="uncompressed size"):
            await bytes_to_markdown(
                bomb_70m,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "https://example.org/bomb.docx",
                None,  # type: ignore[arg-type]
            )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * 1024 * 1024

    # 2. Forged ZIP header claiming small file_size while deflate stream is 2 MiB is rejected
    #    before mammoth runs (either by the cumulative read cap or BadZipFile CRC check).
    monkeypatch.setattr(convert_mod, "_MAX_DOCX_UNCOMPRESSED_BYTES", 512 * 1024)
    forged_raw = bytearray(
        _make_docx_zip(
            "Art. 1o", extra_files={"word/media/bomb.bin": b"\x00" * (2 * 1024 * 1024)}
        )
    )
    name_bytes = b"word/media/bomb.bin"
    lfh_name_pos = forged_raw.find(name_bytes)
    assert lfh_name_pos > 30
    lfh_pos = lfh_name_pos - 30
    assert forged_raw[lfh_pos : lfh_pos + 4] == b"PK\x03\x04"
    struct.pack_into("<I", forged_raw, lfh_pos + 22, 16)
    cdh_name_pos = forged_raw.find(name_bytes, lfh_name_pos + len(name_bytes))
    assert cdh_name_pos > 46
    cdh_pos = cdh_name_pos - 46
    assert forged_raw[cdh_pos : cdh_pos + 4] == b"PK\x01\x02"
    struct.pack_into("<I", forged_raw, cdh_pos + 24, 16)

    with pytest.raises(
        ValueError, match=r"decompressed size exceeds limit|Invalid or corrupt DOCX"
    ):
        await bytes_to_markdown(
            bytes(forged_raw),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "https://example.org/forged.docx",
            None,  # type: ignore[arg-type]
        )

    # 3. Direct cumulative decompressed-read cap enforcement (independent of stdlib ZipExtFile).
    class _LyingZipFile:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def infolist(self):
            info = zipfile.ZipInfo("word/document.xml")
            info.file_size = 16  # Lies about uncompressed size
            return [info]

        def open(self, info, mode="r"):
            return io.BytesIO(b"A" * (1024 * 1024))  # Actually streams 1 MiB

    with monkeypatch.context() as mp:
        mp.setattr(convert_mod.zipfile, "ZipFile", _LyingZipFile)
        with pytest.raises(ValueError, match="decompressed size exceeds limit"):
            convert_mod._validate_docx_archive(
                b"PK\x03\x04fake", max_uncompressed_bytes=128 * 1024
            )

    # 4. Excessive entry count is rejected before decompression.
    monkeypatch.setattr(convert_mod, "_MAX_DOCX_ENTRIES", 5)
    many_entries = _make_docx_zip(
        "Art. 1o", extra_files={f"word/extra_{i}.xml": b"<x/>" for i in range(6)}
    )
    with pytest.raises(ValueError, match="entry count"):
        await bytes_to_markdown(
            many_entries,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "https://example.org/many.docx",
            None,  # type: ignore[arg-type]
        )


def test_doc_bytes_to_markdown_soft_break_col1_empty_row1_and_merged_title_row():
    # 1. Shift+Enter (\x0b) inside Column 1 stays in the cell instead of splitting the table,
    #    while prose \x0b outside tables still turns into a newline.
    col1_soft_break = (
        "Art. 1º Linha A\x0bLinha B.\r"
        "Cargo\x07Valor\x07\x07"
        "Analista\x0bNível I\x07R$ 5.000,00\x07\x07"
    )
    md1 = doc_bytes_to_markdown(_simple_word_doc([(col1_soft_break, False)]))
    assert "Art. 1º Linha A\nLinha B." in md1
    assert "| Cargo | Valor |\n| --- | --- |\n| Analista Nível I | R$ 5.000,00 |" in md1

    # 2. Empty trailing cell on Row 1 does not shift Row 2 columns right.
    row1_trailing_empty = "Col1\x07Col2\x07\x07\x07A\x07B\x07C\x07\x07"
    md2 = doc_bytes_to_markdown(_simple_word_doc([(row1_trailing_empty, True)]))
    assert "| Col1 | Col2 |  |\n| --- | --- | --- |\n| A | B | C |" in md2

    # 3. Empty middle cell on Row 1 keeps Row 1 aligned with Row 2.
    row1_middle_empty = "Grupo\x07\x07Total\x07\x07Sul\x07A\x07100\x07\x07"
    md3 = doc_bytes_to_markdown(_simple_word_doc([(row1_middle_empty, True)]))
    assert "| Grupo |  | Total |\n| --- | --- | --- |\n| Sul | A | 100 |" in md3

    # 4. Merged 1-cell title row allows expected_cols to grow so later empty middle cells stay aligned.
    merged_title = "TABELA I\x07\x07Col1\x07Col2\x07Col3\x07\x07A\x07\x07C\x07\x07"
    md4 = doc_bytes_to_markdown(_simple_word_doc([(merged_title, True)]))
    assert (
        "| TABELA I |  |  |\n| --- | --- | --- |\n| Col1 | Col2 | Col3 |\n| A |  | C |"
    ) in md4


def test_clean_md_tag_and_clean_markdown_strip_whitespace_padded_fences():
    from legisbr.core._markdown import clean_markdown_core, clean_md_tag
    from legisbr.core.convert import clean_markdown

    padded_md = "\n  ```markdown\nArt. 1º Norma estadual.\n```\n  "
    padded_short = "\n```md\nArt. 2º Disposição final.\n```\n"
    assert clean_md_tag(padded_md) == "Art. 1º Norma estadual."
    assert clean_markdown_core(padded_md) == "Art. 1º Norma estadual."
    assert clean_markdown(padded_short) == "Art. 2º Disposição final."


async def test_empty_pre_and_empty_code_fences_stripped_preserving_content_and_images():
    from unittest.mock import AsyncMock

    from bs4 import BeautifulSoup

    from legisbr.core._markdown import clean_markdown_core
    from legisbr.core.convert import clean_markdown, clean_norm_soup, html_to_markdown

    # 1. Word-exported empty/NBSP/comment-only <pre> tags (e.g. CE 15111.htm, AC empty <pre>)
    #    produce zero empty code fences while preserving non-empty <pre> blocks and images.
    b64_img = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    html = (
        "<pre style='text-align:center'><b><span>LEI N.º 15.111, DE 02.01.12</span></b></pre>"
        "<pre style='text-align:justify'><span style='font-family:Verdana'>&nbsp;</span></pre>"
        "<pre style='text-align:right'><b><span>&#160;</span></b></pre>"
        "<pre><!-- comment --><span>&nbsp;</span></pre>"
        "<pre style='text-align:center;'></pre>"
        "<pre>   \n\t  </pre>"
        "<pre>O GOVERNADOR DO ESTADO.\nArt. 1º Texto preservado.</pre>"
        f'<p><img src="{b64_img}" alt="brasao"></p>'
    )
    md = await html_to_markdown(html, "https://example.org/15111.htm", AsyncMock())
    assert "LEI N.º 15.111, DE 02.01.12" in md
    assert "O GOVERNADOR DO ESTADO.\nArt. 1º Texto preservado." in md
    assert f"![brasao]({b64_img})" in md
    # Exactly two non-empty fenced blocks (4 fence markers total), zero empty blocks.
    assert md.count("```") == 4
    assert "```\n \n```" not in md
    assert "```\n```" not in md

    # 2. clean_norm_soup strips empty <pre> tags while keeping <pre> containing text or <img>.
    soup = BeautifulSoup(
        "<pre><span>&nbsp;</span></pre>"
        "<pre></pre>"
        "<pre>TIÃO VIANA\nGovernador</pre>"
        f'<pre><img src="{b64_img}" alt="selo"></pre>',
        "lxml",
    )
    clean_norm_soup(soup)
    remaining_pres = soup.find_all("pre")
    assert len(remaining_pres) == 2
    assert "TIÃO VIANA" in remaining_pres[0].get_text()
    assert remaining_pres[1].find("img") is not None

    # 3. clean_markdown / clean_markdown_core strips empty fenced code blocks without
    #    cross-matching back-to-back non-empty blocks, unclosed fences, or base64 images.
    md_with_empty = (
        f"![brasao]({b64_img})\n\n"
        "```\nLEI N.º 15.111\n```\n\n"
        "```\n \n```\n\n"
        "```\n\u00a0\n```\n\n"
        "```text\n\n```\n\n"
        "```\nArt. 1º Texto real.\n```"
    )
    cleaned = clean_markdown(md_with_empty)
    assert cleaned == (
        f"![brasao]({b64_img})\n\n"
        "```\nLEI N.º 15.111\n```\n\n"
        "```\nArt. 1º Texto real.\n```"
    )
    # Consecutive non-empty fenced blocks must remain untouched.
    consecutive = "```\nBloco 1\n```\n\n```\nBloco 2\n```"
    assert clean_markdown_core(consecutive) == consecutive
    # Unclosed fence preserves all subsequent text.
    unclosed = "Art. 1º\n\n```\n3.3. 90 100 995.997\nTOTAL"
    assert clean_markdown_core(unclosed) == unclosed
