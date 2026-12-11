"""Unit tests for scripts/check_licenses.py SPDX and copyleft enforcement."""

from __future__ import annotations

import importlib.util
import sys
from email.message import Message
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "check_licenses.py"
_SPEC = importlib.util.spec_from_file_location("check_licenses", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
check_licenses = importlib.util.module_from_spec(_SPEC)
sys.modules["check_licenses"] = check_licenses
_SPEC.loader.exec_module(check_licenses)


class _FakeDist:
    def __init__(self, headers: list[tuple[str, str]]) -> None:
        msg = Message()
        for key, value in headers:
            msg[key] = value
        self.metadata = msg


def test_classifiers_with_copyleft_fail_closed_while_permissive_dual_preserved():
    """#33: A copyleft classifier alongside MIT must join with AND (rejected),
    while non-copyleft dual classifiers like BSD + Apache-2.0 keep OR."""
    mixed_gpl = check_licenses._extract_from_classifiers(
        [
            "License :: OSI Approved :: MIT License",
            "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        ]
    )
    assert mixed_gpl == "MIT AND GPL-3.0"
    assert check_licenses.is_allowed_core(mixed_gpl) is False
    assert check_licenses.is_allowed_extras(mixed_gpl) is False

    mixed_lgpl = check_licenses._extract_from_classifiers(
        [
            "License :: OSI Approved :: Apache Software License",
            "License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)",
        ]
    )
    assert mixed_lgpl == "Apache-2.0 AND LGPL-3.0"
    assert check_licenses.is_allowed_core(mixed_lgpl) is False
    assert check_licenses.is_allowed_extras(mixed_lgpl) is False

    # Unmapped copyleft classifier alongside MIT must also join with AND and fail.
    mixed_agpl = check_licenses._extract_from_classifiers(
        [
            "License :: OSI Approved :: MIT License",
            "License :: OSI Approved :: GNU Affero General Public License v3",
        ]
    )
    assert mixed_agpl == "MIT AND AGPL-3.0"
    assert check_licenses.is_allowed_core(mixed_agpl) is False
    assert check_licenses.is_allowed_extras(mixed_agpl) is False

    # Permissive dual classifiers (e.g. python-dateutil: BSD + Apache-2.0) stay OR.
    dual_permissive = check_licenses._extract_from_classifiers(
        [
            "License :: OSI Approved :: BSD License",
            "License :: OSI Approved :: Apache Software License",
        ]
    )
    assert dual_permissive == "BSD OR Apache-2.0"
    assert check_licenses.is_allowed_core(dual_permissive) is True
    assert check_licenses.is_allowed_extras(dual_permissive) is True

    # MPL-2.0 is rejected in core but allowed in extras.
    mpl_only = check_licenses._extract_from_classifiers(
        ["License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)"]
    )
    assert mpl_only == "MPL-2.0"
    assert check_licenses.is_allowed_core(mpl_only) is False
    assert check_licenses.is_allowed_extras(mpl_only) is True


def test_freeform_multiline_scans_full_text_for_copyleft_before_permissive_shortcuts():
    """#33: Multi-line License text starting with MIT but appending GPL/AGPL/LGPL fails closed."""
    mit_then_gpl = (
        "MIT License\n\nPermission is hereby granted, free of charge, to any person...\n"
        + ("padding line\n" * 40)
        + "Bundled component licensed under GNU General Public License v3 (GPLv3).\n"
    )
    expr = check_licenses._extract_from_freeform(mit_then_gpl)
    assert expr == "GPL"
    assert check_licenses.is_allowed_core(expr) is False
    assert check_licenses.is_allowed_extras(expr) is False

    mit_then_agpl = (
        "MIT License\n"
        + ("x" * 500)
        + "\nAlso contains GNU Affero General Public License"
    )
    expr_agpl = check_licenses._extract_from_freeform(mit_then_agpl)
    assert expr_agpl == "AGPL"
    assert check_licenses.is_allowed_core(expr_agpl) is False
    assert check_licenses.is_allowed_extras(expr_agpl) is False

    clean_mit = (
        "MIT License\n\nPermission is hereby granted, free of charge, to any person."
    )
    assert check_licenses._extract_from_freeform(clean_mit) == "MIT"
    assert check_licenses.is_allowed_core("MIT") is True

    clean_apache = "Apache License, Version 2.0\n\nLicensed under the Apache License..."
    assert check_licenses._extract_from_freeform(clean_apache) == "Apache-2.0"


@pytest.mark.parametrize(
    ("expr", "core_ok", "extras_ok"),
    [
        ("MIT", True, True),
        ("Apache-2.0 AND MIT", True, True),
        ("(Apache-2.0 OR BSD-3-Clause) AND MIT", True, True),
        ("MIT OR GPL-3.0", True, True),
        ("MIT AND GPL-3.0", False, False),
        ("MPL-2.0", False, True),
        ("CNRI-Python", False, True),
        ("Apache-2.0 AND MPL-2.0", False, True),
        ("UNKNOWN", False, False),
        ("", False, False),
        ("Proprietary", False, False),
    ],
)
def test_spdx_expression_evaluation(expr: str, core_ok: bool, extras_ok: bool):
    assert check_licenses.is_allowed_core(expr) is core_ok
    assert check_licenses.is_allowed_extras(expr) is extras_ok


def test_resolve_license_priority_and_override():
    # Manual override wins over blank/generic metadata.
    dist_override = _FakeDist([("Name", "pypdfium2"), ("Version", "5.0.0")])
    entry = check_licenses.resolve_license(dist_override)
    assert entry.source == "override"
    assert check_licenses.is_allowed_core(entry.expression) is True

    # License-Expression wins over License and Classifier.
    dist_expr = _FakeDist(
        [
            ("Name", "sample-pkg"),
            ("Version", "1.0.0"),
            ("License-Expression", "MIT AND Apache-2.0"),
            ("License", "GPL-3.0"),
        ]
    )
    entry_expr = check_licenses.resolve_license(dist_expr)
    assert entry_expr.source == "License-Expression"
    assert entry_expr.expression == "MIT AND Apache-2.0"

    # Missing metadata resolves to UNKNOWN and fails audit.
    dist_missing = _FakeDist([("Name", "mystery"), ("Version", "0.1")])
    entry_missing = check_licenses.resolve_license(dist_missing)
    assert entry_missing.expression == "UNKNOWN"
    assert check_licenses.is_allowed_extras(entry_missing.expression) is False


def test_colorama_manual_override_resolves_generic_bsd_classifier():
    """Windows-only colorama==0.4.6 sets only the generic BSD classifier on PyPI."""
    dist_colorama = _FakeDist(
        [
            ("Name", "colorama"),
            ("Version", "0.4.6"),
            ("Classifier", "License :: OSI Approved :: BSD License"),
        ]
    )
    entry = check_licenses.resolve_license(dist_colorama)
    assert entry == check_licenses.AuditEntry(
        name="colorama",
        version="0.4.6",
        expression="BSD-3-Clause",
        source="override",
    )
    assert check_licenses.is_allowed_core(entry.expression) is True
    assert check_licenses.is_allowed_extras(entry.expression) is True


def test_classifiers_unmapped_proprietary_and_mpl_fail_closed():
    """Unmapped License:: classifiers and MPL-2.0 must join with AND (never silently dropped or OR'd)."""
    mit_and_prop = check_licenses._extract_from_classifiers(
        [
            "License :: OSI Approved :: MIT License",
            "License :: Other/Proprietary License",
        ]
    )
    assert mit_and_prop == "MIT AND Other/Proprietary License"
    assert check_licenses.is_allowed_core(mit_and_prop) is False
    assert check_licenses.is_allowed_extras(mit_and_prop) is False

    mit_and_mpl = check_licenses._extract_from_classifiers(
        [
            "License :: OSI Approved :: MIT License",
            "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)",
        ]
    )
    assert mit_and_mpl == "MIT AND MPL-2.0"
    assert check_licenses.is_allowed_core(mit_and_mpl) is False
    assert check_licenses.is_allowed_extras(mit_and_mpl) is True

    # Generic approval umbrella classifiers alongside a real permissive license stay clean;
    # umbrella-only classifiers resolve to None (-> UNKNOWN, failing closed).
    dfsg_and_mit = check_licenses._extract_from_classifiers(
        [
            "License :: DFSG approved",
            "License :: OSI Approved :: MIT License",
        ]
    )
    assert dfsg_and_mit == "MIT"
    assert (
        check_licenses._extract_from_classifiers(["License :: DFSG approved"]) is None
    )


def test_license_expression_beats_manual_override():
    """PEP 639 License-Expression must override MANUAL_OVERRIDES if a package re-licenses."""
    relicensed = _FakeDist(
        [
            ("Name", "cobble"),
            ("Version", "9.9.9"),
            ("License-Expression", "GPL-3.0-only"),
        ]
    )
    entry = check_licenses.resolve_license(relicensed)
    assert entry.source == "License-Expression"
    assert entry.expression == "GPL-3.0-only"
    assert check_licenses.is_allowed_core(entry.expression) is False
    assert check_licenses.is_allowed_extras(entry.expression) is False

    # Missing or UNKNOWN License-Expression still falls back to MANUAL_OVERRIDES.
    unknown_expr = _FakeDist(
        [
            ("Name", "cobble"),
            ("Version", "0.1.4"),
            ("License-Expression", "UNKNOWN"),
            ("Classifier", "License :: OSI Approved :: BSD License"),
        ]
    )
    fallback = check_licenses.resolve_license(unknown_expr)
    assert fallback.source == "override"
    assert fallback.expression == "BSD-2-Clause"


def test_resolve_license_cross_checks_license_and_classifiers():
    """Neither a permissive Classifier nor a short License field may mask restrictive signals."""
    # Long multi-line License containing GPLv3 must not be bypassed by an MIT classifier.
    long_mit_plus_gpl = _FakeDist(
        [
            ("Name", "sneaky-long"),
            ("Version", "1.0.0"),
            (
                "License",
                "MIT License\n" + ("x" * 150) + "\nGNU General Public License v3",
            ),
            ("Classifier", "License :: OSI Approved :: MIT License"),
        ]
    )
    entry_long = check_licenses.resolve_license(long_mit_plus_gpl)
    assert check_licenses.is_allowed_core(entry_long.expression) is False
    assert check_licenses.is_allowed_extras(entry_long.expression) is False

    # Long License containing Proprietary text must fail closed even with MIT classifier.
    long_prop = _FakeDist(
        [
            ("Name", "sneaky-prop"),
            ("Version", "1.0.0"),
            (
                "License",
                "MIT License\n" + ("x" * 150) + "\nParts are Proprietary software.",
            ),
            ("Classifier", "License :: OSI Approved :: MIT License"),
        ]
    )
    entry_prop = check_licenses.resolve_license(long_prop)
    assert check_licenses.is_allowed_core(entry_prop.expression) is False
    assert check_licenses.is_allowed_extras(entry_prop.expression) is False

    # Long MPL-2.0 License alongside MPL-2.0 + GPLv3 classifiers must preserve GPLv3 and fail extras.
    long_mpl_plus_gpl_clf = _FakeDist(
        [
            ("Name", "sneaky-long-mpl-gpl"),
            ("Version", "1.0.0"),
            (
                "License",
                "Mozilla Public License Version 2.0\n" + ("x" * 150),
            ),
            (
                "Classifier",
                "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)",
            ),
            (
                "Classifier",
                "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
            ),
        ]
    )
    entry_long_mpl_gpl = check_licenses.resolve_license(long_mpl_plus_gpl_clf)
    assert entry_long_mpl_gpl.expression == "MPL-2.0 AND GPL-3.0"
    assert entry_long_mpl_gpl.source == "License+Classifier"
    assert check_licenses.is_allowed_core(entry_long_mpl_gpl.expression) is False
    assert check_licenses.is_allowed_extras(entry_long_mpl_gpl.expression) is False

    # Short permissive License must not ignore GPL/Proprietary/MPL classifiers.
    short_with_gpl_clf = _FakeDist(
        [
            ("Name", "sneaky-short-gpl"),
            ("Version", "1.0.0"),
            ("License", "MIT"),
            (
                "Classifier",
                "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
            ),
        ]
    )
    entry_short_gpl = check_licenses.resolve_license(short_with_gpl_clf)
    assert entry_short_gpl.expression == "MIT AND GPL-3.0"
    assert check_licenses.is_allowed_core(entry_short_gpl.expression) is False
    assert check_licenses.is_allowed_extras(entry_short_gpl.expression) is False

    short_with_prop_clf = _FakeDist(
        [
            ("Name", "sneaky-short-prop"),
            ("Version", "1.0.0"),
            ("License", "MIT"),
            ("Classifier", "License :: Other/Proprietary License"),
        ]
    )
    entry_short_prop = check_licenses.resolve_license(short_with_prop_clf)
    assert check_licenses.is_allowed_core(entry_short_prop.expression) is False
    assert check_licenses.is_allowed_extras(entry_short_prop.expression) is False

    short_with_mpl_clf = _FakeDist(
        [
            ("Name", "mixed-mpl"),
            ("Version", "1.0.0"),
            ("License", "MIT"),
            (
                "Classifier",
                "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)",
            ),
        ]
    )
    entry_short_mpl = check_licenses.resolve_license(short_with_mpl_clf)
    assert entry_short_mpl.expression == "MIT AND MPL-2.0"
    assert check_licenses.is_allowed_core(entry_short_mpl.expression) is False
    assert check_licenses.is_allowed_extras(entry_short_mpl.expression) is True

    # Specific BSD-3-Clause in License alongside generic PyPI BSD classifier stays allowed.
    bsd_with_generic_clf = _FakeDist(
        [
            ("Name", "clean-bsd"),
            ("Version", "1.0.0"),
            ("License", "BSD-3-Clause"),
            ("Classifier", "License :: OSI Approved :: BSD License"),
        ]
    )
    entry_bsd = check_licenses.resolve_license(bsd_with_generic_clf)
    assert entry_bsd.expression == "BSD-3-Clause"
    assert check_licenses.is_allowed_core(entry_bsd.expression) is True

    # Dual permissive License OR with an undeclared GPL classifier must still fail closed.
    dual_with_gpl_clf = _FakeDist(
        [
            ("Name", "sneaky-dual"),
            ("Version", "1.0.0"),
            ("License", "MIT OR Apache-2.0"),
            (
                "Classifier",
                "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
            ),
        ]
    )
    entry_dual_gpl = check_licenses.resolve_license(dual_with_gpl_clf)
    assert check_licenses.is_allowed_core(entry_dual_gpl.expression) is False
    assert check_licenses.is_allowed_extras(entry_dual_gpl.expression) is False


def test_legacy_permissive_wheel_metadata_aliases_allowed_while_copyleft_fails_closed():
    """Legacy permissive license strings from lowest-direct wheels resolve cleanly without weakening guards."""
    # distlib 0.4.5: License: Python-2.0.1 + PSF classifier
    distlib = _FakeDist(
        [
            ("Name", "distlib"),
            ("Version", "0.4.5"),
            ("License", "Python-2.0.1"),
            (
                "Classifier",
                "License :: OSI Approved :: Python Software Foundation License",
            ),
        ]
    )
    entry_distlib = check_licenses.resolve_license(distlib)
    assert check_licenses.is_allowed_core(entry_distlib.expression) is True
    assert check_licenses.is_allowed_extras(entry_distlib.expression) is True

    # multidict 6.0.0: License: Apache 2 + Apache classifier
    multidict = _FakeDist(
        [
            ("Name", "multidict"),
            ("Version", "6.0.0"),
            ("License", "Apache 2"),
            ("Classifier", "License :: OSI Approved :: Apache Software License"),
        ]
    )
    entry_multidict = check_licenses.resolve_license(multidict)
    assert check_licenses.is_allowed_core(entry_multidict.expression) is True
    assert check_licenses.is_allowed_extras(entry_multidict.expression) is True

    # pillow 11.0.0: License: MIT-CMU + CMU License (MIT-CMU) classifier
    pillow = _FakeDist(
        [
            ("Name", "pillow"),
            ("Version", "11.0.0"),
            ("License", "MIT-CMU"),
            ("Classifier", "License :: OSI Approved :: CMU License (MIT-CMU)"),
        ]
    )
    entry_pillow = check_licenses.resolve_license(pillow)
    assert entry_pillow.expression == "MIT-CMU"
    assert check_licenses.is_allowed_core(entry_pillow.expression) is True
    assert check_licenses.is_allowed_extras(entry_pillow.expression) is True
    assert check_licenses.is_allowed_core("CMU License (MIT-CMU)") is True
    assert check_licenses.is_allowed_core("The MIT License (MIT)") is True

    # MIT-CMU paired with a copyleft classifier must still fail closed.
    sneaky_cmu = _FakeDist(
        [
            ("Name", "sneaky-cmu"),
            ("Version", "1.0.0"),
            ("License", "MIT-CMU"),
            ("Classifier", "License :: OSI Approved :: CMU License (MIT-CMU)"),
            (
                "Classifier",
                "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
            ),
        ]
    )
    entry_sneaky = check_licenses.resolve_license(sneaky_cmu)
    assert entry_sneaky.expression == "MIT-CMU AND GPL-3.0"
    assert check_licenses.is_allowed_core(entry_sneaky.expression) is False
    assert check_licenses.is_allowed_extras(entry_sneaky.expression) is False


def test_current_environment_passes_extras_license_audit():
    entries, violations = check_licenses.audit_environment(mode="extras", exclude=set())
    assert entries
    assert violations == []
