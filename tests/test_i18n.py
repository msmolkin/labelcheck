"""23-locale catalog parity, statutory English preservation, and locale routes."""

from pathlib import Path

from app.i18n import (
    STATUTE_PREFIX,
    active_locales,
    catalog,
    locale_meta,
    placeholders,
    render_page,
)

ROOT = Path(__file__).resolve().parents[1]
I18N = ROOT / "static" / "i18n"
CSS = (ROOT / "static" / "app.css").read_text(encoding="utf-8")


def test_twenty_three_locales_are_registered():
    codes = active_locales()
    assert codes[0] == "en"
    assert len(codes) == 23
    assert set(codes) == {
        "en",
        "es",
        "es-MX",
        "pt-BR",
        "fr",
        "de",
        "it",
        "nl",
        "ja",
        "ko",
        "zh-Hans",
        "zh-Hant",
        "ru",
        "uk",
        "pl",
        "tr",
        "ar",
        "he",
        "hi",
        "id",
        "vi",
        "th",
        "my",
    }
    assert locale_meta("ar")["dir"] == "rtl"
    assert locale_meta("he")["dir"] == "rtl"
    assert locale_meta("zh-Hant")["native"] == "繁體中文"
    assert locale_meta("my")["native"] == "မြန်မာ"


def test_every_locale_catalog_matches_english_keys_and_placeholders():
    english = catalog("en")
    assert english["capability"].count(STATUTE_PREFIX) == 1
    for code in active_locales():
        path = I18N / f"{code}.json"
        assert path.is_file(), f"missing catalog {path.name}"
        strings = catalog(code)
        assert set(strings) == set(english), f"{code} key mismatch"
        for key, source in english.items():
            value = strings[key]
            assert value.strip(), f"{code}.{key} is empty"
            assert placeholders(value) == placeholders(source), f"{code}.{key} placeholders"
        assert STATUTE_PREFIX in strings["capability"], f"{code} dropped the statutory prefix"
        assert "GOVERNMENT WARNING" in strings["statute_note"]
        assert "27 CFR" in strings["lede"] or "27 CFR" in strings["capability"]


def test_taiwan_catalog_uses_traditional_compliance_terms():
    strings = catalog("zh-Hant")
    blob = " ".join(strings.values())
    for term in ("酒類標示", "合規檢查", "酒精濃度"):
        assert term in blob, f"zh-Hant is missing {term}"
    for banned in ("软件", "数据", "视频", "设置", "默认"):
        assert banned not in blob, f"zh-Hant contains mainland term {banned}"


def test_css_covers_rtl_logical_properties_and_burmese_line_height():
    assert "inset-inline-start" in CSS
    assert "border-inline-start" in CSS
    assert "padding-inline-end" in CSS
    assert "text-align: start" in CSS
    assert 'html[lang="my"]' in CSS
    assert "line-height: 1.65" in CSS
    assert "unicode-bidi: isolate" in CSS


def test_rendered_pages_carry_hreflang_rtl_and_the_language_switcher():
    english = render_page("index.html", "en")
    assert 'hreflang="x-default"' in english
    assert 'hreflang="zh-Hant"' in english
    assert 'id="lang-select"' in english
    assert "GOVERNMENT WARNING:" in english
    arabic = render_page("index.html", "ar")
    assert 'lang="ar"' in arabic
    assert 'dir="rtl"' in arabic
    hebrew = render_page("index.html", "he")
    assert 'dir="rtl"' in hebrew
    burmese = render_page("index.html", "my")
    assert 'lang="my"' in burmese
    taiwan = render_page("index.html", "zh-Hant")
    assert 'lang="zh-Hant"' in taiwan
