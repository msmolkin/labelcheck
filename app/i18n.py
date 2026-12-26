"""Locale catalogs and HTML rendering for the 23 shipped interface languages.

The OCR engine still checks the English 27 CFR Part 16 statement. Catalogs translate
the interface only. Statutory English is preserved verbatim wherever the UI quotes it.
"""

from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
I18N_DIR = STATIC_DIR / "i18n"
SITE = "https://labelcheck.apps.smolkin.org"
PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
STATUTE_PREFIX = "GOVERNMENT WARNING:"

_TAG_I18N = re.compile(
    r"<(?P<tag>[a-zA-Z][\w:-]*)(?P<before>[^>]*?)\sdata-i18n=\"(?P<key>[^\"]+)\""
    r"(?P<after>[^>]*)>(?P<body>.*?)</(?P=tag)>",
    re.DOTALL,
)
_ATTR_I18N = re.compile(
    r"\sdata-i18n-(?P<attr>content|aria-label|title|alt|placeholder)=\"(?P<key>[^\"]+)\""
)


@lru_cache(maxsize=1)
def locale_registry() -> dict:
    return json.loads((I18N_DIR / "locales.json").read_text(encoding="utf-8"))


def active_locales() -> list[str]:
    return list(locale_registry()["active"])


def locale_meta(code: str) -> dict:
    for item in locale_registry()["locales"]:
        if item["code"] == code:
            return item
    raise KeyError(code)


def canonical_locale(raw: str | None) -> str | None:
    if not raw:
        return None
    wanted = raw.strip()
    for code in active_locales():
        if code.lower() == wanted.lower():
            return code
    return None


@lru_cache(maxsize=32)
def catalog(code: str) -> dict[str, str]:
    path = I18N_DIR / f"{code}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not an object")
    return {str(k): str(v) for k, v in data.items()}


def locale_path(code: str) -> str:
    return "/" if code == "en" else f"/{code}/"


def locale_url(code: str) -> str:
    return SITE + locale_path(code)


def hreflang_tags() -> str:
    lines = []
    for code in active_locales():
        meta = locale_meta(code)
        href = html.escape(locale_url(code), quote=True)
        lang = html.escape(meta["hreflang"], quote=True)
        lines.append(f'<link rel="alternate" hreflang="{lang}" href="{href}" />')
    default = html.escape(locale_url("en"), quote=True)
    lines.append(f'<link rel="alternate" hreflang="x-default" href="{default}" />')
    return "\n    ".join(lines)


def switcher_html(current: str, catalog_strings: dict[str, str]) -> str:
    label = html.escape(catalog_strings["language"])
    options = []
    for code in active_locales():
        meta = locale_meta(code)
        selected = " selected" if code == current else ""
        href = html.escape(locale_path(code), quote=True)
        name = html.escape(meta["native"])
        options.append(f'<option value="{href}"{selected}>{name}</option>')
    globe = (
        '<svg class="lang-globe" viewBox="0 0 24 24" width="20" height="20" '
        'aria-hidden="true" focusable="false">'
        '<circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.8"/>'
        '<path d="M3 12h18M12 3c3 3.2 3 14.8 0 18M12 3c-3 3.2-3 14.8 0 18" '
        'fill="none" stroke="currentColor" stroke-width="1.8"/>'
        "</svg>"
    )
    return (
        f'<div class="lang-switch">'
        f"{globe}"
        f'<label class="visually-hidden" for="lang-select">{label}</label>'
        f'<select id="lang-select" aria-label="{label}">' + "".join(options) + "</select></div>"
    )


def _fill_attrs(markup: str, strings: dict[str, str]) -> str:
    def repl_tag(match: re.Match[str]) -> str:
        tag = match.group(0)
        attr_match = _ATTR_I18N.search(tag)
        if not attr_match:
            return tag
        attr = attr_match.group("attr")
        key = attr_match.group("key")
        value = html.escape(strings[key], quote=True)
        if re.search(rf'\s{attr}="[^"]*"', tag):
            return re.sub(rf'\s{attr}="[^"]*"', f' {attr}="{value}"', tag, count=1)
        return tag[:-1] + f' {attr}="{value}">'

    pattern = r"<[^>]+data-i18n-(?:content|aria-label|title|alt|placeholder)=\"[^\"]+\"[^>]*>"
    return re.sub(pattern, repl_tag, markup)


def apply_catalog(markup: str, strings: dict[str, str]) -> str:
    def repl(match: re.Match[str]) -> str:
        key = match.group("key")
        body = html.escape(strings[key])
        tag = match.group("tag")
        before = match.group("before")
        after = match.group("after")
        open_tag = f'<{tag}{before} data-i18n="{key}"{after}>'
        return f"{open_tag}{body}</{match.group('tag')}>"

    rendered = _TAG_I18N.sub(repl, markup)
    return _fill_attrs(rendered, strings)


def render_page(template_name: str, locale: str) -> str:
    meta = locale_meta(locale)
    strings = catalog(locale)
    source = (STATIC_DIR / template_name).read_text(encoding="utf-8")
    page = apply_catalog(source, strings)
    html_open = f'<html lang="{meta["hreflang"]}" dir="{meta["dir"]}">'
    page = page.replace('<html lang="en">', html_open, 1)
    page = page.replace("<!--HREFLANG-->", hreflang_tags())
    page = page.replace("<!--SWITCHER-->", switcher_html(locale, strings))
    canonical = html.escape(locale_url(locale), quote=True)
    page = page.replace("<!--CANONICAL-->", f'<link rel="canonical" href="{canonical}" />')
    og_locale = meta["hreflang"].replace("-", "_")
    page = page.replace("<!--OGLOCALE-->", f'<meta property="og:locale" content="{og_locale}" />')
    page = page.replace('id="home-link" href="/"', f'id="home-link" href="{locale_path(locale)}"')
    return page


def sitemap_xml() -> str:
    urls = []
    for code in active_locales():
        loc = html.escape(locale_url(code))
        links = []
        for other in active_locales():
            meta = locale_meta(other)
            links.append(
                f'    <xhtml:link rel="alternate" hreflang="{html.escape(meta["hreflang"])}" '
                f'href="{html.escape(locale_url(other))}" />'
            )
        links.append(
            '    <xhtml:link rel="alternate" hreflang="x-default" '
            f'href="{html.escape(locale_url("en"))}" />'
        )
        urls.append("  <url>\n    <loc>" + loc + "</loc>\n" + "\n".join(links) + "\n  </url>")
    body = "\n".join(urls)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        'xmlns:xhtml="http://www.w3.org/1999/xhtml">\n'
        f"{body}\n</urlset>\n"
    )


def llms_txt() -> str:
    strings = catalog("en")
    locale_lines = "\n".join(
        f"- {locale_url(code)} ({locale_meta(code)['en']})" for code in active_locales()
    )
    return (
        "# labelcheck\n\n"
        f"> {strings['meta_description']}\n\n"
        "labelcheck is a prototype that checks photographs of U.S. alcohol beverage labels "
        "against the health warning required by 27 CFR Part 16 and, when an application "
        "record is supplied, against brand, class/type, alcohol content, and net contents.\n\n"
        "The statutory warning on the physical label must remain the exact English text "
        f"beginning with {STATUTE_PREFIX} Interface translations do not change "
        "that requirement.\n\n"
        "## Locales\n\n"
        f"{locale_lines}\n\n"
        "## Machine-readable\n\n"
        f"- {SITE}/index.json\n"
        f"- {SITE}/sitemap.xml\n"
        f"- {SITE}/api/statute\n"
    )


def index_json() -> dict:
    strings = catalog("en")
    return {
        "name": "labelcheck",
        "url": SITE + "/",
        "description": strings["meta_description"],
        "statutory_warning_prefix": STATUTE_PREFIX,
        "capability": strings["capability"],
        "locales": [
            {
                "code": code,
                "native": locale_meta(code)["native"],
                "dir": locale_meta(code)["dir"],
                "url": locale_url(code),
            }
            for code in active_locales()
        ],
        "endpoints": {
            "statute": SITE + "/api/statute",
            "healthz": SITE + "/healthz",
            "sitemap": SITE + "/sitemap.xml",
            "llms": SITE + "/llms.txt",
        },
    }


def placeholders(text: str) -> tuple[str, ...]:
    return tuple(sorted(PLACEHOLDER.findall(text)))
