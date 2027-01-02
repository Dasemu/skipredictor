"""Infonieve scraper: station catalog and per-season daily snow reports.

The catalog is discovered from the country listing pages, so no station is
hardcoded. Daily history comes from the TSV endpoint behind the site's
"histórico de nieve" charts.
"""

from __future__ import annotations

import html
import io
import logging
import re
import time

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE = "https://www.infonieve.es"
COUNTRY_PAGES = {
    "ES": "estaciones-esqui/pais/espana/",
    "AD": "estaciones-esqui/pais/andorra/",
    "FR": "estaciones-esqui/pais/pirineo-frances/",
}
HISTORY_URL = BASE + "/estacion-esqui.historico-nieve.tsv.php"
FIRST_SEASON = 2009
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; skipredictor-research)"}
REQUEST_DELAY = 0.25

_SLUG_RE = re.compile(r'href="estacion-esqui/([a-z0-9-]+)/"')
_ID_RE = re.compile(r"historico-nieve\.div\.php\?id=(\d+)")
_COORD_RE = re.compile(r"Leaflet\.marker\(\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*\]")
_TITLE_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.S)
_ELEV_MAX_RE = re.compile(r"Cota M[áa]xima:?\s*([\d.]+)\s*m", re.I)
_ELEV_MIN_RE = re.compile(r"Cota M[íi]nima:?\s*([\d.]+)\s*m", re.I)


def _get(session: requests.Session, url: str, **params) -> str:
    for attempt in range(4):
        try:
            resp = session.get(url, params=params or None, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            time.sleep(REQUEST_DELAY)
            return resp.text
        except requests.RequestException as exc:
            if attempt == 3:
                raise
            logger.warning("Retrying %s (%s)", url, exc)
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def _text(page: str) -> str:
    page = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))


def _metres(match: re.Match | None) -> float | None:
    return float(match.group(1).replace(".", "")) if match else None


def parse_station_pages(slug: str, history_page: str, sheet_page: str) -> dict | None:
    """Extract id, name, coordinates and altitudes from a station's pages."""
    id_match = _ID_RE.search(history_page)
    if not id_match:
        return None
    coord = _COORD_RE.search(history_page) or _COORD_RE.search(sheet_page)
    title = _TITLE_RE.search(history_page)
    sheet_text = _text(sheet_page)
    name = _text(title.group(1)).strip() if title else slug
    name = re.sub(r"^(Hist[óo]rico( de nieve)?( de| en)?)\s+", "", name, flags=re.I).strip() or slug
    return {
        "slug": slug,
        "infonieve_id": int(id_match.group(1)),
        "name": name,
        "lat": float(coord.group(1)) if coord else None,
        "lon": float(coord.group(2)) if coord else None,
        "elev_min": _metres(_ELEV_MIN_RE.search(sheet_text)),
        "elev_max": _metres(_ELEV_MAX_RE.search(sheet_text)),
    }


def fetch_catalog(session: requests.Session | None = None) -> pd.DataFrame:
    """Discover every station listed for Spain, Andorra and the French Pyrenees."""
    session = session or requests.Session()
    rows = []
    for country, page in COUNTRY_PAGES.items():
        slugs = sorted(set(_SLUG_RE.findall(_get(session, f"{BASE}/{page}"))))
        logger.info("%s: %d stations listed", country, len(slugs))
        for slug in slugs:
            history = _get(session, f"{BASE}/estacion-esqui/{slug}/historico-nieve/")
            sheet = _get(session, f"{BASE}/estacion-esqui/{slug}/ficha-tecnica/")
            station = parse_station_pages(slug, history, sheet)
            if station is None:
                logger.warning("No Infonieve id found for %s; skipped", slug)
                continue
            station["country"] = country
            rows.append(station)
    return pd.DataFrame(rows).drop_duplicates("slug")


MAX_GAP_DAYS = 3


def parse_history_tsv(text: str, slug: str, season: int) -> pd.DataFrame:
    """Turn one season's TSV into status rows.

    A day is open when it reports open kilometres (or the open status), and
    closed when it carries an explicit closed status. Days with no status (empty
    or 0) are the site's way of saying "no report": before the first and after
    the last open day they mean the season is not running (closed), but a short
    run of them between two open days is a reporting gap, so it is left
    unknown (``reported = 0``) rather than counted as a closure.
    """
    if not text.strip() or "\t" not in text:
        return pd.DataFrame()
    raw = pd.read_csv(io.StringIO(text), sep="\t", dtype=str).fillna("")
    if "date" not in raw.columns or raw.empty:
        return pd.DataFrame()
    raw = raw[raw["date"].str.match(r"^\d{4}-\d{2}-\d{2}$")].drop_duplicates("date").reset_index(drop=True)

    def num(col: str) -> pd.Series:
        return pd.to_numeric(raw.get(col, ""), errors="coerce")

    km_open = num("kmopen")
    status = num("idestado")
    status = status.where(status != 0)  # 0 is "no report", same as an empty status
    is_open = (km_open > 0) | ((status == 1) & km_open.isna())
    explicit_closed = status.notna() & ~is_open
    in_file = num("closedflag").notna() | status.notna() | is_open  # future days have nothing
    silent = in_file & ~is_open & ~explicit_closed

    # Length of each run of silent days and whether open days flank it.
    run_id = (silent != silent.shift()).cumsum()
    run_len = silent.groupby(run_id).transform("size")
    prev_open = is_open.shift(1, fill_value=False).groupby(run_id).transform("first")
    next_open = is_open.shift(-1, fill_value=False).groupby(run_id).transform("last")
    gap = silent & (run_len <= MAX_GAP_DAYS) & prev_open & next_open
    reported = in_file & ~gap

    return pd.DataFrame({
        "slug": slug,
        "date": raw["date"],
        "season": season,
        "reported": reported.astype(int),
        "is_open": is_open.astype(int),
        "km_open": km_open.where(is_open, 0.0).where(reported),
        "km_total": num("kmtotal"),
        "depth_min": num("espesormin"),
        "depth_max": num("espesormax"),
        "status_code": status,
        "pistes_open": num("pistasopen").where(is_open, 0.0).where(reported),
        "pistes_total": num("pistastotal"),
        "snow_quality": raw.get("calidadnieve", "").str.strip().str.lower().replace("", None),
    })


def fetch_history(infonieve_id: int, slug: str, seasons: range,
                  session: requests.Session | None = None) -> pd.DataFrame:
    """Download daily reports for the given seasons (season = starting year)."""
    session = session or requests.Session()
    frames = []
    for season in seasons:
        text = _get(session, HISTORY_URL, id=infonieve_id, anyo=season, data="parte")
        frame = parse_history_tsv(text, slug, season)
        if not frame.empty:
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


_LIVE_STATE_RE = re.compile(r'box_est_parte_est"><b[^>]*>([^<]+)</b>')
_LIVE_DATE_RE = re.compile(r'box_est_parte_fec">[^<]*?(\d{2})/(\d{2})/(\d{4})')
_LIVE_KM_RE = re.compile(r"Kil[óo]metros<br />\s*<strong[^>]*>([^<]*)</strong><em>/([\d.,]+)</em>")
_LIVE_DEPTH_RE = re.compile(r"Nieve<br />\s*<strong[^>]*>([^<]*)</strong>")


def _decimal(text: str) -> float | None:
    text = text.strip().replace(".", "").replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def parse_live_status(page: str, slug: str) -> dict | None:
    """Today's report from a station page: the history TSV lags a few days behind."""
    state, date = _LIVE_STATE_RE.search(page), _LIVE_DATE_RE.search(page)
    if not state or not date:
        return None
    day, month, year = (int(g) for g in date.groups())
    km = _LIVE_KM_RE.search(page)
    km_open = _decimal(km.group(1)) if km else None
    km_total = _decimal(km.group(2)) if km else None
    is_open = state.group(1).strip().lower().startswith("abiert") or bool(km_open)
    depth = _LIVE_DEPTH_RE.search(page)
    depths = [float(d) for d in re.findall(r"\d+", depth.group(1))] if depth else []
    return {
        "slug": slug,
        "date": f"{year:04d}-{month:02d}-{day:02d}",
        "season": year if month >= 8 else year - 1,
        "reported": 1,
        "is_open": int(is_open),
        "km_open": (km_open if is_open else 0.0),
        "km_total": km_total,
        "depth_min": min(depths) if depths else None,
        "depth_max": max(depths) if depths else None,
        "status_code": 1.0 if is_open else 2.0,
        "pistes_open": None,
        "pistes_total": None,
        "snow_quality": None,
    }


def fetch_live_status(slug: str, session: requests.Session | None = None) -> dict | None:
    session = session or requests.Session()
    return parse_live_status(_get(session, f"{BASE}/estacion-esqui/{slug}/"), slug)
