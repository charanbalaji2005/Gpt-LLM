"""DuckDuckGo web search tool (via the `ddgs` library).

Pipeline: query -> DDG text results -> (optional) fetch pages that robots.txt
allows -> extract paragraphs -> pick the passages most relevant to the query
(BM25) -> score source credibility -> return numbered, cited evidence.

SECURITY: web pages are untrusted data. Retrieved text is (1) scrubbed of
instruction-like lines, (2) only ever placed inside a <DOC> block, and
(3) never parsed for tool calls. A page cannot make Krishna run code.
"""
from __future__ import annotations

import json
import re
import time
import urllib.robotparser
from dataclasses import asdict, dataclass
from urllib.parse import urlparse

from krishna.tracking import db

UA = "FriendLM-Research/0.1 (+local prototype)"
INJECTION = re.compile(r"(?i)(ignore (all |any )?(previous|prior|above) (instructions|prompts)|"
                       r"you are now|system prompt|disregard .{0,30}instructions|run this (code|command))")
TRUSTED_SUFFIX = (".gov", ".edu", ".ac.in", ".gov.in", ".nic.in")
TRUSTED_DOMAINS = {"wikipedia.org", "arxiv.org", "nature.com", "who.int", "python.org", "docs.python.org",
                   "developer.mozilla.org", "cppreference.com", "geeksforgeeks.org", "stackoverflow.com",
                   "github.com", "britannica.com", "nasa.gov", "isro.gov.in", "acm.org", "ieee.org"}


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    passage: str = ""
    credibility: float = 0.5
    rank: int = 0


def credibility(url: str) -> float:
    host = urlparse(url).netloc.lower().removeprefix("www.")
    if any(host == d or host.endswith("." + d) for d in TRUSTED_DOMAINS) or host.endswith(TRUSTED_SUFFIX):
        return 0.9
    if host.endswith(".org"):
        return 0.65
    if any(x in host for x in ("blogspot", "medium.com", "quora", "pinterest")):
        return 0.4
    return 0.5


def sanitize(text: str) -> str:
    lines = [ln for ln in text.splitlines() if not INJECTION.search(ln)]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _cache_get(query: str, max_age_s: int):
    with db() as c:
        c.execute("CREATE TABLE IF NOT EXISTS search_cache(query TEXT PRIMARY KEY, t REAL, data TEXT)")
        row = c.execute("SELECT t, data FROM search_cache WHERE query=?", (query,)).fetchone()
    if row and time.time() - row[0] < max_age_s:
        return [SearchResult(**r) for r in json.loads(row[1])]
    return None


def _cache_put(query: str, results: list[SearchResult]):
    with db() as c:
        c.execute("CREATE TABLE IF NOT EXISTS search_cache(query TEXT PRIMARY KEY, t REAL, data TEXT)")
        c.execute("INSERT OR REPLACE INTO search_cache VALUES(?,?,?)",
                  (query, time.time(), json.dumps([asdict(r) for r in results])))


def _ddg(query: str, max_results: int, timeout: int):
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # older package name
        except ImportError as e:
            raise RuntimeError("Install the search library: pip install ddgs") from e
    # DuckDuckGo first; if it returns nothing or errors, ddgs' "auto" metasearch (other engines) as fallback
    last: Exception | None = None
    for backend in ("duckduckgo", "auto"):
        delay = 1.0
        for attempt in range(2):                          # backoff on rate limits
            try:
                res = list(DDGS(timeout=timeout).text(query, max_results=max_results, backend=backend) or [])
                if res:
                    for r in res:
                        r["_backend"] = backend
                    return res
                break
            except TypeError:                             # very old library without `backend`
                return list(DDGS(timeout=timeout).text(query, max_results=max_results) or [])
            except Exception as e:
                last = e
                if "ratelimit" in str(e).lower() or "202" in str(e):
                    time.sleep(delay)
                    delay *= 2
                else:
                    break
    if last and "no results" not in str(last).lower():
        raise last
    return []


_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}


def allowed_by_robots(url: str) -> bool:
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            import requests
            r = requests.get(base + "/robots.txt", timeout=5, headers={"User-Agent": UA})
            rp.parse(r.text.splitlines() if r.ok else [])
            _robots[base] = rp
        except Exception:
            _robots[base] = None
    rp = _robots[base]
    return True if rp is None else rp.can_fetch(UA, url)


def fetch_passage(url: str, query: str, max_chars: int = 900) -> str:
    """Download a page (if robots.txt allows) and return its most query-relevant paragraphs."""
    import requests
    from bs4 import BeautifulSoup
    from krishna.rag.bm25 import BM25
    if not allowed_by_robots(url):
        return ""
    r = requests.get(url, timeout=8, headers={"User-Agent": UA})
    if not r.ok or "text/html" not in r.headers.get("content-type", ""):
        return ""
    soup = BeautifulSoup(r.text[:2_000_000], "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "form", "aside"]):
        t.decompose()
    paras = [sanitize(p.get_text(" ")) for p in soup.find_all(["p", "li", "pre"])]
    paras = [p for p in paras if len(p.split()) >= 8]
    if not paras:
        return ""
    top = BM25(paras).search(query, 3)
    picked = [paras[i] for i, _ in top] or paras[:2]
    return " ".join(picked)[:max_chars]


def web_search(query: str, max_results: int = 5, fetch_pages: int = 2, timeout: int = 10,
               cache_hours: float = 6, offline: bool = False) -> list[SearchResult]:
    query = query.strip()[:300]
    cached = _cache_get(query, int(cache_hours * 3600))
    if cached:                                            # an empty/failed search is never served from cache
        return cached
    if offline:
        return []
    raw = _ddg(query, max_results, timeout)
    results, seen = [], set()
    for i, r in enumerate(raw):
        url = r.get("href") or r.get("url") or ""
        host = urlparse(url).netloc
        key = (host, (r.get("title") or "")[:40])
        if not url or key in seen:                           # duplicate source removal
            continue
        seen.add(key)
        results.append(SearchResult(title=sanitize(r.get("title", "")), url=url,
                                    snippet=sanitize(r.get("body", "")), credibility=credibility(url), rank=i))
    for res in results[:fetch_pages]:
        try:
            res.passage = fetch_passage(res.url, query)
        except Exception:
            res.passage = ""
    results.sort(key=lambda r: (-(r.credibility), r.rank))   # credibility first, then DDG rank
    if results:
        _cache_put(query, results)
    return results


def results_to_context(results: list[SearchResult], max_chars: int = 1200) -> str:
    out, used = [], 0
    for i, r in enumerate(results, 1):
        body = r.passage or r.snippet
        piece = f"[{i}] {r.title}: {body}"
        if used + len(piece) > max_chars:
            piece = piece[: max(0, max_chars - used)]
        out.append(piece)
        used += len(piece)
        if used >= max_chars:
            break
    return "\n".join(out)


# ---------------------------------------------------------------- website content engine
URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.I)
SITE_RE = re.compile(r"(?i)\b(?:site:\s*|on\s+|from\s+|in\s+)((?:[a-z0-9-]+\.)+[a-z]{2,})\b")


def is_public_url(url: str) -> bool:
    """SSRF guard: only http(s) to public hosts - never localhost, private or link-local addresses."""
    import ipaddress
    import socket
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    try:
        infos = socket.getaddrinfo(p.hostname, None)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


def read_url(url: str, query: str = "", max_chars: int = 1500) -> SearchResult:
    """Read one web page: robots.txt respected, scripts/nav stripped, injection lines removed.
    With a query, returns the most relevant paragraphs; otherwise the opening of the article."""
    import requests
    from bs4 import BeautifulSoup
    if not is_public_url(url):
        raise ValueError("only public http(s) URLs can be read")
    if not allowed_by_robots(url):
        raise PermissionError("robots.txt disallows fetching this page")
    r = requests.get(url, timeout=10, headers={"User-Agent": UA})
    r.raise_for_status()
    if "text/html" not in r.headers.get("content-type", ""):
        raise ValueError(f"not an HTML page ({r.headers.get('content-type', 'unknown')})")
    soup = BeautifulSoup(r.text[:3_000_000], "html.parser")
    title = sanitize(soup.title.get_text()) if soup.title else url
    for t in soup(["script", "style", "nav", "footer", "header", "form", "aside", "noscript"]):
        t.decompose()
    for t in soup.select("ol.references, .reflist, .mw-references-wrap, .navbox, .sidebar, .infobox, table"):
        t.decompose()                                     # reference lists / nav boxes are not content
    main = soup.find("main") or soup.find("article") or soup.find(id="content") or soup
    paras = [sanitize(p.get_text(" ")) for p in main.find_all(["p", "pre"])]
    paras = [re.sub(r"\[\s*(?:\d+|needs update|citation needed)\s*\]", "", p) for p in paras if len(p.split()) >= 8]
    if len(paras) < 3:                                    # list-heavy pages: fall back to list items
        paras += [sanitize(p.get_text(" ")) for p in main.find_all("li") if len(p.get_text().split()) >= 8]
    if query and paras:
        from krishna.rag.bm25 import BM25
        idx = [i for i, _ in BM25(paras).search(query, 4)] or list(range(min(3, len(paras))))
        body = " ".join(paras[i] for i in sorted(idx))
    else:
        body = " ".join(paras)
    return SearchResult(title=title, url=url, snippet=body[:200], passage=body[:max_chars],
                        credibility=credibility(url))


def site_search(query: str, site: str, max_results: int = 5, fetch_pages: int = 2) -> list[SearchResult]:
    """Search only inside one website (DuckDuckGo `site:` operator), then read the top pages."""
    site = re.sub(r"^https?://", "", site).strip("/").lower()
    results = web_search(f"{query} site:{site}", max_results, fetch_pages)
    return [r for r in results if urlparse(r.url).netloc.lower().removeprefix("www.").endswith(site.removeprefix("www."))]


def parse_web_request(q: str) -> dict:
    """'summarize https://x.org/a' -> read; 'search pandas merge on docs.python.org' -> site search."""
    if m := URL_RE.search(q):
        url = m.group(0).rstrip(".,;")
        rest = (q[:m.start()] + q[m.end():]).strip(" ,.?:")
        rest = re.sub(r"(?i)^(read|open|summari[sz]e|what does|what is on|tell me about|check)\b\s*", "", rest)
        return {"mode": "read", "url": url, "query": rest}
    if m := SITE_RE.search(q):
        topic = re.sub(r"(?i)\b(search|look up|find|google)\b\s*(for\s+)?", "", q[:m.start()] + q[m.end():]).strip(" ,.?")
        if topic:
            return {"mode": "site", "site": m.group(1), "query": topic}
    return {"mode": "search", "query": q}
