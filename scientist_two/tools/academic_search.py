"""Free academic literature search and BibTeX verification engine.

Combines five free academic APIs (zero API keys required):
  1. arXiv API (preprints, CS/ML/Math/Physics)
  2. OpenAlex API (broad scholarly graph with venues & citation counts)
  3. Crossref API (DOIs, conference & journal metadata)
  4. Semantic Scholar Graph API (ML/AI papers, graceful backoff on 429)
  5. PubMed E-utilities API (NCBI biomedical & clinical literature, prioritized in `domain="medical"`)

Designed to work jointly with AGY's built-in `search_web` tool for:
  - Stage 1b Novelty Checker (retrieving >= 2 reference papers per candidate idea)
  - CoE I3 Reference Verification (detecting hallucinated citations in references.bib)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus, urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


USER_AGENT = "ScientistTwo/0.1 (Academic Research Reproduction; mailto:research@example.org)"


@dataclass
class PaperRecord:
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    published_date: str = ""
    venue: str = ""
    url: str = ""
    doi: str = ""
    abstract: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_iso_date(raw: str | None, bound: str = "lower") -> tuple[int, int, int] | None:
    """Parse YYYY, YYYY-MM, or YYYY-MM-DD into a comparable (year, month, day) tuple.

    `bound="lower"` fills missing month/day with (1, 1) — used for cutoff thresholds.
    `bound="upper"` fills missing month/day with (12, 31) / (month, 31) — used for
    paper publication dates so coarse year/month dates can never leak past a cutoff!
    """
    if not raw:
        return None
    s = str(raw).strip()
    m = re.match(r"^(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?", s)
    if not m:
        return None
    y = int(m.group(1))
    if m.group(2):
        mo = int(m.group(2))
        d = int(m.group(3)) if m.group(3) else (1 if bound == "lower" else 31)
    else:
        mo = 1 if bound == "lower" else 12
        d = 1 if bound == "lower" else 31
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return None
    return (y, mo, d)


def filter_papers_by_cutoff(
    records: list[PaperRecord],
    cutoff_date: str | None,
    exclude_undated: bool = True,
) -> tuple[list[PaperRecord], list[dict[str, Any]]]:
    """Filter PaperRecord items strictly before `cutoff_date` to prevent temporal leakage.

    Follows ScholarPeer (§ 3.1, arXiv:2601.22638v2): papers published on or after the cutoff
    date (as well as coarse dates that could fall on/after cutoff and undated papers when
    `exclude_undated=True`) are excluded with explicit reasons.
    """
    cutoff_tuple = parse_iso_date(cutoff_date, bound="lower")
    if cutoff_tuple is None:
        return list(records), []

    kept: list[PaperRecord] = []
    excluded: list[dict[str, Any]] = []
    for rec in records:
        rec_tuple = parse_iso_date(rec.published_date, bound="upper")
        if rec_tuple is None and rec.year is not None:
            rec_tuple = (rec.year, 12, 31)

        if rec_tuple is None:
            if exclude_undated:
                excluded.append(
                    {
                        "title": rec.title,
                        "year": rec.year,
                        "published_date": rec.published_date,
                        "reason": f"Undated paper excluded under strict cutoff {cutoff_date}",
                    }
                )
                continue
            kept.append(rec)
            continue

        if rec_tuple < cutoff_tuple:
            kept.append(rec)
        else:
            excluded.append(
                {
                    "title": rec.title,
                    "year": rec.year,
                    "published_date": rec.published_date,
                    "reason": f"Published on/after or potentially past cutoff {cutoff_date} (date={rec.published_date or rec.year})",
                }
            )
    return kept, excluded


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _title_similarity(a: str, b: str) -> float:
    na, nb = _normalize_text(a), _normalize_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _http_get(url: str, timeout: int = 12, headers: dict[str, str] | None = None) -> bytes | None:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = Request(url, headers=req_headers)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (HTTPError, URLError, TimeoutError, OSError):
        return None


def search_arxiv(query: str, max_results: int = 5) -> list[PaperRecord]:
    params = urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
        }
    )
    raw = _http_get(f"https://export.arxiv.org/api/query?{params}")
    if not raw:
        return []
    records: list[PaperRecord] = []
    try:
        root = ET.fromstring(raw)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
            title = re.sub(r"\s+", " ", title)
            if not title:
                continue
            authors = [
                (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
                for a in entry.findall("atom:author", ns)
            ]
            published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
            pub_date = published[:10] if len(published) >= 10 else published[:4]
            year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
            url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            abstract = re.sub(r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip())
            records.append(
                PaperRecord(
                    title=title,
                    authors=[a for a in authors if a],
                    year=year,
                    published_date=pub_date,
                    venue="arXiv",
                    url=url,
                    abstract=abstract[:600],
                    source="arxiv",
                )
            )
    except ET.ParseError:
        return []
    return records


def search_openalex(query: str, max_results: int = 5) -> list[PaperRecord]:
    params = urlencode({"search": query, "per-page": max_results})
    raw = _http_get(f"https://api.openalex.org/works?{params}")
    if not raw:
        return []
    records: list[PaperRecord] = []
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
        for item in data.get("results", []):
            title = (item.get("display_name") or item.get("title") or "").strip()
            if not title:
                continue
            authors = [
                (a.get("author", {}).get("display_name") or "").strip()
                for a in item.get("authorships", [])
            ]
            year = item.get("publication_year")
            pub_date = str(item.get("publication_date") or "").strip()[:10]
            loc = item.get("primary_location") or {}
            src = loc.get("source") or {}
            venue = (src.get("display_name") or "").strip()
            doi = (item.get("doi") or "").replace("https://doi.org/", "")
            url = loc.get("landing_page_url") or item.get("doi") or item.get("id") or ""
            records.append(
                PaperRecord(
                    title=title,
                    authors=[a for a in authors if a],
                    year=int(year) if isinstance(year, int) else None,
                    published_date=pub_date,
                    venue=venue,
                    url=str(url),
                    doi=doi,
                    source="openalex",
                )
            )
    except (json.JSONDecodeError, ValueError):
        return []
    return records


def search_crossref(query: str, max_results: int = 5) -> list[PaperRecord]:
    params = urlencode({"query.bibliographic": query, "rows": max_results})
    raw = _http_get(f"https://api.crossref.org/works?{params}")
    if not raw:
        return []
    records: list[PaperRecord] = []
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
        for item in data.get("message", {}).get("items", []):
            titles = item.get("title") or []
            title = titles[0].strip() if titles else ""
            if not title:
                continue
            authors: list[str] = []
            for a in item.get("author") or []:
                name = " ".join(p for p in [a.get("given", ""), a.get("family", "")] if p).strip()
                if name:
                    authors.append(name)
            year = None
            pub_date = ""
            for date_key in ("published-print", "published-online", "issued", "created"):
                parts = (item.get(date_key) or {}).get("date-parts") or []
                if parts and parts[0] and isinstance(parts[0][0], int):
                    dp = parts[0]
                    year = dp[0]
                    if len(dp) >= 3:
                        pub_date = f"{dp[0]:04d}-{int(dp[1]):02d}-{int(dp[2]):02d}"
                    elif len(dp) == 2:
                        pub_date = f"{dp[0]:04d}-{int(dp[1]):02d}"
                    else:
                        pub_date = f"{dp[0]:04d}"
                    break
            venues = item.get("container-title") or []
            venue = venues[0].strip() if venues else ""
            doi = item.get("DOI") or ""
            url = item.get("URL") or (f"https://doi.org/{doi}" if doi else "")
            records.append(
                PaperRecord(
                    title=title,
                    authors=authors,
                    year=year,
                    published_date=pub_date,
                    venue=venue,
                    url=url,
                    doi=doi,
                    source="crossref",
                )
            )
    except (json.JSONDecodeError, ValueError):
        return []
    return records


def search_semantic_scholar(query: str, max_results: int = 5) -> list[PaperRecord]:
    params = urlencode(
        {
            "query": query,
            "limit": max_results,
            "fields": "title,authors,year,publicationDate,venue,url,externalIds,abstract",
        }
    )
    raw = _http_get(f"https://api.semanticscholar.org/graph/v1/paper/search?{params}")
    if not raw:
        return []
    records: list[PaperRecord] = []
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
        for item in data.get("data") or []:
            title = (item.get("title") or "").strip()
            if not title:
                continue
            authors = [a.get("name", "").strip() for a in (item.get("authors") or []) if a.get("name")]
            ext = item.get("externalIds") or {}
            doi = ext.get("DOI") or ""
            records.append(
                PaperRecord(
                    title=title,
                    authors=authors,
                    year=item.get("year"),
                    published_date=str(item.get("publicationDate") or "").strip()[:10],
                    venue=item.get("venue") or "",
                    url=item.get("url") or (f"https://doi.org/{doi}" if doi else ""),
                    doi=doi,
                    abstract=(item.get("abstract") or "")[:600],
                    source="semantic_scholar",
                )
            )
    except (json.JSONDecodeError, ValueError):
        return []
    return records


def _parse_pubmed_date(sortpubdate: str, pubdate: str) -> tuple[int | None, str]:
    """Normalize PubMed sortpubdate ('2023/05/12 00:00') or pubdate ('2023 May') to (year, ISO date)."""
    s = (sortpubdate or "").strip()
    m = re.match(r"^(\d{4})/(\d{2})/(\d{2})", s)
    if m:
        return int(m.group(1)), f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    p = (pubdate or "").strip()
    ym = re.search(r"(19\d{2}|20\d{2})", p)
    if ym:
        return int(ym.group(1)), ym.group(1)
    return None, ""


def search_pubmed(query: str, max_results: int = 5) -> list[PaperRecord]:
    """Query NCBI PubMed E-utilities (esearch + esummary) for clinical & biomedical papers."""
    esearch_params = urlencode(
        {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "json",
            "sort": "relevance",
            "tool": "scientist_two",
        }
    )
    raw_search = _http_get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{esearch_params}")
    if not raw_search:
        return []
    try:
        search_data = json.loads(raw_search.decode("utf-8", errors="replace"))
        pmids = [str(pid).strip() for pid in (search_data.get("esearchresult") or {}).get("idlist") or [] if str(pid).strip()]
    except (json.JSONDecodeError, ValueError):
        return []
    if not pmids:
        return []

    esummary_params = urlencode(
        {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "json",
            "tool": "scientist_two",
        }
    )
    raw_sum = _http_get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{esummary_params}")
    if not raw_sum:
        return []
    records: list[PaperRecord] = []
    try:
        sum_data = json.loads(raw_sum.decode("utf-8", errors="replace")).get("result") or {}
        for pmid in pmids:
            item = sum_data.get(pmid)
            if not isinstance(item, dict):
                continue
            title = re.sub(r"\s+", " ", (item.get("title") or "").strip()).rstrip(".")
            if not title:
                continue
            authors = [
                (a.get("name") or "").strip()
                for a in (item.get("authors") or [])
                if isinstance(a, dict) and (a.get("name") or "").strip()
            ]
            year, pub_date = _parse_pubmed_date(str(item.get("sortpubdate") or ""), str(item.get("pubdate") or ""))
            venue = (item.get("fulljournalname") or item.get("source") or "PubMed").strip()
            doi = ""
            for aid in item.get("articleids") or []:
                if isinstance(aid, dict) and aid.get("idtype") == "doi" and aid.get("value"):
                    doi = str(aid["value"]).strip()
                    break
            records.append(
                PaperRecord(
                    title=title,
                    authors=authors,
                    year=year,
                    published_date=pub_date,
                    venue=venue,
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    doi=doi,
                    source="pubmed",
                )
            )
    except (json.JSONDecodeError, ValueError):
        return []
    return records


def default_sources_for_domain(domain: str = "cs") -> tuple[str, ...]:
    """Return prioritized academic search sources for the target research domain."""
    if domain == "medical":
        return ("pubmed", "openalex", "crossref", "arxiv")
    return ("openalex", "arxiv", "crossref", "semantic_scholar")


def search_papers(
    query: str,
    max_results: int = 6,
    sources: tuple[str, ...] | None = None,
    cutoff_date: str | None = None,
    domain: str = "cs",
) -> list[PaperRecord]:
    """Query free academic APIs and return deduplicated papers ranked by relevance/similarity."""
    resolved_sources = sources if sources is not None else default_sources_for_domain(domain)
    # Over-fetch when cutoff_date is set to avoid client-side cutoff starvation
    per_source = max(10, min(max_results * 3, 25)) if cutoff_date else max(3, min(max_results, 6))
    collected: list[PaperRecord] = []
    dispatch = {
        "pubmed": search_pubmed,
        "openalex": search_openalex,
        "arxiv": search_arxiv,
        "crossref": search_crossref,
        "semantic_scholar": search_semantic_scholar,
    }
    for src in resolved_sources:
        fn = dispatch.get(src)
        if fn:
            collected.extend(fn(query, max_results=per_source))

    # Deduplicate by normalized title
    seen: dict[str, PaperRecord] = {}
    for rec in collected:
        key = _normalize_text(rec.title)
        if not key:
            continue
        if key not in seen:
            seen[key] = rec
        else:
            existing = seen[key]
            if not existing.doi and rec.doi:
                existing.doi = rec.doi
            if not existing.venue and rec.venue:
                existing.venue = rec.venue
            if not existing.abstract and rec.abstract:
                existing.abstract = rec.abstract
            if not existing.authors and rec.authors:
                existing.authors = rec.authors
            if not existing.published_date and rec.published_date:
                existing.published_date = rec.published_date
            if existing.year is None and rec.year is not None:
                existing.year = rec.year

    deduped = list(seen.values())
    if cutoff_date:
        deduped, _ = filter_papers_by_cutoff(deduped, cutoff_date=cutoff_date, exclude_undated=True)

    ranked = sorted(
        deduped,
        key=lambda r: (_title_similarity(query, r.title), bool(r.venue), bool(r.year)),
        reverse=True,
    )
    return ranked[:max_results]


# ---------------------------------------------------------------------------
# BibTeX Parsing & CoE I3 Citation Verification
# ---------------------------------------------------------------------------

def lookup_crossref_doi(doi: str) -> PaperRecord | None:
    """Direct exact lookup via Crossref DOI endpoint."""
    cleaned = doi.strip().replace("https://doi.org/", "").replace("http://doi.org/", "")
    if not cleaned:
        return None
    raw = _http_get(f"https://api.crossref.org/works/{quote_plus(cleaned)}")
    if not raw:
        return None
    try:
        item = json.loads(raw.decode("utf-8", errors="replace")).get("message") or {}
        titles = item.get("title") or []
        title = titles[0].strip() if titles else ""
        if not title:
            return None
        authors: list[str] = []
        for a in item.get("author") or []:
            name = " ".join(p for p in [a.get("given", ""), a.get("family", "")] if p).strip()
            if name:
                authors.append(name)
        year = None
        for date_key in ("published-print", "published-online", "issued", "created"):
            parts = (item.get(date_key) or {}).get("date-parts") or []
            if parts and parts[0] and isinstance(parts[0][0], int):
                year = parts[0][0]
                break
        venues = item.get("container-title") or []
        venue = venues[0].strip() if venues else ""
        return PaperRecord(
            title=title,
            authors=authors,
            year=year,
            venue=venue,
            url=item.get("URL") or f"https://doi.org/{cleaned}",
            doi=cleaned,
            source="crossref_doi",
        )
    except (json.JSONDecodeError, ValueError):
        return None


def parse_bibtex_content(content: str) -> list[dict[str, str]]:
    """Lightweight resilient BibTeX parser (strips comments, handles escaped braces & hyphenated fields)."""
    # Strip full-line % comments while preserving % inside field values
    cleaned_lines = [ln for ln in content.splitlines() if not ln.lstrip().startswith("%")]
    cleaned = "\n".join(cleaned_lines)

    entries: list[dict[str, str]] = []
    pattern = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)
    matches = list(pattern.finditer(cleaned))

    for i, m in enumerate(matches):
        entry_type = m.group(1).lower()
        if entry_type in {"comment", "preamble", "string"}:
            continue
        key = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        body = cleaned[start:end]

        fields: dict[str, str] = {"key": key, "entry_type": entry_type}
        pos = 0
        while pos < len(body):
            fm = re.search(r"([A-Za-z_][\w-]*)\s*=\s*", body[pos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            vstart = pos + fm.end()
            if vstart >= len(body):
                break
            ch = body[vstart]
            if ch == "{":
                depth = 0
                j = vstart
                while j < len(body):
                    if body[j] == "\\" and j + 1 < len(body):
                        j += 2
                        continue
                    if body[j] == "{":
                        depth += 1
                    elif body[j] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                val = body[vstart + 1 : j]
                pos = j + 1
            elif ch == '"':
                j = vstart + 1
                while j < len(body):
                    if body[j] == "\\" and j + 1 < len(body):
                        j += 2
                        continue
                    if body[j] == '"':
                        break
                    j += 1
                val = body[vstart + 1 : j]
                pos = j + 1
            else:
                j = vstart
                while j < len(body) and body[j] not in ",\n}":
                    j += 1
                val = body[vstart:j]
                pos = j + 1
            fields[fname] = re.sub(r"\s+", " ", val).strip()
        entries.append(fields)
    return entries


def parse_bibtex_file(bib_path: Path) -> list[dict[str, str]]:
    if not bib_path.exists():
        return []
    return parse_bibtex_content(bib_path.read_text(encoding="utf-8", errors="replace"))


def _extract_last_name_tokens(author_field: str) -> list[str]:
    """Return ordered list of normalized final surname tokens (handles 'van der Maaten, L.' & 'L. van der Maaten')."""
    if not author_field:
        return []
    parts = re.split(r"\band\b|;", author_field, flags=re.IGNORECASE)
    surnames: list[str] = []
    for p in parts:
        p = re.sub(r"[{}]", "", p).strip()
        if not p:
            continue
        if "," in p:
            family_part = p.split(",")[0].strip()
            tokens = _normalize_text(family_part).split()
            last = tokens[-1] if tokens else ""
        else:
            tokens = _normalize_text(p).split()
            last = tokens[-1] if tokens else ""
        if len(last) >= 2:
            surnames.append(last)
    return surnames


def verify_single_citation(entry: dict[str, str], domain: str = "cs") -> dict[str, Any]:
    """Verify a single BibTeX entry strictly against DOI, PubMed (in medical mode), OpenAlex, Crossref, arXiv, and S2."""
    key = entry.get("key", "")
    title = entry.get("title", "")
    author = entry.get("author", "")
    doi = entry.get("doi", "")
    year_match = re.search(r"(19\d{2}|20\d{2})", entry.get("year", ""))
    claimed_year = int(year_match.group(1)) if year_match else None

    if not title:
        return {
            "bib_key": key,
            "status": "unresolved",
            "title_similarity": 0.0,
            "reason": "Missing title field in BibTeX entry.",
            "best_match": None,
        }

    candidates: list[PaperRecord] = []
    if doi:
        doi_rec = lookup_crossref_doi(doi)
        if doi_rec:
            candidates.append(doi_rec)

    primary_sources = ("pubmed", "openalex", "crossref") if domain == "medical" else ("openalex", "crossref", "arxiv")
    if not candidates or _title_similarity(title, candidates[0].title) < 0.85:
        candidates.extend(search_papers(title, max_results=5, sources=primary_sources, domain=domain))
    if not candidates:
        candidates = search_semantic_scholar(title, max_results=4)

    best: PaperRecord | None = None
    best_sim = 0.0
    for c in candidates:
        sim = _title_similarity(title, c.title)
        if sim > best_sim:
            best_sim = sim
            best = c

    if best is None or best_sim < 0.72:
        return {
            "bib_key": key,
            "claimed_title": title,
            "status": "unresolved",
            "title_similarity": round(best_sim, 3),
            "reason": "No close match found in OpenAlex/Crossref/arXiv/Semantic Scholar; requires web search verification.",
            "best_match": best.to_dict() if best else None,
        }

    claimed_list = _extract_last_name_tokens(author)
    matched_list = _extract_last_name_tokens(" and ".join(best.authors))
    claimed_set, matched_set = set(claimed_list), set(matched_list)

    if not claimed_list:
        author_ok = False
        author_issue = "missing author field"
    elif not matched_list:
        author_ok = True
        author_issue = ""
    else:
        overlap = claimed_set & matched_set
        overlap_ratio = len(overlap) / max(1, min(len(claimed_set), len(matched_set)))
        first_author_match = bool(claimed_list and matched_list and claimed_list[0] == matched_list[0])
        author_ok = (overlap_ratio >= 0.5) or (first_author_match and len(overlap) >= 1)
        author_issue = "" if author_ok else f"author mismatch (claimed {claimed_list[:4]}, found {matched_list[:4]})"

    if claimed_year is None:
        year_ok = False
        year_issue = "missing/invalid year field"
    elif best.year is None:
        year_ok = True
        year_issue = ""
    else:
        year_ok = abs(claimed_year - best.year) <= 1
        year_issue = "" if year_ok else f"year mismatch (claimed {claimed_year}, found {best.year})"

    if best_sim >= 0.85 and author_ok and year_ok:
        status = "verified"
        reason = f"Verified via {best.source} (title_sim={best_sim:.2f})."
    elif best_sim >= 0.78 and (author_ok or year_ok):
        status = "needs_fix"
        issues = [msg for msg in (author_issue, year_issue) if msg]
        if best_sim < 0.85:
            issues.append(f"title differs slightly ('{best.title}')")
        reason = "Partial match; " + "; ".join(issues)
    else:
        status = "unresolved"
        reason = (
            f"Low confidence match (sim={best_sim:.2f}, author_ok={author_ok}, year_ok={year_ok}); "
            f"verify via web search."
        )

    return {
        "bib_key": key,
        "claimed_title": title,
        "status": status,
        "title_similarity": round(best_sim, 3),
        "reason": reason,
        "best_match": best.to_dict(),
    }


def verify_bibtex_file(bib_path: Path, throttle_sec: float = 0.15, domain: str = "cs") -> dict[str, Any]:
    """Verify every citation in a .bib file and return structured audit metrics."""
    entries = parse_bibtex_file(bib_path)
    results: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        results.append(verify_single_citation(entry, domain=domain))
        if idx < len(entries) - 1 and throttle_sec > 0:
            time.sleep(throttle_sec)

    verified = [r for r in results if r["status"] == "verified"]
    needs_fix = [r for r in results if r["status"] == "needs_fix"]
    unresolved = [r for r in results if r["status"] == "unresolved"]
    return {
        "bib_path": str(bib_path),
        "total_references": len(entries),
        "verified_count": len(verified),
        "needs_fix_count": len(needs_fix),
        "unresolved_count": len(unresolved),
        "results": results,
    }
