"""Fetch a web page and turn it into clean, queryable context.

No third-party HTML libraries: a small parser drops scripts, styles, navigation and
footers, then the text is chunked and the chunks most relevant to the question are
selected so a modest context window still sees the useful part of a long page.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 TutorReader/0.1"
)

MAX_BYTES = 4_000_000
MAX_PAGE_CHARS = 240_000


class PageError(Exception):
    """A page could not be fetched or understood."""


@dataclass
class Page:
    id: str
    url: str
    title: str
    text: str
    source: str = "url"  # "url" or "tab"
    chunks: list[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    def summary(self) -> dict:
        return {
            "id": self.id,
            "url": self.url,
            "title": self.title,
            "chars": len(self.text),
            "words": self.word_count,
            "source": self.source,
            "excerpt": self.text[:280].strip(),
        }


class _TextExtractor(HTMLParser):
    """Collect visible text, ignoring chrome and embedded code."""

    SKIP = {
        "script", "style", "noscript", "svg", "canvas", "template",
        "nav", "footer", "header", "aside", "form", "iframe", "button",
    }
    BLOCK = {
        "p", "div", "section", "article", "main", "br", "li", "ul", "ol",
        "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "tr", "td",
        "th", "table", "figure", "figcaption", "dl", "dt", "dd",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if self._skip_depth:
            return
        if data.strip():
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = raw.replace("\u00a0", " ").replace("\r", "")
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r" *\n *", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def _decode(body: bytes, content_type: str) -> str:
    charset = "utf-8"
    if "charset=" in content_type.lower():
        charset = content_type.lower().split("charset=", 1)[1].split(";")[0].strip() or "utf-8"
    else:
        head = body[:4096].decode("ascii", errors="ignore")
        match = re.search(r'charset=["\']?([\w-]+)', head, re.I)
        if match:
            charset = match.group(1)
    try:
        return body.decode(charset, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


class _Redirect(Exception):
    def __init__(self, url: str) -> None:
        self.url = url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect must be re-guarded, so never let urllib follow one silently."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise _Redirect(urllib.parse.urljoin(req.full_url, newurl))


def _guard_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise PageError("Only http and https URLs can be read.")
    host = parsed.hostname
    if not host:
        raise PageError("That URL has no host.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise PageError(f"Could not resolve {host}.") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if address.is_private or address.is_loopback or address.is_link_local:
            raise PageError("Private and local network addresses are blocked.")


def fetch_page(url: str, source: str = "url", timeout: int = 25) -> Page:
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url

    # Check every hop, not just the first one: a public URL can redirect a public
    # Space to a private/local address. Following redirects blindly turned the
    # private-address guard into a suggestion.
    current = url
    response = None
    for _ in range(4):
        _guard_url(current)
        request = urllib.request.Request(
            current,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en;q=0.9"},
        )
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            response = opener.open(request, timeout=timeout)
            break
        except _Redirect as redirect:
            current = redirect.url
            continue
        except urllib.error.HTTPError as exc:
            raise PageError(f"The page returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise PageError(f"Could not reach the page: {exc}") from exc
    if response is None:
        raise PageError("That page redirected too many times.")

    with response:
        content_type = response.headers.get("Content-Type", "")
        body = response.read(MAX_BYTES)
        final_url = response.geturl()

    if "application/pdf" in content_type.lower():
        raise PageError("PDF pages are not supported yet; open the HTML version.")
    if not any(t in content_type.lower() for t in ("html", "text/plain", "xml", "")):
        raise PageError(f"Unsupported content type: {content_type or 'unknown'}.")

    parser = _TextExtractor()
    parser.feed(_decode(body, content_type))
    text = parser.text()
    if len(text) < 120:
        raise PageError("That page had almost no readable text (it may need JavaScript).")

    title = re.sub(r"\s+", " ", parser.title).strip() or url
    import uuid

    return Page(
        id=uuid.uuid4().hex[:12],
        url=final_url,
        title=title[:200],
        text=text[:MAX_PAGE_CHARS],
        source=source,
    )


def make_page_from_tab(url: str, title: str, text: str, source: str = "tab") -> Page:
    """Build a Page from text scraped out of a tab, or read off a shared screen."""
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").replace("\r", "")).strip()
    if len(cleaned) < 40:
        raise PageError("That tab had almost no readable text.")
    import uuid

    return Page(
        id=uuid.uuid4().hex[:12],
        url=url or "about:blank",
        title=(title or url or "Untitled tab")[:200],
        text=cleaned[:MAX_PAGE_CHARS],
        source=source,
    )


def split_chunks(text: str, size: int = 1400, overlap: int = 180) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunk = text[start : start + size]
        if chunk.strip():
            chunks.append(chunk)
        start += max(1, size - overlap)
    return chunks


_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had",
    "her", "was", "one", "our", "out", "has", "have", "this", "that", "with",
    "from", "they", "what", "when", "where", "which", "who", "why", "how", "does",
    "did", "about", "into", "than", "then", "there", "their", "them", "these",
}


def _terms(query: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-z0-9]{3,}", query.lower())
        if word not in _STOPWORDS
    ]


def select_context(page: Page, question: str, max_chars: int = 9000) -> str:
    """Pick the page chunks that best answer the question, keeping page order."""
    if not page.chunks:
        page.chunks = split_chunks(page.text)
    chunks = page.chunks
    terms = _terms(question)

    scored: list[tuple[float, int]] = []
    for index, chunk in enumerate(chunks):
        haystack = chunk.lower()
        score = sum(haystack.count(term) for term in terms)
        if index == 0:
            score += 0.5  # the lede is usually the most informative chunk
        scored.append((score, index))

    chosen: list[int] = []
    total = 0
    for score, index in sorted(scored, key=lambda pair: (-pair[0], pair[1])):
        if total >= max_chars:
            break
        if score <= 0 and chosen:
            continue
        chosen.append(index)
        total += len(chunks[index])

    if not chosen:
        chosen = [0]

    return "\n\n[...]\n\n".join(chunks[i].strip() for i in sorted(set(chosen)))
