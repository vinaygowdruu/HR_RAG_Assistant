"""PDF parsing: page-accurate text, tables as Markdown, header/footer removal, heading detection."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


class ParseError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass
class Element:
    kind: str  # "heading" | "text" | "table"
    text: str
    page: int  # 1-based
    level: int = 0  # headings only; 1 = top section
    font_size: float = 0.0


@dataclass
class ParsedDocument:
    title: str
    page_count: int
    elements: list[Element] = field(default_factory=list)
    ocr_pages: list[int] = field(default_factory=list)


_NUMBERED = re.compile(r"^(?:(?:section|clause|part|annexure)\s+)?(\d+(?:\.\d+)*)[.)]?\s+\S", re.IGNORECASE)
_PAGE_NUM = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)  # de-hyphenate across line breaks
    if not text.lstrip().startswith("|"):
        text = text.replace("\n", " ")  # wrapped lines of one paragraph
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    clean = [[(c or "").replace("\n", " ").strip() for c in row] for row in rows if any(c for c in row)]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    lines = ["| " + " | ".join(clean[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in clean[1:]]
    return "\n".join(lines)


def _ocr_page(page) -> str:  # pragma: no cover - optional dependency
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    pix = page.get_pixmap(dpi=300)
    return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))


def parse_pdf(path: str | Path) -> ParsedDocument:
    import pymupdf

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise ParseError("PDF_CORRUPT", str(exc)) from exc
    if doc.needs_pass:
        raise ParseError("PDF_ENCRYPTED", "the PDF is password-protected")
    if doc.page_count == 0:
        raise ParseError("PDF_EMPTY", "the PDF has no pages")

    raw_pages: list[list[tuple[str, float, bool, str]]] = []  # (text, size, bold, kind)
    ocr_pages: list[int] = []
    sizes: list[float] = []

    for pno in range(doc.page_count):
        page = doc[pno]
        lines: list[tuple[str, float, bool, str]] = []
        table_boxes = []
        try:
            for table in page.find_tables().tables:
                md = _table_to_markdown(table.extract())
                if md:
                    table_boxes.append((pymupdf.Rect(table.bbox), md))
        except Exception:  # noqa: BLE001 - table detection is best effort
            table_boxes = []

        emitted_tables: set[int] = set()
        height = page.rect.height or 842.0
        page_dict = page.get_text("dict", sort=True)
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            brect = pymupdf.Rect(block["bbox"])
            hit = next((i for i, (r, _) in enumerate(table_boxes) if r.intersects(brect)), None)
            if hit is not None:
                if hit not in emitted_tables:
                    emitted_tables.add(hit)
                    lines.append((table_boxes[hit][1], 0.0, False, "table"))
                continue
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans)
                size = max(s["size"] for s in spans)
                bold = all(("Bold" in s.get("font", "")) or (s.get("flags", 0) & 16) for s in spans)
                y0, y1 = line["bbox"][1], line["bbox"][3]
                in_margin = (y1 < height * 0.06 or y0 > height * 0.93) and len(text) < 120
                lines.append((text, round(size, 1), bool(bold), "margin" if in_margin else "text"))
                sizes.append(round(size, 1))
            lines.append(("", 0.0, False, "break"))

        if sum(len(t) for t, *_ in lines) < 50:
            text = _ocr_page(page)
            if text.strip():
                ocr_pages.append(pno + 1)
                lines = [(ln, 0.0, False, "text") for ln in text.splitlines() if ln.strip()]
        raw_pages.append(lines)

    if not any(raw_pages):
        raise ParseError("NO_TEXT_AFTER_OCR", "no extractable text (scanned PDF without OCR installed?)")

    # Repeated header/footer lines (ignoring digits) on >= 60% of pages are dropped.
    repeated: set[str] = set()
    if doc.page_count >= 2:
        line_counts: Counter[str] = Counter()
        for page_lines in raw_pages:
            for key in {re.sub(r"\d+", "#", t.strip().lower()) for t, _, _, k in page_lines if k == "text"}:
                line_counts[key] += 1
        repeated = {k for k, c in line_counts.items() if c >= max(2, 0.6 * doc.page_count) and len(k) < 120}

    body_size = statistics.median(sizes) if sizes else 10.0
    title = (doc.metadata or {}).get("title") or ""
    elements: list[Element] = []

    for pno, lines in enumerate(raw_pages, start=1):
        buffer: list[str] = []

        def flush(buffer: list[str] = buffer, page_no: int = pno) -> None:
            if buffer:
                text = _normalise("\n".join(buffer))
                if text:
                    elements.append(Element("text", text, page_no))
                buffer.clear()

        for text, size, bold, kind in lines:
            stripped = text.strip()
            if kind == "break":
                flush()
                continue
            if kind == "margin":
                continue
            if kind == "table":
                flush()
                elements.append(Element("table", stripped, pno))
                continue
            key = re.sub(r"\d+", "#", stripped.lower())
            if key in repeated or _PAGE_NUM.match(stripped):
                continue
            numbered = _NUMBERED.match(stripped)
            is_big = size >= body_size * 1.15
            short = len(stripped) <= 90 and not stripped.endswith((".", ",", ";", ":"))
            if short and (is_big or (bold and (numbered or len(stripped.split()) <= 8))):
                flush()
                if numbered:
                    level = numbered.group(1).count(".") + 1
                elif size >= body_size * 1.6:
                    level = 0
                else:
                    level = 1
                if level == 0 and not title:
                    title = stripped
                elements.append(Element("heading", _normalise(stripped), pno, level=level, font_size=size))
                continue
            # paragraph breaks: a line ending a sentence closes the paragraph
            buffer.append(stripped)
        flush()

    if not title:
        title = Path(str(path)).stem.replace("_", " ").replace("-", " ").title()
    return ParsedDocument(title=title, page_count=doc.page_count, elements=elements, ocr_pages=ocr_pages)
