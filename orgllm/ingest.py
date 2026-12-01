"""Turn PDF, DOCX, TXT and Markdown files into (section, text) chunks."""
import io
import re
from pathlib import Path

import docx
import pdfplumber

ALLOWED = {".pdf", ".docx", ".txt", ".md"}
MAX_WORDS = 160


def _split_long(text, limit=MAX_WORDS):
    """Split long text between sentences, keeping the original line breaks."""
    parts, current, size = [], "", 0
    for line in text.splitlines():
        separator = "\n"
        for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
            words = piece.split()
            while words:
                if size and size + len(words) > limit:
                    parts.append(current)
                    current, size = "", 0
                take, words = words[:limit], words[limit:]
                current += (separator if current else "") + " ".join(take)
                size += len(take)
                separator = " "
    if current:
        parts.append(current)
    return parts


def chunk_markdown(text):
    sections, heading, lines = [], "General", []
    for line in text.splitlines():
        match = re.match(r"^#{1,6}\s+(.*)", line)
        if match:
            sections.append((heading, "\n".join(lines)))
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines)))
    return [(h, part) for h, body in sections for part in _split_long(body.strip())]


def _list_position(document, paragraph):
    """(list id, level) if Word numbers this paragraph automatically, else None."""
    sources = [paragraph._p.pPr]
    style = paragraph.style
    while style is not None:
        sources.append(style.element.pPr)
        style = style.base_style
    number = level = None
    for properties in sources:
        numbering = None if properties is None else properties.numPr
        if numbering is None:
            continue
        if number is None and numbering.numId is not None:
            number = numbering.numId.val
        if level is None and numbering.ilvl is not None:
            level = numbering.ilvl.val
    if not number:
        return None
    level = level or 0
    root = document.part.numbering_part.element
    abstract = root.xpath(f'./w:num[@w:numId="{number}"]/w:abstractNumId/@w:val')
    if not abstract:
        return None
    kind = root.xpath(f'./w:abstractNum[@w:abstractNumId="{abstract[0]}"]'
                      f'/w:lvl[@w:ilvl="{level}"]/w:numFmt/@w:val')
    return (number, level) if kind and kind[0] not in ("bullet", "none") else None


def _docx_to_markdown(data):
    document = docx.Document(io.BytesIO(data))
    out, counters = [], {}
    for block in document.iter_inner_content():
        if isinstance(block, docx.text.paragraph.Paragraph):
            style = block.style.name if block.style is not None else ""
            prefix = "# " if style.startswith(("Heading", "Title")) else ""
            if prefix:
                counters.clear()  # steps restart under each heading
            elif block.text.strip() and (position := _list_position(document, block)):
                counters[position] = counters.get(position, 0) + 1
                prefix = f"{counters[position]}. "
            out.append(prefix + block.text)
        else:  # table
            out.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
    return "\n".join(out)


def extract_chunks(filename, data):
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        raise ValueError(f"Unsupported file type: {ext or 'none'}")
    if ext == ".pdf":
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return [(f"Page {number}", part)
                    for number, page in enumerate(pdf.pages, 1)
                    for part in _split_long((page.extract_text() or "").strip())]
    if ext == ".docx":
        return chunk_markdown(_docx_to_markdown(data))
    return chunk_markdown(data.decode("utf-8", errors="replace"))
