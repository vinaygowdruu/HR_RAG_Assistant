from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def make_pdf(path: Path, title: str, sections: list[tuple[str, list[str]]]) -> Path:
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"])]
    for heading, paras in sections:
        story.append(Paragraph(heading, styles["Heading2"]))
        for p in paras:
            story += [Paragraph(p, styles["BodyText"]), Spacer(1, 4)]
    SimpleDocTemplate(str(path), pagesize=A4, title=title).build(story)
    return path
