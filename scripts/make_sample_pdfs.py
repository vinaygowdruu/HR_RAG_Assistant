"""Generate the fictional sample policy PDFs into data/raw/.

Usage:  python scripts/make_sample_pdfs.py [--out data/raw]
Requires the dev extra (reportlab).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).parent))
from sample_policies import COMPANY, POLICIES  # noqa: E402


def build(policy: dict, out_dir: Path) -> Path:
    path = out_dir / f"{policy['id']}.pdf"
    styles = getSampleStyleSheet()
    title = ParagraphStyle("T", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, spaceAfter=6)
    meta = ParagraphStyle(
        "M", parent=styles["Normal"], fontName="Helvetica", fontSize=9, textColor=colors.grey
    )
    h1 = ParagraphStyle(
        "H1", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=13, spaceBefore=10
    )
    h2 = ParagraphStyle(
        "H2", parent=styles["Heading3"], fontName="Helvetica-Bold", fontSize=11, spaceBefore=6
    )
    body = ParagraphStyle("B", parent=styles["BodyText"], fontName="Helvetica", fontSize=10, leading=14)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(20 * mm, 12 * mm, f"{COMPANY} - Internal - {policy['title']}")
        canvas.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")
        canvas.restoreState()

    story = [
        Paragraph(policy["title"], title),
        Paragraph(
            f"{COMPANY} &nbsp;|&nbsp; Effective from {policy['effective_from']} &nbsp;|&nbsp; "
            "Sample policy for demonstration only",
            meta,
        ),
        Spacer(1, 8),
    ]
    for heading, parts in policy["sections"]:
        level = heading.split(" ", 1)[0].count(".")
        story.append(
            Paragraph(heading, h2 if level >= 1 and not heading.split(" ", 1)[0].endswith(".") else h1)
        )
        for part in parts:
            if isinstance(part, tuple) and part[0] == "table":
                rows = part[1]
                t = Table(rows, hAlign="LEFT", repeatRows=1)
                t.setStyle(
                    TableStyle(
                        [
                            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
                            ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2F7")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ]
                    )
                )
                story += [Spacer(1, 4), t, Spacer(1, 6)]
            else:
                story.append(Paragraph(part, body))
                story.append(Spacer(1, 3))

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        title=policy["title"],
        author=COMPANY,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=22 * mm,
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for policy in POLICIES:
        print("wrote", build(policy, out))


if __name__ == "__main__":
    main()
