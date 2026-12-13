"""
Generate the 5 sample complaint documents used for demos and tests.

Run from the project root:
    python scripts/make_sample_data.py
"""
from pathlib import Path

from docx import Document
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _make_pdf(path: Path, title: str, paragraphs: list[str]) -> None:
    """Create a PDF with a title and one paragraph per item."""
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"])]
    for text in paragraphs:
        # Paragraph reads text as mini-HTML, so avoid raw '&' and '<' in sample text
        story.append(Paragraph(text, styles["Normal"]))
        story.append(Spacer(1, 8))
    SimpleDocTemplate(str(path)).build(story)


def _make_docx(
    path: Path,
    title: str,
    paragraphs: list[str],
    table_rows: list[list[str]],
) -> None:
    """Create a Word document with a title, paragraphs and an optional table."""
    doc = Document()
    doc.add_heading(title, level=1)
    for text in paragraphs:
        doc.add_paragraph(text)

    # First row is the header. The loader will read each row as "a | b | c".
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        table.style = "Table Grid"
        for r, row in enumerate(table_rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value

    doc.save(str(path))


def _make_txt(path: Path, text: str) -> None:
    """Create a plain text file (always UTF-8)."""
    path.write_text(text, encoding="utf-8")


def create_sample_data(data_dir: Path = Path("data")) -> list[Path]:
    """Create the 5 sample complaint documents and return their paths."""
    data_dir = Path(data_dir)  # also accept a plain string
    data_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 001 - PDF - broadband drops, technician booked -> Technical Issue, In Progress
    path = data_dir / "complaint_001_broadband.pdf"
    _make_pdf(path, "Customer Complaint", [
        "Date: 2026-11-20",
        "Customer Name: Priya Sharma",
        "Email: priya.sharma@example.com",
        "Phone: +91 98200 12345",
        "Subject: Internet keeps disconnecting",
        "Description: My broadband connection drops 5-6 times every day since "
        "15 November. I work from home and keep missing meetings.",
        "Action Taken: Technician visit booked for 24 November.",
        "Current Status: In Progress",
        "Attachments: Speed test screenshot",
    ])
    created.append(path)

    # 002 - PDF - double charge already refunded, no phone -> Billing, Resolved
    path = data_dir / "complaint_002_double_charge.pdf"
    _make_pdf(path, "Customer Complaint", [
        "Date: 2026-11-18",
        "Customer Name: Anil Mehta",
        "Email: anil.mehta@example.com",
        "Subject: Charged twice for monthly plan",
        "Description: My card was charged Rs 799 twice for the November plan "
        "on 1 November. I raised a ticket on 2 November.",
        "Action Taken: Billing team confirmed the duplicate charge and refunded "
        "Rs 799 on 5 November. I have received the refund.",
        "Current Status: Resolved",
    ])
    created.append(path)

    # 003 - TXT - broken blender, wants a manager, status Open
    #       -> Product Defect; business rule will turn it into Escalated
    path = data_dir / "complaint_003_blender.txt"
    _make_txt(path, "\n".join([
        "Date: 2026-11-22",
        "Customer Name: Rahul Verma",
        "Email: rahul.verma@example.com",
        "Phone: +91 99300 45678",
        "Subject: Blender broke on second use",
        "Description: I bought the PowerMix 500 blender on 15 November. On the "
        "second use the jar cracked and the motor started smoking. This is a "
        "safety risk. I have emailed twice with no reply. I want this "
        "escalated to a manager immediately.",
        "Current Status: Open",
        "Attachments: Photo of the cracked jar, purchase invoice",
    ]))
    created.append(path)

    # 004 - DOCX with a table - late express delivery -> Delivery, Open
    path = data_dir / "complaint_004_late_delivery.docx"
    _make_docx(
        path,
        "Customer Complaint",
        [
            "Date: 2026-11-21",
            "Customer Name: Sneha Kulkarni",
            "Email: sneha.k@example.com",
            "Phone: +91 97690 11223",
            "Subject: Order delivered 10 days late",
            "Description: I paid extra for express delivery but my order arrived "
            "10 days after the promised date. Order details are in the table "
            "below. I would like a refund of the Rs 499 express delivery charge.",
            "Current Status: Open",
        ],
        [
            ["Order ID", "Item", "Promised", "Delivered"],
            ["ORD-7781", "Office chair", "2026-11-10", "2026-11-20"],
        ],
    )
    created.append(path)

    # 005 - PDF - compliment, not a complaint -> pipeline should skip it
    path = data_dir / "complaint_005_compliment.pdf"
    _make_pdf(path, "Customer Feedback", [
        "Date: 2026-11-25",
        "Customer Name: Meera Iyer",
        "Email: meera.iyer@example.com",
        "Subject: Thank you for the quick help",
        "Description: I want to thank your support agent Rohan, who fixed my "
        "account login issue within ten minutes. Great service, keep it up!",
        "Current Status: Closed",
    ])
    created.append(path)

    return created


if __name__ == "__main__":
    for file in create_sample_data():
        # stat() raises an error if the file was not really written
        print(f"Created: {file} ({file.stat().st_size} bytes)")