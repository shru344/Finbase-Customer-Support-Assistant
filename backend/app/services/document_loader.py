
from pathlib import Path
from typing import List, Dict, Tuple
import re

import pymupdf


DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SECTION_PATTERN = re.compile(
    r"^\s*(Section\s+\d+\s*:\s*.+?)\s*$",
    re.IGNORECASE | re.MULTILINE
)


def split_page_into_sections(
    text: str,
    current_section: str
) -> Tuple[List[Dict], str]:

    matches = list(SECTION_PATTERN.finditer(text))
    segments = []

    if not matches:
        if text.strip() and current_section != "General Information":
            segments.append({
                "text": text.strip(),
                "section": current_section
            })

        return segments, current_section

    # Preserve preceding text only when it belongs to
    # a section already identified on an earlier page.
    preceding_text = text[:matches[0].start()].strip()

    if preceding_text and current_section != "General Information":
        segments.append({
            "text": preceding_text,
            "section": current_section
        })

    # Split page content using actual section headings.
    for index, match in enumerate(matches):

        section_name = match.group(1).strip()

        start = match.start()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(text)

        section_text = text[start:end].strip()

        if section_text:
            segments.append({
                "text": section_text,
                "section": section_name
            })

        current_section = section_name

    return segments, current_section


def load_documents() -> List[Dict]:
    """
    Extract PDF content into section-specific segments.

    Each segment contains:
    - text
    - source
    - page
    - section
    """

    documents = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {DATA_DIR}"
        )

    for pdf_path in pdf_files:

        current_section = "General Information"

        pdf_document = pymupdf.open(pdf_path)

        try:
            for page_number, page in enumerate(
                pdf_document,
                start=1
            ):

                text = page.get_text("text").strip()

                if not text:
                    continue

                sections, current_section = (
                    split_page_into_sections(
                        text,
                        current_section
                    )
                )

                for section_data in sections:

                    documents.append({
                        "text": section_data["text"],
                        "metadata": {
                            "source": pdf_path.name,
                            "page": page_number,
                            "section": section_data["section"]
                        }
                    })

        finally:
            pdf_document.close()

    return documents


if __name__ == "__main__":

    loaded_documents = load_documents()

    print(
        f"Total section segments extracted: "
        f"{len(loaded_documents)}"
    )

    for document in loaded_documents:

        metadata = document["metadata"]

        print(
            f"\nSource: {metadata['source']}"
            f" | Page: {metadata['page']}"
            f" | Section: {metadata['section']}"
        )

        print(document["text"][:250])
