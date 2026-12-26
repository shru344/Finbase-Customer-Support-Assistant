from pathlib import Path
from typing import List, Dict

import pymupdf


# Directory containing the six FinBase PDF documents
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_documents() -> List[Dict]:
    """
    Load all PDF documents and extract text page by page.

    Returns:
        A list of dictionaries containing:
        - text: Extracted page text
        - source: PDF filename
        - page: Page number
    """

    documents = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {DATA_DIR}"
        )

    for pdf_path in pdf_files:
        pdf_document = pymupdf.open(pdf_path)

        try:
            for page_number, page in enumerate(pdf_document, start=1):
                text = page.get_text("text").strip()

                if not text:
                    continue

                documents.append({
                    "text": text,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number
                    }
                })

        finally:
            pdf_document.close()

    return documents


if __name__ == "__main__":
    loaded_documents = load_documents()

    print(f"Total pages extracted: {len(loaded_documents)}")

    for document in loaded_documents:
        print(
            f"\nSource: {document['metadata']['source']}"
            f" | Page: {document['metadata']['page']}"
        )
        print(document["text"][:300])
