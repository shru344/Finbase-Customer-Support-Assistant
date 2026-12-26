import re


def preprocess_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove the Table of Contents up to the actual Section 1 heading.
    text = re.sub(
        r"Table of Contents.*?(?=^Section 1: (?!Payment Protocol Clause))",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE | re.MULTILINE
    )

    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    text = "\n".join(
        line.strip() for line in text.split("\n")
    )

    return text.strip()