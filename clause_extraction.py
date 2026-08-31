import re
import pdfplumber

def extract_clauses_from_pdf(file_buffer):
    """
    Extract clauses from an in-memory PDF buffer.
    Performs text cleaning and splits into coherent clause blocks.
    """
    full_text = ""
    with pdfplumber.open(file_buffer) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                full_text += "\n" + page_text

    if not full_text.strip():
        return []

    # Clean redundant whitespace while keeping paragraph structure
    paragraphs = [p.strip() for p in full_text.split('\n\n') if p.strip()]

    clauses = []
    current_clause = []

    # Pattern detecting start of a new clause / section
    clause_header_pattern = re.compile(
        r'^(?:(?:section|article|clause)\s+\d+|[0-9]+(?:\.[0-9]+)*\.?|[A-Z][0-9]*\.\s+|(?:\([a-z0-9]+\))\s+)',
        re.IGNORECASE
    )

    for para in paragraphs:
        # Check if the paragraph starts a new clause or is a continuation
        if clause_header_pattern.match(para) and current_clause:
            joined = " ".join(current_clause).strip()
            if len(joined) > 20:
                clauses.append(joined)
            current_clause = [para]
        else:
            current_clause.append(para)

    if current_clause:
        joined = " ".join(current_clause).strip()
        if len(joined) > 20:
            clauses.append(joined)

    # Fallback if no clauses matched pattern
    if not clauses and paragraphs:
        clauses = [p for p in paragraphs if len(p) > 20]

    return clauses


