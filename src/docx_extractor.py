"""Extract body paragraphs and tables in document order, using numbered blocks."""
from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table


def extract_docx_chunks(path):
    document = Document(path)
    chunks = []
    heading = ''
    block = 0
    for element in document.element.body.iterchildren():
        if element.tag == qn('w:p'):
            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()
            if not text:
                continue
            if paragraph.style and paragraph.style.name.startswith('Heading'):
                heading = text
        elif element.tag == qn('w:tbl'):
            table = Table(element, document)
            text = '\n'.join(' | '.join(cell.text.strip() for cell in row.cells) for row in table.rows)
            if not text.strip():
                continue
        else:
            continue
        block += 1
        for offset in range(0, len(text), 900):
            excerpt = text[offset:offset+1050]
            chunks.append(dict(chunk_id=f'docx_{block}_{offset}', page_number=block-1,
                               content_type='text', text=(f'Section: {heading}\n' if heading else '')+excerpt))
            if offset+1050 >= len(text):
                break
    return chunks, block