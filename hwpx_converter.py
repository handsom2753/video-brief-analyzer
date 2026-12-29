"""Convert Word (.docx) documents into Korean Hangul (.hwpx) format."""

from __future__ import annotations

import html
import zipfile
from typing import List

from docx import Document


_MIMETYPE = "application/hwp+zip"

_CONTAINER_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<ocf:container xmlns:ocf="urn:oasis:names:tc:opendocument:xmlns:container">
  <ocf:rootfiles>
    <ocf:rootfile full-path="Contents/content.hpf" media-type="application/hwpml-package+xml"/>
  </ocf:rootfiles>
</ocf:container>
"""

_CONTENT_HPF = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<opf:package xmlns:opf="http://www.idpf.org/2007/opf/" version="" unique-identifier="" id="">
  <opf:metadata>
    <opf:title>상세 분석 정리</opf:title>
    <opf:language>ko</opf:language>
  </opf:metadata>
  <opf:manifest>
    <opf:item id="header" href="Contents/header.xml" media-type="application/xml"/>
    <opf:item id="section0" href="Contents/section0.xml" media-type="application/xml"/>
  </opf:manifest>
  <opf:spine>
    <opf:itemref idref="header" linear="yes"/>
    <opf:itemref idref="section0" linear="yes"/>
  </opf:spine>
</opf:package>
"""

_HEADER_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<hh:head xmlns:hh="http://www.hancom.co.kr/hwpml/2011/head" version="1.4" secCnt="1">
  <hh:beginNum page="1" footnote="1" endnote="1" pic="1" tbl="1" equation="1"/>
  <hh:refList>
    <hh:fontfaces itemCnt="1">
      <hh:fontface lang="HANGUL" fontCnt="1">
        <hh:font id="0" face="맑은 고딕" type="TTF" isEmbedded="0"/>
      </hh:fontface>
    </hh:fontfaces>
    <hh:charProperties itemCnt="2">
      <hh:charPr id="0" height="1000" textColor="#000000" shadeColor="none" useFontSpace="0" useKerning="0" symMark="NONE" borderFillIDRef="0">
        <hh:fontRef hangul="0" latin="0" hanja="0" japanese="0" other="0" symbol="0" user="0"/>
      </hh:charPr>
      <hh:charPr id="1" height="1300" textColor="#000000" shadeColor="none" useFontSpace="0" useKerning="0" symMark="NONE" borderFillIDRef="0">
        <hh:fontRef hangul="0" latin="0" hanja="0" japanese="0" other="0" symbol="0" user="0"/>
        <hh:bold/>
      </hh:charPr>
    </hh:charProperties>
    <hh:paraProperties itemCnt="1">
      <hh:paraPr id="0" tabPrIDRef="0" condense="0" fontLineHeight="0" snapToGrid="1" suppressLineNumbers="0" checked="0">
        <hh:align horizontal="JUSTIFY" vertical="BASELINE"/>
        <hh:lineSpacing type="PERCENT" value="160" unit="HWPUNIT"/>
      </hh:paraPr>
    </hh:paraProperties>
  </hh:refList>
</hh:head>
"""


def _build_section_xml(paragraphs: List[tuple[str, bool]]) -> str:
    """Build Contents/section0.xml from (text, is_heading) tuples."""
    p_xml_list: List[str] = []
    for idx, (text, is_heading) in enumerate(paragraphs):
        escaped = html.escape(text)
        char_pr = "1" if is_heading else "0"
        p_xml_list.append(
            f'  <hp:p id="{idx}" paraPrIDRef="0" styleIDRef="0" pageBreak="0" columnBreak="0" merged="0">\n'
            f'    <hp:run charPrIDRef="{char_pr}">\n'
            f'      <hp:t>{escaped}</hp:t>\n'
            f'    </hp:run>\n'
            f'  </hp:p>'
        )

    body = "\n".join(p_xml_list)
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<hs:sec xmlns:hs="http://www.hancom.co.kr/hwpml/2011/section"\n'
        '        xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">\n'
        f"{body}\n"
        "</hs:sec>\n"
    )


def convert_docx_to_hwpx(docx_path: str, hwpx_path: str) -> str:
    """Read a .docx file and write a standard .hwpx (Hangul) file."""
    doc = Document(docx_path)
    paragraphs: List[tuple[str, bool]] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            paragraphs.append(("", False))
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        is_heading = "heading" in style_name or "title" in style_name or "제목" in style_name
        paragraphs.append((text, is_heading))

    # Include table contents as readable lines
    for table in doc.tables:
        paragraphs.append(("", False))
        for row in table.rows:
            row_text = " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
            if row_text.strip(" |"):
                paragraphs.append((row_text, False))

    if not paragraphs:
        paragraphs.append(("내용이 없습니다.", False))

    section_xml = _build_section_xml(paragraphs)

    with zipfile.ZipFile(hwpx_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", _MIMETYPE, compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", _CONTAINER_XML)
        zf.writestr("Contents/content.hpf", _CONTENT_HPF)
        zf.writestr("Contents/header.xml", _HEADER_XML)
        zf.writestr("Contents/section0.xml", section_xml)

    return hwpx_path
