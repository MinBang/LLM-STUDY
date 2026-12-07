"""PDF 앞쪽(표지, 저자와 이 자료에 대하여, 차례)의 HTML. build_pdf.py가 쓴다.

표지 그림은 저자가 준 시안의 참새(옆면)에, 부리에 문 '말' 쪽지와 둘레에 흩어진 글자·숫자·소리 낱말을
더한 것입니다(강의가 다루는 언어, 그리고 2막의 7).
"""
import base64
from html import escape
from pathlib import Path

BOOK = "딥러닝으로 배우는 자연어 처리"
TAGLINE = "단어에서 트랜스포머까지, 그리고 그 너머"
AUTHOR = "민병준"
EMAIL = "okminkr@gmail.com"
SITE_URL = "https://minbang.github.io/LLM-STUDY/"
REPO_URL = "https://github.com/MinBang/LLM-STUDY"

INK, INK_2, DATA = "#191919", "#5a5a5a", "#6a4ce2"
PAPER = "#f6f1e6"

# ------------------------------------------------------------------ 표지 그림
# 참새는 저자가 준 시안(옆면)을 잘라 배경을 투명하게 만든 그림(tools/pdf_assets/cover_sparrow.png)이다.
# 부리 끝에 '말'이라고 적힌 쪽지의 모서리를 끼워, 참새가 말을 물어 오는 장면으로 꾸민다.
ART = Path(__file__).resolve().parent / "pdf_assets" / "cover_sparrow.png"


def sparrow_svg():
    data = base64.b64encode(ART.read_bytes()).decode()
    # 그림 좌표: 참새 그림(원본 391×475)을 (230, 12)에 놓는다. 부리 끝은 그림 안 (13, 176) 근처.
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 640 500" width="100%">
  <g font-family="PDFSerif, serif" fill="#a1968a" opacity="0.8">
    <text x="48" y="96" font-size="40">가</text>
    <text x="138" y="58" font-size="24">A</text>
    <text x="176" y="136" font-size="28">7</text>
    <text x="34" y="190" font-size="20">ㄱ</text>
    <text x="64" y="356" font-size="20" font-style="italic">seven</text>
    <text x="196" y="40" font-size="18">ㅏ</text>
    <text x="22" y="282" font-size="16">말</text>
    <text x="600" y="120" font-size="20">ㅁ</text>
  </g>
  <ellipse cx="438" cy="482" rx="120" ry="11" fill="#e7dfd1"/>
  <g transform="translate(262,198) rotate(-13)">
    <path d="M-78,2 L2,0 L4,70 L-74,74 Z" fill="#fffdf7" stroke="#bcae97" stroke-width="1.6"/>
    <path d="M4,70 L-8,60 L-74,74" fill="none" stroke="#ddd2bf" stroke-width="1.2"/>
    <text x="-37" y="50" font-family="PDFSerif, serif" font-size="38" font-weight="700" fill="#6a4ce2" text-anchor="middle">말</text>
  </g>
  <image x="230" y="12" width="391" height="475" xlink:href="data:image/png;base64,{data}"/>
</svg>"""


def _page(body, extra_css=""):
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><style>
      @page {{ size: A4; margin: 0; }}
      html, body {{ margin: 0; padding: 0; }}
      body {{ font-family: 'PDFKR', sans-serif; color: {INK}; }}
      .sheet {{ width: 210mm; height: 297mm; box-sizing: border-box; position: relative; overflow: hidden; page-break-after: always; }}
      a {{ color: {DATA}; text-decoration: none; }}
      {extra_css}
    </style></head><body>{body}</body></html>"""


def cover_html(subtitle, edition):
    """표지: 위에 제목, 가운데 참새 그림, 아래에 웹사이트 주소와 판. subtitle은 막 이름이나 '통합본'."""
    css = f"""
      .cover {{ background: {PAPER}; padding: 30mm 22mm 0; }}
      .rule {{ height: 2.2mm; width: 34mm; background: {DATA}; margin-bottom: 9mm; }}
      .title {{ font-family: 'PDFSerif', serif; font-weight: 800; font-size: 38pt; line-height: 1.22; letter-spacing: -0.01em; margin: 0; }}
      .tag {{ font-family: 'PDFSerif', serif; font-size: 14pt; color: {INK_2}; margin: 6mm 0 0; }}
      .sub {{ display: inline-block; margin-top: 7mm; padding: 1.6mm 4mm; border: 0.5mm solid {DATA}; color: {DATA};
              font-size: 11.5pt; font-weight: 700; border-radius: 1mm; }}
      .art {{ position: absolute; left: 16mm; right: 16mm; top: 112mm; }}
      .foot {{ position: absolute; left: 22mm; right: 22mm; bottom: 20mm; display: flex; justify-content: space-between;
               align-items: flex-end; border-top: 0.35mm solid {INK}; padding-top: 4mm; }}
      .meta {{ font-size: 9pt; color: {INK_2}; line-height: 1.6; }}
    """
    body = f"""<div class="sheet cover">
      <div class="rule"></div>
      <h1 class="title">딥러닝으로 배우는<br>자연어 처리</h1>
      <p class="tag">{escape(TAGLINE)}</p>
      <div class="sub">{escape(subtitle)}</div>
      <div class="art">{sparrow_svg()}</div>
      <div class="foot"><div class="meta">{SITE_URL}</div><div class="meta">{edition} 판</div></div>
    </div>"""
    return _page(body, css)


def about_html(edition):
    """표지 다음 쪽: 저자 소개와 연락처, 이 자료의 취지와 라이선스, Claude로 만들었다는 것, 저장소 주소."""
    css = f"""
      .about {{ padding: 26mm 24mm; font-size: 10.2pt; line-height: 1.75; }}
      h2 {{ font-family: 'PDFSerif', serif; font-size: 15pt; margin: 0 0 4mm; padding-bottom: 2mm; border-bottom: 0.3mm solid #d9d2c5; }}
      section {{ margin-bottom: 11mm; }}
      .name {{ font-family: 'PDFSerif', serif; font-size: 13pt; font-weight: 700; margin: 0 0 2mm; }}
      p {{ margin: 0 0 2.6mm; }}
      table {{ border-collapse: collapse; font-size: 9.6pt; margin-top: 2mm; }}
      td {{ padding: 0.8mm 5mm 0.8mm 0; vertical-align: top; }}
      td:first-child {{ color: {INK_2}; white-space: nowrap; }}
      .cite {{ background: #f4f1ec; padding: 2.5mm 4mm; border-left: 1mm solid {DATA}; font-size: 9.4pt; margin: 3mm 0; }}
      .small {{ font-size: 9pt; color: {INK_2}; }}
    """
    body = f"""<div class="sheet about">
      <section>
        <h2>저자 소개</h2>
        <p class="name">{AUTHOR}</p>
        <p>세종대학교에서 박사과정을 마친 뒤, 한화시스템 사이버시큐리티팀에서 이상 탐지와 LLM 가드레일을 주로 연구·개발하고 있습니다.
           최근 LLM을 다시 공부하기 시작했습니다.</p>
        <table>
          <tr><td>연락처</td><td><a href="mailto:{EMAIL}">{EMAIL}</a></td></tr>
          <tr><td>웹사이트</td><td><a href="{SITE_URL}">{SITE_URL}</a></td></tr>
          <tr><td>저장소</td><td><a href="{REPO_URL}">{REPO_URL}</a></td></tr>
        </table>
      </section>
      <section>
        <h2>이 자료에 대하여</h2>
        <p>이 강의는 누구나 딥러닝과 자연어 처리를 원리부터 배울 수 있도록 <b>공공의 목적으로 공개한 자료</b>입니다.
           학생, 개발자, 연구자, 교사 누구나 무료로 읽고 실습할 수 있고, 학교 수업이나 사내 교육, 스터디 교재로 써도 됩니다.</p>
        <p>글과 그림은 <b>크리에이티브 커먼즈 저작자표시 4.0 국제(CC BY 4.0)</b>, 코드는 <b>MIT 라이선스</b>를 따릅니다.
           출처를 밝히기만 하면 복제, 수정, 재배포, 상업적 이용까지 자유롭게 할 수 있습니다. 옮겨 쓰거나 고쳐 쓸 때는 다음처럼 출처를 밝혀 주세요.</p>
        <div class="cite">출처: 『{BOOK}』, {AUTHOR}, {REPO_URL} (CC BY 4.0)</div>
        <p class="small">실습에 쓰는 데이터셋과 사전학습 모델, 그 모델이 만든 결과물은 이 라이선스에 포함되지 않으며 각자의 라이선스를 따릅니다.
           실습 노트북은 이 PDF에 넣지 않았습니다. 웹사이트에서 보거나 Colab에서 바로 실행할 수 있습니다.</p>
      </section>
      <section>
        <h2>Claude로 만든 자료입니다</h2>
        <p>이 강의는 Anthropic의 AI인 <b>Claude</b>를 개발 도구 <b>Claude Code</b>에서 활용해 만들었습니다.
           대상 독자와 장 구성, 문체와 형식 같은 큰 방향은 저자가 정하고 결과를 검토했습니다.
           본문과 그림, 실습 노트북, 용어 사전과 논문 계보는 Claude가 작성했고, 72개 노트북을 모두 실제로 실행해 본문의 수치를 그 출력에서 옮겼습니다.</p>
        <p>AI가 작성한 자료이므로 틀린 설명이나 어색한 문장이 있을 수 있습니다. 잘못된 곳을 발견하면 저장소의 이슈로 알려 주세요.</p>
        <table><tr><td>GitHub 저장소</td><td><a href="{REPO_URL}">{REPO_URL}</a></td></tr></table>
      </section>
      <p class="small" style="position:absolute; bottom:18mm; left:24mm;">{edition} 판 · 이 PDF는 웹사이트의 내용을 그대로 옮긴 것입니다. 표지의 참새는 저자의 시안을 바탕으로 했습니다.</p>
    </div>"""
    return _page(body, css)


def toc_html(title, groups):
    """차례. groups = [(묶음 제목 또는 None, [(항목 제목, 쪽 번호, 들여쓰기 여부)])]."""
    css = f"""
      .toc {{ padding: 24mm 24mm 18mm; }}
      h2 {{ font-family: 'PDFSerif', serif; font-size: 20pt; margin: 0 0 8mm; }}
      h3 {{ font-family: 'PDFSerif', serif; font-size: 12pt; color: {DATA}; margin: 6mm 0 2mm; }}
      .row {{ display: flex; font-size: 9.6pt; line-height: 1.95; }}
      .row.sub {{ padding-left: 5mm; color: #333; }}
      .row .t {{ flex: 0 1 auto; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .row .dots {{ flex: 1 1 auto; border-bottom: 0.25mm dotted #b7b0a4; margin: 0 2mm 2.2mm; }}
      .row .p {{ flex: 0 0 auto; color: {INK_2}; font-variant-numeric: tabular-nums; }}
      .sheet.toc {{ height: auto; min-height: 297mm; overflow: visible; }}
    """
    rows = []
    for head, items in groups:
        if head:
            rows.append(f"<h3>{escape(head)}</h3>")
        for name, page, sub in items:
            rows.append(f'<div class="row{" sub" if sub else ""}"><span class="t">{escape(name)}</span>'
                        f'<span class="dots"></span><span class="p">{page}</span></div>')
    return _page(f'<div class="sheet toc"><h2>{escape(title)}</h2>{"".join(rows)}</div>', css)
