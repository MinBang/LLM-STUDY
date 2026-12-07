"""장마다, 막마다 PDF를 만듭니다.

만들어 둔 웹사이트(docs/)의 각 장 페이지를 브라우저(Playwright의 Chromium)로 열어 A4로 인쇄하고,
막마다 표지와 책갈피를 붙여 한 파일로 합칩니다. 결과는 저장소의 pdf/ 폴더에 두고,
build_site.py가 사이트를 만들 때 docs/pdf/로 옮기며 각 페이지에 'PDF 내려받기' 버튼을 붙입니다.

순서(저장소 최상위 폴더에서):
    python tools/build_site.py      # 1. 사이트를 만든다
    python tools/build_pdf.py       # 2. 사이트에서 PDF를 만든다(몇 분 걸립니다)
    python tools/build_site.py      # 3. PDF와 내려받기 버튼을 넣어 사이트를 다시 만든다

필요한 것: Node.js와 playwright(npm), pypdf, Pillow. 그림은 PDF 크기를 줄이려고 JPEG로 바꿔 넣습니다.
"""
import argparse
import datetime
import functools
import http.server
import json
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, ByteStringObject

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "docs"
PDF_DIR = ROOT / "pdf"
CACHE = ROOT / "build" / "pdf_images"
SITE_URL = "https://minbang.github.io/LLM-STUDY/"
BOOK = "딥러닝으로 배우는 자연어 처리"
MAX_WIDTH = 1300          # PDF에 넣는 그림의 최대 가로 픽셀(A4 본문 폭에서 180dpi 남짓)
JPEG_QUALITY = 80
KR_FONTS = Path(__import__("koreanize_matplotlib").__file__).parent / "fonts"   # 나눔고딕(그림과 같은 글꼴)
FONTS = {f: str(KR_FONTS / f) for f in ("NanumGothicLight.ttf", "NanumGothic.ttf", "NanumGothicBold.ttf")}
FONTS.update({f: f"/usr/share/fonts/truetype/dejavu/{f}" for f in ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf")})


def md_title(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.parent.name


def acts():
    """막마다 (폴더 이름, 막 제목, [(README 경로, 장인지)])를 웹사이트 목차와 같은 순서로."""
    out = []
    for name in ["act0-math", "act1-nlp-to-transformer"]:
        d = ROOT / name
        items = [(d / "README.md", False)] + [(c / "README.md", True) for c in sorted(d.glob("ch*")) if (c / "README.md").exists()]
        out.append((name, md_title(d / "README.md"), items))
    d = ROOT / "act2-transformer-everywhere"
    items = [(d / "README.md", False), (d / "ch00-prologue-everything-is-a-token" / "README.md", True)]
    for part in sorted(d.glob("part*")):
        items.append((part / "README.md", False))
        items += [(c / "README.md", True) for c in sorted(part.glob("ch*")) if (c / "README.md").exists()]
    items.append((d / "ch13-epilogue-multimodal" / "README.md", True))
    out.append((d.name, md_title(d / "README.md"), items))
    return out


def chapter_file(readme):
    """'1.9 스스로를 …' 장의 README → '1.9-self-attention.pdf'."""
    num = md_title(readme).split()[0]
    slug = re.sub(r"^ch\d+-", "", readme.parent.name)
    return f"{num}-{slug}.pdf"


def last_change(path):
    """그 장(또는 막) 폴더를 마지막으로 고친 커밋의 날짜. PDF의 날짜를 이것으로 정해, 내용이 같으면 같은 파일이 나오게 한다."""
    out = subprocess.run(["git", "log", "-1", "--format=%cs", "--", str(path)], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() or datetime.date.today().isoformat()


def finish(writer, title, date, dest):
    """메타데이터와 문서 ID를 내용에서만 정해(인쇄한 시각을 지워) 쓴다."""
    stamp = "D:" + date.replace("-", "") + "000000Z"
    writer.add_metadata({"/Title": title, "/Author": "MinBang", "/Subject": "CC BY 4.0", "/Creator": BOOK,
                         "/Producer": "tools/build_pdf.py", "/CreationDate": stamp, "/ModDate": stamp})
    ident = ByteStringObject(__import__("hashlib").md5(f"{title}|{date}".encode()).digest())
    writer._ID = ArrayObject([ident, ident])
    with open(dest, "wb") as fh:
        writer.write(fh)


def shrink_images():
    """docs/의 그림을 PDF용 JPEG로 줄여 build/pdf_images/에 같은 경로로 둔다(바뀐 그림만 다시 만든다)."""
    n = 0
    params = f"{MAX_WIDTH} {JPEG_QUALITY}"
    stamp = CACHE / ".params"
    if CACHE.exists() and (not stamp.exists() or stamp.read_text() != params):
        shutil.rmtree(CACHE)            # 줄이는 설정이 바뀌면 처음부터 다시 만든다
    CACHE.mkdir(parents=True, exist_ok=True)
    stamp.write_text(params)
    for src in list(SITE_DIR.rglob("*.png")) + list(SITE_DIR.rglob("*.jpg")):
        rel = src.relative_to(SITE_DIR)
        if rel.parts[0] == "assets":
            continue
        dst = CACHE / rel
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(src)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        if im.width > MAX_WIDTH:
            im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.LANCZOS)
        im.save(dst, "JPEG", quality=JPEG_QUALITY, optimize=True)
        n += 1
    return n


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(directory):
    handler = functools.partial(QuietHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


def cover_html(act_title, chapters, edition):
    rows = "".join(f"<li>{t}</li>" for t in chapters)
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><style>
      body {{ font-family: 'PDFKR', sans-serif; color: #191919; margin: 0; }}
      .wrap {{ padding: 28mm 6mm 0; }}
      .book {{ font-size: 15pt; color: #6a4ce2; font-weight: 700; letter-spacing: 0.02em; }}
      h1 {{ font-size: 26pt; line-height: 1.3; margin: 6mm 0 10mm; }}
      ol {{ font-size: 10.5pt; line-height: 1.75; padding-left: 5mm; list-style: none; color: #333; }}
      .foot {{ position: fixed; bottom: 0; left: 6mm; right: 6mm; font-size: 8.5pt; color: #666; line-height: 1.7;
               border-top: 1px solid #ddd; padding-top: 4mm; }}
    </style></head><body><div class="wrap">
      <div class="book">{BOOK}</div><h1>{act_title}</h1><ol>{rows}</ol></div>
      <div class="foot">웹사이트: {SITE_URL} · 저장소: https://github.com/MinBang/LLM-STUDY<br>
      글과 그림 CC BY 4.0, 코드 MIT · {edition} 판 · 실습 노트북은 웹사이트에서 보거나 Colab에서 실행하세요.</div>
    </body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default="node")
    args = ap.parse_args()
    if not (SITE_DIR / "index.html").exists():
        raise SystemExit("docs/가 없습니다. 먼저 python tools/build_site.py 를 실행하세요.")
    print(f"PDF용 그림 {shrink_images()}장을 줄였습니다.")
    httpd, base = serve(SITE_DIR)
    tmp = Path(tempfile.mkdtemp(prefix="pdf-"))
    if PDF_DIR.exists():
        shutil.rmtree(PDF_DIR)
    PDF_DIR.mkdir()
    plan, jobs, manifest = [], [], {}
    for act_dir, act_title, items in acts():
        parts = []
        for readme, is_chapter in items:
            rel_dir = readme.parent.relative_to(ROOT).as_posix()
            title = md_title(readme)
            out = (PDF_DIR / chapter_file(readme)) if is_chapter else (tmp / f"{rel_dir.replace('/', '_')}.pdf")
            jobs.append({"url": base + rel_dir + "/", "out": str(out), "footer": f"{BOOK} · {title}"})
            parts.append((title, out, last_change(readme.parent)))
            if is_chapter:
                manifest[rel_dir] = {"file": out.name, "download": f"LLM-STUDY_{out.name}",   # 한글 파일 이름은 일부 브라우저가 버린다
                                     "label": "이 장을 PDF로 내려받기"}
        cover = tmp / f"{act_dir}-cover.pdf"
        edition = last_change(ROOT / act_dir)
        jobs.append({"html": cover_html(act_title, [t for t, _, _ in parts[1:]], edition), "out": str(cover)})
        act_file = f"{act_dir}.pdf"
        manifest[act_dir] = {"file": act_file, "download": f"LLM-STUDY_{act_file}",
                             "label": "이 막 전체를 PDF로 내려받기"}
        plan.append((act_title, edition, cover, parts, PDF_DIR / act_file))
    job_file = tmp / "jobs.json"
    job_file.write_text(json.dumps({"base": base, "site": SITE_URL, "cacheDir": str(CACHE), "fonts": FONTS, "jobs": jobs},
                                   ensure_ascii=False), encoding="utf-8")
    print(f"페이지 {len(jobs)}개를 PDF로 인쇄합니다", end="", flush=True)
    subprocess.run([args.node, str(ROOT / "tools" / "pdf_render.cjs"), str(job_file)], check=True)
    httpd.shutdown()
    for act_title, edition, cover, parts, dest in plan:
        for title, f, date in parts:                       # 장 PDF마다 날짜와 ID를 내용에 맞게 정리
            finish(PdfWriter(clone_from=str(f)), f"{BOOK} — {title}", date, f)
        w = PdfWriter()
        w.append(str(cover))
        for title, f, _ in parts:
            w.append(str(f), outline_item=title)
        finish(w, f"{BOOK} — {act_title}", edition, dest)
        print(f"  {dest.name}: {len(PdfReader(str(dest)).pages)}쪽, {dest.stat().st_size / 1e6:.1f}MB")
    (PDF_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in PDF_DIR.glob("*.pdf"))
    print(f"PDF {len(list(PDF_DIR.glob('*.pdf')))}개, 모두 {total / 1e6:.1f}MB를 만들었습니다: {PDF_DIR}")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
