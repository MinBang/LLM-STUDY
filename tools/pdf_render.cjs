// build_pdf.py가 부르는 도우미: 만들어 둔 웹사이트(docs/)의 페이지를 브라우저로 열어 A4 PDF로 인쇄한다.
// 사용: node tools/pdf_render.cjs <작업 목록 JSON>
//   JSON: { base, site, cacheDir, jobs: [{ url | html, out, footer }] }
//   - base: 로컬 서버 주소(예: http://127.0.0.1:8123/), site: 실제 사이트 주소(PDF 속 링크를 이 주소로 바꾼다)
//   - cacheDir: PDF용으로 줄여 둔 그림(JPEG)이 있는 폴더. 같은 경로의 파일이 있으면 원본 PNG 대신 쓴다
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

// PDF에는 고정 글꼴(나눔고딕, DejaVu Sans Mono)을 쓴다. 웹 글꼴(Noto Sans KR)은 가변 글꼴이라 PDF에 글꼴로 넣지 못하고
// 글자 하나하나를 그림처럼 그려 넣어 파일이 커지기 때문이다.
function fontCSS(base) {
  const u = (f) => `url("${base}__pdf_fonts/${f}")`;
  return `@font-face { font-family: "PDFKR"; src: ${u("NanumGothicLight.ttf")}; font-weight: 300; }
    @font-face { font-family: "PDFKR"; src: ${u("NanumGothic.ttf")}; font-weight: 400; }
    @font-face { font-family: "PDFKR"; src: ${u("NanumGothicBold.ttf")}; font-weight: 700; }
    @font-face { font-family: "PDFMono"; src: ${u("DejaVuSansMono.ttf")}; font-weight: 400; }
    @font-face { font-family: "PDFMono"; src: ${u("DejaVuSansMono-Bold.ttf")}; font-weight: 700; }
    :root, [data-md-color-scheme] { --md-text-font: "PDFKR"; --md-code-font: "PDFMono"; }
    body, .md-typeset { font-family: "PDFKR", sans-serif; }
    code, pre, kbd, .md-typeset code, .md-typeset pre { font-family: "PDFMono", "PDFKR", monospace; }`;
}

function footer(text) {
  return `<div style="font-family:'Noto Sans KR',sans-serif;font-size:7.5px;color:#777;width:100%;padding:0 14mm;
    display:flex;justify-content:space-between;"><span>${text}</span>
    <span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>`;
}

(async () => {
  const job = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1100, height: 1400 } });
  await page.route("**/*", async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    if (url.hostname.endsWith("fonts.googleapis.com") || url.hostname.endsWith("fonts.gstatic.com")) return route.abort();
    if (url.pathname.startsWith("/__pdf_fonts/")) {
      return route.fulfill({ path: job.fonts[url.pathname.slice("/__pdf_fonts/".length)], contentType: "font/ttf" });
    }
    if (req.resourceType() === "image" && req.url().startsWith(job.base)) {
      const rel = decodeURIComponent(new URL(req.url()).pathname).replace(/^\//, "");
      const cached = path.join(job.cacheDir, rel);
      if (fs.existsSync(cached)) {
        return route.fulfill({ path: cached, contentType: "image/jpeg" });
      }
    }
    return route.continue();
  });
  for (const j of job.jobs) {
    if (j.html) {
      await page.setContent(j.html, { waitUntil: "networkidle" });
    } else {
      await page.goto(j.url, { waitUntil: "networkidle" });
    }
    await page.emulateMedia({ media: "print" });
    await page.addStyleTag({ content: fontCSS(job.base) });
    await page.evaluate(([base, site]) => {
      document.querySelectorAll("details").forEach((d) => { d.open = true; });           // 접어 둔 답도 PDF에 싣는다
      document.querySelectorAll("a[href]").forEach((a) => {                                // 링크는 실제 사이트 주소로
        if (a.href.startsWith(base)) a.href = site + a.href.slice(base.length);
      });
      document.querySelectorAll("img[loading=lazy]").forEach((img) => { img.loading = "eager"; });
    }, [job.base, job.site]);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForLoadState("networkidle");
    await page.pdf({
      path: j.out, format: "A4", printBackground: true,
      margin: { top: "16mm", bottom: "16mm", left: "14mm", right: "14mm" },
      displayHeaderFooter: !j.html, headerTemplate: "<div></div>", footerTemplate: footer(j.footer || ""),
    });
    process.stdout.write(".");
  }
  process.stdout.write("\n");
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
