// 인쇄(PDF로 저장 포함)할 때는 접어 둔 답(<details>)을 모두 펼쳐 종이에도 나오게 하고, 인쇄가 끝나면 원래대로 접는다.
(function () {
  var opened = [];
  window.addEventListener("beforeprint", function () {
    opened = [];
    document.querySelectorAll("article details:not([open])").forEach(function (d) { d.open = true; opened.push(d); });
  });
  window.addEventListener("afterprint", function () {
    opened.forEach(function (d) { d.open = false; });
    opened = [];
  });
})();
