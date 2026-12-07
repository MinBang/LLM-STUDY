// 넓은 화면에서 왼쪽 메뉴(사이트 목차)를 접고 펼치는 버튼. 고른 상태는 브라우저에 기억해 다음 페이지에서도 유지한다.
(function () {
  var KEY = "llmstudy-nav-collapsed";
  var ICON_OPEN = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M3 4h18v2H3V4m0 7h12v2H3v-2m0 7h18v2H3v-2m15-9 4 3-4 3V9z"/></svg>';
  var ICON_CLOSED = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M3 4h18v2H3V4m6 7h12v2H9v-2m-6 7h18v2H3v-2m4-9-4 3 4 3V9z"/></svg>';

  function apply(collapsed) {
    document.body.classList.toggle("nav-collapsed", collapsed);
    var btn = document.querySelector(".nav-toggle");
    if (btn) {
      btn.innerHTML = collapsed ? ICON_OPEN : ICON_CLOSED;
      btn.title = collapsed ? "왼쪽 메뉴 펼치기" : "왼쪽 메뉴 접기";
      btn.setAttribute("aria-label", btn.title);
      btn.setAttribute("aria-pressed", collapsed ? "true" : "false");
    }
  }

  function setup() {
    var inner = document.querySelector(".md-header__inner");
    if (inner && !inner.querySelector(".nav-toggle")) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "md-header__button md-icon nav-toggle";
      btn.addEventListener("click", function () {
        var collapsed = !document.body.classList.contains("nav-collapsed");
        try { localStorage.setItem(KEY, collapsed ? "1" : "0"); } catch (e) { /* 저장할 수 없으면 이 페이지에서만 적용 */ }
        apply(collapsed);
      });
      inner.insertBefore(btn, inner.querySelector(".md-header__title"));
    }
    var saved = "0";
    try { saved = localStorage.getItem(KEY) || "0"; } catch (e) { /* 무시 */ }
    apply(saved === "1");
  }

  if (typeof document$ !== "undefined") { document$.subscribe(setup); }
  else if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", setup); }
  else { setup(); }
})();
