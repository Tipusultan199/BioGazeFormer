/* BioGazeFormer documentation website: theme, menu, search, copy buttons, section highlighting. No dependencies. */
(function () {
  "use strict";
  var root = document.documentElement;
  var body = document.body;

  /* ---------------------------------------------------------------- theme */
  function systemDark() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function theme() {
    return root.getAttribute("data-theme") || (systemDark() ? "dark" : "light");
  }
  function announceTheme() {
    document.dispatchEvent(new CustomEvent("themechange", { detail: { theme: theme() } }));
    document.querySelectorAll(".theme-btn").forEach(function (b) {
      b.setAttribute("aria-label", theme() === "dark" ? "Switch to light theme" : "Switch to dark theme");
    });
  }
  document.querySelectorAll(".theme-btn").forEach(function (b) {
    b.addEventListener("click", function () {
      var next = theme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("bgf-theme", next); } catch (e) { /* storage unavailable */ }
      announceTheme();
    });
  });
  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    var onChange = function () { if (!root.getAttribute("data-theme")) { announceTheme(); } };
    if (mq.addEventListener) { mq.addEventListener("change", onChange); } else if (mq.addListener) { mq.addListener(onChange); }
  }
  announceTheme();

  /* ---------------------------------------------------------------- menu drawer */
  var menuBtn = document.querySelector(".menu-btn");
  function setNav(open) {
    body.classList.toggle("nav-open", open);
    if (menuBtn) { menuBtn.setAttribute("aria-expanded", open ? "true" : "false"); }
    if (open) {
      var first = document.querySelector(".drawer a, .drawer button");
      if (first) { first.focus(); }
    }
  }
  if (menuBtn) { menuBtn.addEventListener("click", function () { setNav(!body.classList.contains("nav-open")); }); }
  document.querySelectorAll(".scrim, .drawer-close").forEach(function (el) {
    el.addEventListener("click", function () { setNav(false); if (menuBtn) { menuBtn.focus(); } });
  });
  document.querySelectorAll(".drawer a").forEach(function (a) {
    a.addEventListener("click", function () { setNav(false); });
  });

  /* ---------------------------------------------------------------- copy buttons */
  var copyIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" ' +
    'stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"/>' +
    '<path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>';
  function copyText(text, done) {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(done, function () { fallbackCopy(text); done(); });
    } else { fallbackCopy(text); done(); }
  }
  function fallbackCopy(text) {
    var ta = document.createElement("textarea");
    ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    try { document.execCommand("copy"); } catch (e) { /* copy unavailable */ }
    document.body.removeChild(ta);
  }
  document.querySelectorAll("pre").forEach(function (pre) {
    var code = pre.querySelector("code");
    if (!code) { return; }
    var btn = document.createElement("button");
    btn.type = "button"; btn.className = "copy-btn"; btn.innerHTML = copyIcon + "<span>Copy</span>";
    btn.setAttribute("aria-label", "Copy code");
    btn.addEventListener("click", function () {
      copyText(code.innerText.replace(/\n$/, ""), function () {
        btn.classList.add("done"); btn.lastChild.textContent = "Copied";
        setTimeout(function () { btn.classList.remove("done"); btn.lastChild.textContent = "Copy"; }, 1600);
      });
    });
    pre.appendChild(btn);
  });

  /* ---------------------------------------------------------------- search */
  var INDEX = window.SEARCH_INDEX || [];
  var searchBox = document.querySelector(".search");
  var input = document.querySelector(".search-input");
  var results = document.querySelector(".search-results");
  var searchBtn = document.querySelector(".search-btn");
  var active = -1;

  function norm(s) { return s.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, ""); }
  INDEX.forEach(function (e) { e._t = norm(e.title); e._x = norm(e.text); e._p = norm(e.page); });

  function snippet(text, terms) {
    var low = norm(text), pos = -1;
    for (var i = 0; i < terms.length && pos < 0; i++) { pos = low.indexOf(terms[i]); }
    var start = Math.max(0, pos - 50);
    var s = (start > 0 ? "…" : "") + text.slice(start, start + 150) + (start + 150 < text.length ? "…" : "");
    return s;
  }
  function highlight(el, text, terms) {
    var low = norm(text), i = 0;
    while (i < text.length) {
      var best = -1, len = 0;
      terms.forEach(function (t) {
        var p = low.indexOf(t, i);
        if (p >= 0 && (best < 0 || p < best)) { best = p; len = t.length; }
      });
      if (best < 0) { el.appendChild(document.createTextNode(text.slice(i))); break; }
      el.appendChild(document.createTextNode(text.slice(i, best)));
      var m = document.createElement("mark"); m.textContent = text.slice(best, best + len); el.appendChild(m);
      i = best + len;
    }
  }
  function render(q) {
    results.innerHTML = ""; active = -1;
    var terms = norm(q).split(/\s+/).filter(function (t) { return t.length > 0; });
    if (!terms.length) { results.classList.remove("open"); return; }
    var hits = [];
    INDEX.forEach(function (e) {
      var all = e._t + " " + e._p + " " + e._x, ok = true, score = 0;
      terms.forEach(function (t) {
        if (all.indexOf(t) < 0) { ok = false; }
        if (e._t.indexOf(t) >= 0) { score += 10; }
        if (e._p.indexOf(t) >= 0) { score += 3; }
        if (e._x.indexOf(t) >= 0) { score += 1; }
      });
      if (ok) { hits.push({ e: e, score: score }); }
    });
    hits.sort(function (a, b) { return b.score - a.score; });
    if (!hits.length) {
      var none = document.createElement("div"); none.className = "r-empty";
      none.textContent = "No matches for “" + q + "”"; results.appendChild(none);
    }
    hits.slice(0, 9).forEach(function (h) {
      var a = document.createElement("a"); a.href = h.e.url; a.setAttribute("role", "option");
      var p = document.createElement("span"); p.className = "r-page"; p.textContent = h.e.page; a.appendChild(p);
      var t = document.createElement("span"); t.className = "r-title"; highlight(t, h.e.title, terms); a.appendChild(t);
      var s = document.createElement("span"); s.className = "r-snip"; highlight(s, snippet(h.e.text, terms), terms);
      a.appendChild(s);
      results.appendChild(a);
    });
    results.classList.add("open");
  }
  function move(d) {
    var items = results.querySelectorAll("a");
    if (!items.length) { return; }
    if (active >= 0) { items[active].classList.remove("active"); }
    active = (active + d + items.length) % items.length;
    items[active].classList.add("active");
    items[active].scrollIntoView({ block: "nearest" });
  }
  if (input && results) {
    input.addEventListener("input", function () { render(input.value.trim()); });
    input.addEventListener("focus", function () { if (input.value.trim()) { render(input.value.trim()); } });
    input.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowDown") { ev.preventDefault(); move(1); }
      else if (ev.key === "ArrowUp") { ev.preventDefault(); move(-1); }
      else if (ev.key === "Enter") {
        var items = results.querySelectorAll("a");
        var target = items[active >= 0 ? active : 0];
        if (target) { window.location.href = target.href; closeSearch(); }
      } else if (ev.key === "Escape") { closeSearch(); input.blur(); }
    });
    document.addEventListener("click", function (ev) {
      if (searchBox && !searchBox.contains(ev.target) && ev.target !== searchBtn && !(searchBtn && searchBtn.contains(ev.target))) {
        results.classList.remove("open");
        if (searchBox.classList.contains("open")) { searchBox.classList.remove("open"); }
      }
    });
    results.addEventListener("click", function () { closeSearch(); });
  }
  function closeSearch() {
    if (results) { results.classList.remove("open"); }
    if (searchBox) { searchBox.classList.remove("open"); }
  }
  if (searchBtn && searchBox) {
    searchBtn.addEventListener("click", function () {
      searchBox.classList.toggle("open");
      if (searchBox.classList.contains("open")) { input.focus(); }
    });
  }
  document.addEventListener("keydown", function (ev) {
    var tag = (ev.target && ev.target.tagName) || "";
    if (ev.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(tag) && input) {
      ev.preventDefault();
      if (searchBox && getComputedStyle(searchBox).display === "none") { searchBox.classList.add("open"); }
      input.focus(); input.select();
    }
    if (ev.key === "Escape" && body.classList.contains("nav-open")) { setNav(false); if (menuBtn) { menuBtn.focus(); } }
  });

  /* ---------------------------------------------------------------- section highlighting in the sidebar */
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll(".doc-layout > .sidebar .toc a"));
  if (tocLinks.length && "IntersectionObserver" in window) {
    var byId = {};
    tocLinks.forEach(function (a) { byId[decodeURIComponent(a.hash.slice(1))] = a; });
    var heads = Array.prototype.slice.call(document.querySelectorAll(".doc h2[id]"));
    var visible = {};
    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { visible[en.target.id] = en.isIntersecting; });
      var current = null;
      for (var i = 0; i < heads.length; i++) {
        if (heads[i].getBoundingClientRect().top < 140) { current = heads[i].id; }
      }
      if (!current && heads.length) { current = heads[0].id; }
      tocLinks.forEach(function (a) { a.classList.remove("active"); });
      if (current && byId[current]) { byId[current].classList.add("active"); }
    }, { rootMargin: "-80px 0px -60% 0px", threshold: [0, 1] });
    heads.forEach(function (h) { obs.observe(h); });
  }
})();
