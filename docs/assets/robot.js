/* Robot task explorer: tool path in 3D, joint angles, gripper command and a table view of the five robot tasks.
   Data: window.ROBOT_DATA (assets/robot-data.js, made from 04_RobotTasks/tasks). No dependencies. */
(function () {
  "use strict";
  var DATA = window.ROBOT_DATA;
  var box = document.getElementById("explorer");
  if (!DATA || !box) { return; }

  var PRESETS = { "3d": { az: 200, el: 28 }, top: { az: 180, el: 90 }, side: { az: 270, el: 0 } };
  var state = { task: DATA.order[0], hidden: {}, cursor: null, view: { az: 200, el: 28 } };
  var tabs = box.querySelectorAll('[role="tab"]');
  var panel = box.querySelector('[role="tabpanel"]');
  var card = box.querySelector(".task-card");
  var canvas = box.querySelector(".space-canvas");
  var note = box.querySelector(".space-note");
  var jointsEl = box.querySelector("#chart-joints");
  var gripEl = box.querySelector("#chart-grip");
  var tip = box.querySelector("#chart-tip");
  var legend = box.querySelector(".legend");
  var tableBtn = box.querySelector(".table-toggle");
  var tableView = box.querySelector(".table-view");
  var viewBtns = box.querySelectorAll("[data-view]");
  var chartCard = box.querySelector(".chart-card");
  var geo = null;          // chart geometry of the current render

  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function h(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) { e.className = cls; }
    if (text !== undefined && text !== null) { e.textContent = text; }
    return e;
  }
  function fmt(v, d) { return (v < 0 ? "−" : "") + Math.abs(v).toFixed(d); }
  function pct(v) { return Math.round(v * 100) + "\u00a0%"; }
  function task() { return DATA.tasks[state.task]; }

  /* ---------------------------------------------------------------- task card */
  var icons = {
    reset: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/></svg>',
    file: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>'
  };
  function fact(value, label) {
    var f = h("div", "fact");
    f.appendChild(h("span", "v", value));
    f.appendChild(h("span", "l", label));
    return f;
  }
  function renderCard() {
    var d = task();
    card.innerHTML = "";
    card.appendChild(h("h3", null, state.task));
    card.appendChild(h("p", "action", d.action));
    var facts = h("div", "facts");
    facts.appendChild(fact(d.length.toFixed(1) + "\u00a0s", "recording"));
    facts.appendChild(fact(d.study.median.toFixed(1) + "\u00a0s", "execution in the study, median of " + d.study.n));
    facts.appendChild(fact(d.built, "built by"));
    facts.appendChild(fact(d.samples.toLocaleString("en-US"), "samples, about 25\u00a0ms apart"));
    card.appendChild(facts);
    var list = h("ul", "cmds");
    d.grip.slice(1).forEach(function (g) {
      var li = h("li");
      li.appendChild(h("span", "t", g[0].toFixed(1) + "\u00a0s"));
      li.appendChild(h("span", null, g[1] > 0.05 ? "gripper closes to " + pct(g[1]) : "gripper opens"));
      list.appendChild(li);
    });
    d.stops.forEach(function (s) {
      if (!s[1]) { return; }
      var li = h("li");
      li.appendChild(h("span", "t", s[0].toFixed(1) + "\u00a0s"));
      li.appendChild(h("span", null, "full stop with a " + s[1].toFixed(0) + "\u00a0s wait"));
      list.appendChild(li);
    });
    var plain = d.stops.filter(function (s) { return !s[1]; }).length;
    if (plain) {
      var li2 = h("li");
      li2.appendChild(h("span", "t", plain + "×"));
      li2.appendChild(h("span", null, d.stops.length === plain ? "full stops at the key poses" : "further full stops"));
      list.appendChild(li2);
    }
    if (list.children.length) { card.appendChild(list); }
    if (d.reset) {
      var r = h("p", "reset");
      r.innerHTML = icons.reset;
      r.appendChild(h("span", null, "The task moves its object: place it back on its spot before each replay."));
      card.appendChild(r);
    }
    var dl = h("div", "downloads");
    [["JSON", "tasks/" + state.task + ".json"], ["CSV", "tasks/" + state.task + ".csv"],
     ["Portable CSV", "portable/" + state.task + "_trajectory.csv"]].forEach(function (x) {
      var a = h("a");
      a.href = DATA.repo + "/" + x[1];
      a.innerHTML = icons.file;
      a.appendChild(document.createTextNode(x[0]));
      a.setAttribute("aria-label", x[0] + " file of " + state.task + " on GitHub");
      dl.appendChild(a);
    });
    card.appendChild(dl);
  }

  /* ---------------------------------------------------------------- 3D tool path */
  var bounds = null;
  function allPoints() {
    var pts = [[0, 0, 0], DATA.home.p];
    DATA.order.forEach(function (k) { var p = DATA.tasks[k].p; if (p) { pts = pts.concat(p); } });
    return pts;
  }
  function computeBounds() {
    var pts = allPoints(), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    pts.forEach(function (p) { for (var i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], p[i]); hi[i] = Math.max(hi[i], p[i]); } });
    var c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2], r = 0;
    pts.forEach(function (p) { r = Math.max(r, Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])); });
    bounds = { lo: lo, hi: hi, c: c, r: r, pts: pts };
  }
  function camera() {
    var az = state.view.az * Math.PI / 180, el = state.view.el * Math.PI / 180;
    return {
      r: [-Math.sin(az), Math.cos(az), 0],
      u: [-Math.sin(el) * Math.cos(az), -Math.sin(el) * Math.sin(az), Math.cos(el)]
    };
  }
  function draw3D() {
    if (!canvas) { return; }
    var dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W || !H) { return; }
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    var cam = camera(), lo = bounds.lo, hi = bounds.hi;

    // floor grid at the base level (z = 0), rounded out to 0.1 m
    var gx0 = Math.floor(Math.min(lo[0], 0) * 10) / 10, gx1 = Math.ceil(Math.max(hi[0], 0) * 10) / 10;
    var gy0 = Math.floor(Math.min(lo[1], 0) * 10) / 10, gy1 = Math.ceil(Math.max(hi[1], 0) * 10) / 10;

    // fit the projected paths, floor and axes into the canvas for the current view
    function ra(p) { return p[0] * cam.r[0] + p[1] * cam.r[1] + p[2] * cam.r[2]; }
    function ua(p) { return p[0] * cam.u[0] + p[1] * cam.u[1] + p[2] * cam.u[2]; }
    var a0 = 1e9, a1 = -1e9, b0 = 1e9, b1 = -1e9;
    bounds.pts.concat([[gx0, gy0, 0], [gx0, gy1, 0], [gx1, gy0, 0], [gx1, gy1, 0], [0, 0, 0.2]]).forEach(function (p) {
      var a = ra(p), b = ua(p);
      a0 = Math.min(a0, a); a1 = Math.max(a1, a); b0 = Math.min(b0, b); b1 = Math.max(b1, b);
    });
    var padX = 34, padT = 26, padB = task().p ? 24 : 62;   // Wave: room for the note below the scene
    var s = Math.min((W - 2 * padX) / Math.max(a1 - a0, 1e-6), (H - padT - padB) / Math.max(b1 - b0, 1e-6));
    var ca = (a0 + a1) / 2, cb = (b0 + b1) / 2, ox = W / 2, oy = padT + (H - padT - padB) / 2;
    function P(p) { return [ox + s * (ra(p) - ca), oy - s * (ua(p) - cb)]; }

    var ink = css("--ink"), muted = css("--muted"), hair = css("--hair"), axis = css("--axis");
    var surf = css("--surface"), active = css("--s1"), mutedPath = css("--path-muted"), font = css("--font");
    ctx.lineCap = "round"; ctx.lineJoin = "round";

    ctx.strokeStyle = hair; ctx.lineWidth = 1;
    ctx.beginPath();
    for (var x = gx0; x <= gx1 + 1e-9; x += 0.1) { var a = P([x, gy0, 0]), b = P([x, gy1, 0]); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); }
    for (var y = gy0; y <= gy1 + 1e-9; y += 0.1) { var a2 = P([gx0, y, 0]), b2 = P([gx1, y, 0]); ctx.moveTo(a2[0], a2[1]); ctx.lineTo(b2[0], b2[1]); }
    ctx.stroke();

    // base and axes (0.2 m)
    var o = P([0, 0, 0]);
    ctx.strokeStyle = axis; ctx.lineWidth = 1.5;
    [["x", [0.2, 0, 0]], ["y", [0, 0.2, 0]], ["z", [0, 0, 0.2]]].forEach(function (ax) {
      var e = P(ax[1]);
      ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(e[0], e[1]); ctx.stroke();
      ctx.fillStyle = muted; ctx.font = "600 11px " + font;
      ctx.fillText(ax[0], e[0] + 4, e[1] - 3);
    });
    ctx.fillStyle = muted;
    ctx.beginPath(); ctx.arc(o[0], o[1], 4, 0, Math.PI * 2); ctx.fill();
    ctx.font = "11px " + font;
    ctx.fillText("base", o[0] + 7, o[1] + 14);

    function polyline(pts, color, width) {
      ctx.strokeStyle = color; ctx.lineWidth = width;
      ctx.beginPath();
      pts.forEach(function (p, i) { var q = P(p); if (i) { ctx.lineTo(q[0], q[1]); } else { ctx.moveTo(q[0], q[1]); } });
      ctx.stroke();
    }
    DATA.order.forEach(function (k) {
      if (k !== state.task && DATA.tasks[k].p) { polyline(DATA.tasks[k].p, mutedPath, 1.6); }
    });
    var d = task();
    if (d.p) { polyline(d.p, active, 2.5); }

    function dot(p, fill, stroke, r) {
      var q = P(p);
      ctx.beginPath(); ctx.arc(q[0], q[1], r + 2, 0, Math.PI * 2); ctx.fillStyle = surf; ctx.fill();
      ctx.beginPath(); ctx.arc(q[0], q[1], r, 0, Math.PI * 2);
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke(); }
      return q;
    }
    // markers first, then each label on the side (right, left, above, below) that covers the fewest path points
    var marks = [{ q: dot(DATA.home.p, null, ink, 4.5), text: "Home" }];
    if (d.p) {
      d.marks.forEach(function (m) {
        marks.push({ q: dot(m.p, m.kind === "open" ? null : active, active, 5), text: m.label });
      });
    }
    var avoid = d.p ? d.p.map(P) : [], taken = [];
    ctx.font = "600 11.5px " + font;
    marks.forEach(function (m) {
      var q = m.q, w = ctx.measureText(m.text).width, best = null;
      [[9, 4], [-9 - w, 4], [-w / 2, -11], [-w / 2, 21], [7, -9], [-7 - w, -9], [7, 18], [-7 - w, 18]]
        .forEach(function (c, i) {
        var x0 = q[0] + c[0] - 3, y0 = q[1] + c[1] - 12, x1 = q[0] + c[0] + w + 3, y1 = q[1] + c[1] + 4;
        var score = i * 0.25;
        if (x0 < 0 || x1 > W || y0 < 0 || y1 > H) { score += 1000; }
        avoid.forEach(function (p) { if (p[0] > x0 && p[0] < x1 && p[1] > y0 && p[1] < y1) { score += 1; } });
        marks.forEach(function (n) {
          if (n !== m && n.q[0] > x0 - 6 && n.q[0] < x1 + 6 && n.q[1] > y0 - 6 && n.q[1] < y1 + 6) { score += 200; }
        });
        taken.forEach(function (r) { if (x0 < r[2] && x1 > r[0] && y0 < r[3] && y1 > r[1]) { score += 500; } });
        if (!best || score < best.score) { best = { score: score, x: q[0] + c[0], y: q[1] + c[1], r: [x0, y0, x1, y1] }; }
      });
      taken.push(best.r);
      ctx.lineWidth = 3; ctx.strokeStyle = surf; ctx.strokeText(m.text, best.x, best.y);
      ctx.fillStyle = ink; ctx.fillText(m.text, best.x, best.y);
    });
    if (d.p && state.cursor !== null && d.p[state.cursor]) {
      dot(d.p[state.cursor], ink, null, 4);
    }
    if (note) {
      note.textContent = d.p ? "" : state.task + " is defined by joint key poses, so it has no recorded tool path. " +
        "Gray: the paths of the other four tasks.";
    }
    canvas.setAttribute("aria-label", d.p
      ? "Tool path of " + state.task + " in the arm's base frame, with the paths of the other tasks in gray. Drag or use the arrow keys to rotate."
      : "Tool paths of Clock, Bottle, Fan and Plant in gray; " + state.task + " has joint key poses only.");
  }
  function setPreset(name) {
    state.view = { az: PRESETS[name].az, el: PRESETS[name].el };
    viewBtns.forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-view") === name ? "true" : "false"); });
    draw3D();
  }
  function clearPreset() { viewBtns.forEach(function (b) { b.setAttribute("aria-pressed", "false"); }); }
  if (canvas) {
    var drag = null;
    canvas.addEventListener("pointerdown", function (ev) {
      drag = { x: ev.clientX, y: ev.clientY, az: state.view.az, el: state.view.el };
      canvas.setPointerCapture(ev.pointerId);
    });
    canvas.addEventListener("pointermove", function (ev) {
      if (!drag) { return; }
      state.view.az = drag.az - (ev.clientX - drag.x) * 0.45;
      state.view.el = Math.max(-5, Math.min(90, drag.el + (ev.clientY - drag.y) * 0.35));
      clearPreset(); draw3D();
    });
    ["pointerup", "pointercancel"].forEach(function (n) { canvas.addEventListener(n, function () { drag = null; }); });
    canvas.addEventListener("dblclick", function () { setPreset("3d"); });
    canvas.addEventListener("keydown", function (ev) {
      var k = ev.key, step = ev.shiftKey ? 15 : 5;
      if (k === "ArrowLeft") { state.view.az += step; } else if (k === "ArrowRight") { state.view.az -= step; }
      else if (k === "ArrowUp") { state.view.el = Math.min(90, state.view.el + step); }
      else if (k === "ArrowDown") { state.view.el = Math.max(-5, state.view.el - step); }
      else { return; }
      ev.preventDefault(); clearPreset(); draw3D();
    });
    viewBtns.forEach(function (b) { b.addEventListener("click", function () { setPreset(b.getAttribute("data-view")); }); });
  }

  /* ---------------------------------------------------------------- charts */
  function niceRange(lo, hi) {
    var step = (hi - lo) > 150 ? 60 : 30;
    var a = Math.floor((lo - 6) / step) * step, b = Math.ceil((hi + 6) / step) * step;
    return { lo: Math.max(-180, a), hi: Math.min(180, b), step: step };
  }
  function svgOpen(w, hgt, label) {
    return '<svg viewBox="0 0 ' + w + " " + hgt + '" width="' + w + '" height="' + hgt + '" role="img" aria-label="' +
      label + '">';
  }
  function renderCharts() {
    var d = task(), W = Math.max(280, jointsEl.clientWidth), n = d.q.length, tEnd = d.length;
    var m = { l: 46, r: 14 }, top1 = 24, h1 = 232, top2 = 10, h2 = 66, bottom2 = 28;
    var H1 = top1 + h1 + 6, H2 = top2 + h2 + bottom2;
    var x = function (t) { return m.l + (W - m.l - m.r) * t / tEnd; };
    var lo = 1e9, hi = -1e9;
    d.q.forEach(function (row) { row.forEach(function (v, j) { if (!state.hidden[j]) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }); });
    if (lo > hi) { lo = -90; hi = 90; }
    var R = niceRange(lo, hi);
    var y1 = function (v) { return top1 + h1 * (R.hi - v) / (R.hi - R.lo); };
    var y2 = function (v) { return top2 + h2 * (1 - v); };
    var s1 = svgOpen(W, H1, "Joint angles of " + state.task + " over time"), s2 = svgOpen(W, H2, "Gripper command of " + state.task + " over time");

    // idle time before and after the replayed part
    [[0, d.span[0]], [d.span[1], tEnd]].forEach(function (sp) {
      if (sp[1] - sp[0] <= 0) { return; }
      s1 += '<rect class="idle" x="' + x(sp[0]) + '" y="' + top1 + '" width="' + (x(sp[1]) - x(sp[0])) + '" height="' + h1 + '"/>';
      s2 += '<rect class="idle" x="' + x(sp[0]) + '" y="' + top2 + '" width="' + (x(sp[1]) - x(sp[0])) + '" height="' + h2 + '"/>';
    });
    // y grid and ticks
    for (var v = R.lo; v <= R.hi + 1e-9; v += R.step) {
      var yy = Math.round(y1(v)) + 0.5;
      s1 += '<line class="grid-line" x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + yy + '" y2="' + yy + '"/>';
      s1 += '<text class="tick" x="' + (m.l - 8) + '" y="' + (yy + 4) + '" text-anchor="end">' + (v < 0 ? "−" + (-v) : v) + "°</text>";
    }
    [0, 0.5, 1].forEach(function (g) {
      var yy = Math.round(y2(g)) + 0.5;
      s2 += '<line class="grid-line" x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + yy + '" y2="' + yy + '"/>';
      s2 += '<text class="tick" x="' + (m.l - 8) + '" y="' + (yy + 4) + '" text-anchor="end">' + Math.round(g * 100) + "%</text>";
    });
    // x ticks (gripper chart carries the time axis)
    var xs = tEnd > 30 ? 5 : 5;
    for (var t = 0; t <= tEnd + 1e-9; t += xs) {
      var xx = Math.round(x(t)) + 0.5;
      s1 += '<line class="grid-line" x1="' + xx + '" x2="' + xx + '" y1="' + top1 + '" y2="' + (top1 + h1) + '"/>';
      s2 += '<line class="grid-line" x1="' + xx + '" x2="' + xx + '" y1="' + top2 + '" y2="' + (top2 + h2) + '"/>';
      s2 += '<text class="tick" x="' + xx + '" y="' + (top2 + h2 + 17) + '" text-anchor="middle">' + t + "</text>";
    }
    s2 += '<text class="axis-title" x="' + (W - m.r) + '" y="' + (top2 + h2 + 17) + '" text-anchor="end" dy="11">time (s)</text>';
    // reference lines: gripper commands (dashed, labeled) and full stops (dotted; waits labeled)
    var labels = [];
    d.grip.slice(1).forEach(function (g) { labels.push({ t: g[0], text: g[1] > 0.05 ? "close " + pct(g[1]) : "open", kind: "ref" }); });
    d.stops.forEach(function (st) { labels.push({ t: st[0], text: st[1] ? "wait " + st[1].toFixed(0) + "\u00a0s" : "", kind: "ref-stop" }); });
    labels.forEach(function (L) {
      var xx = x(L.t);
      s1 += '<line class="' + L.kind + '" x1="' + xx + '" x2="' + xx + '" y1="' + top1 + '" y2="' + (top1 + h1) + '"/>';
      s2 += '<line class="' + L.kind + '" x1="' + xx + '" x2="' + xx + '" y1="' + top2 + '" y2="' + (top2 + h2) + '"/>';
    });
    var placed = [];
    labels.filter(function (L) { return L.text; }).sort(function (a, b) { return a.t - b.t; }).forEach(function (L) {
      var xx = x(L.t), last = placed[placed.length - 1];
      if (last && xx - last.x < 7 * last.text.length + 10) { last.text += " · " + L.text; } else { placed.push({ x: xx, text: L.text }); }
    });
    placed.forEach(function (P) {
      var anchor = P.x > W - 120 ? "end" : "start", dx = anchor === "end" ? -4 : 4;
      s1 += '<text class="ref-label" x="' + (P.x + dx) + '" y="' + (top1 - 8) + '" text-anchor="' + anchor + '">' + P.text + "</text>";
    });
    // axes
    s1 += '<line class="axis-line" x1="' + m.l + '" x2="' + m.l + '" y1="' + top1 + '" y2="' + (top1 + h1) + '"/>';
    s2 += '<line class="axis-line" x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + (Math.round(y2(0)) + 0.5) + '" y2="' + (Math.round(y2(0)) + 0.5) + '"/>';
    s2 += '<line class="axis-line" x1="' + m.l + '" x2="' + m.l + '" y1="' + top2 + '" y2="' + (top2 + h2) + '"/>';
    // joint lines
    for (var j = 0; j < 6; j++) {
      if (state.hidden[j]) { continue; }
      var path = "";
      for (var i = 0; i < n; i++) { path += (i ? "L" : "M") + x(i * d.dt).toFixed(1) + " " + y1(d.q[i][j]).toFixed(1); }
      s1 += '<path class="series s' + (j + 1) + '" d="' + path + '"/>';
    }
    // gripper step line and wash
    var gp = "M" + x(0).toFixed(1) + " " + y2(d.grip[0][1]).toFixed(1);
    d.grip.slice(1).forEach(function (g) { gp += "H" + x(g[0]).toFixed(1) + "V" + y2(g[1]).toFixed(1); });
    gp += "H" + x(tEnd).toFixed(1);
    s2 += '<path class="grip-area" d="' + gp + "V" + y2(0).toFixed(1) + "H" + x(0).toFixed(1) + 'Z"/>';
    s2 += '<path class="grip-line" d="' + gp + '"/>';
    // crosshair layer
    s1 += '<g class="cursor" visibility="hidden"><line class="cross" y1="' + top1 + '" y2="' + (top1 + h1) + '"/>';
    for (var k = 0; k < 6; k++) { s1 += '<circle class="cross-dot f' + (k + 1) + '" r="4.5"/>'; }
    s1 += "</g>";
    s2 += '<g class="cursor" visibility="hidden"><line class="cross" y1="' + top2 + '" y2="' + (top2 + h2) + '"/><circle class="cross-dot" r="4.5"/></g>';
    s1 += '<rect class="hit" x="' + m.l + '" y="0" width="' + (W - m.l - m.r) + '" height="' + H1 + '" fill="transparent"/></svg>';
    s2 += '<rect class="hit" x="' + m.l + '" y="0" width="' + (W - m.l - m.r) + '" height="' + H2 + '" fill="transparent"/></svg>';
    jointsEl.innerHTML = s1;
    gripEl.innerHTML = s2;
    geo = { x: x, y1: y1, y2: y2, W: W, m: m, tEnd: tEnd };
    [jointsEl, gripEl].forEach(function (elx) {
      var hit = elx.querySelector(".hit");
      hit.addEventListener("pointermove", function (ev) {
        var rect = elx.querySelector("svg").getBoundingClientRect();
        var px = (ev.clientX - rect.left) * (W / rect.width);
        var tt = (px - m.l) / (W - m.l - m.r) * tEnd;
        setCursor(Math.max(0, Math.min(n - 1, Math.round(tt / d.dt))));
      });
      hit.addEventListener("pointerleave", function () { setCursor(null); });
    });
    if (state.cursor !== null) { setCursor(Math.min(state.cursor, n - 1)); }
  }
  function gripAt(d, t) {
    var v = d.grip[0][1];
    d.grip.forEach(function (g) { if (g[0] <= t + 1e-9) { v = g[1]; } });
    return v;
  }
  function setCursor(i) {
    state.cursor = i;
    var d = task(), c1 = jointsEl.querySelector(".cursor"), c2 = gripEl.querySelector(".cursor");
    if (i === null || !geo) {
      if (c1) { c1.setAttribute("visibility", "hidden"); }
      if (c2) { c2.setAttribute("visibility", "hidden"); }
      tip.classList.remove("show");
      draw3D();
      return;
    }
    var t = i * d.dt, xx = geo.x(t), g = gripAt(d, t);
    c1.setAttribute("visibility", "visible"); c2.setAttribute("visibility", "visible");
    c1.querySelector("line").setAttribute("x1", xx); c1.querySelector("line").setAttribute("x2", xx);
    c2.querySelector("line").setAttribute("x1", xx); c2.querySelector("line").setAttribute("x2", xx);
    c1.querySelectorAll("circle").forEach(function (cdot, j) {
      if (state.hidden[j]) { cdot.setAttribute("visibility", "hidden"); return; }
      cdot.setAttribute("visibility", "visible");
      cdot.setAttribute("cx", xx); cdot.setAttribute("cy", geo.y1(d.q[i][j]));
    });
    var gd = c2.querySelector("circle");
    gd.setAttribute("cx", xx); gd.setAttribute("cy", geo.y2(g)); gd.setAttribute("class", "cross-dot"); gd.style.fill = css("--ink");
    // tooltip
    tip.innerHTML = "";
    tip.appendChild(h("div", "tt-time", "t = " + t.toFixed(1) + "\u00a0s"));
    for (var j = 0; j < 6; j++) {
      if (state.hidden[j]) { continue; }
      var row = h("div", "row"), key = h("span", "key-line");
      key.style.borderColor = "var(--s" + (j + 1) + ")";
      row.appendChild(key); row.appendChild(h("b", null, fmt(d.q[i][j], 1) + "°")); row.appendChild(h("span", null, "J" + (j + 1)));
      tip.appendChild(row);
    }
    var grow = h("div", "row"), gkey = h("span", "key-line");
    gkey.style.borderColor = "var(--ink)";
    grow.appendChild(gkey); grow.appendChild(h("b", null, pct(g))); grow.appendChild(h("span", null, "gripper"));
    tip.appendChild(grow);
    tip.classList.add("show");
    var cardRect = chartCard.getBoundingClientRect(), svgRect = jointsEl.querySelector("svg").getBoundingClientRect();
    var px = svgRect.left - cardRect.left + xx * (svgRect.width / geo.W);
    var left = px + 14;
    if (left + tip.offsetWidth > cardRect.width - 8) { left = px - tip.offsetWidth - 14; }
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = (jointsEl.offsetTop + 30) + "px";
    draw3D();
  }
  jointsEl.addEventListener("keydown", function (ev) {
    var d = task(), n = d.q.length, step = ev.shiftKey ? 10 : 1;
    if (ev.key === "ArrowRight") { setCursor(Math.min(n - 1, (state.cursor === null ? -1 : state.cursor) + step)); }
    else if (ev.key === "ArrowLeft") { setCursor(Math.max(0, (state.cursor === null ? n : state.cursor) - step)); }
    else if (ev.key === "Escape") { setCursor(null); }
    else { return; }
    ev.preventDefault();
  });
  jointsEl.addEventListener("blur", function () { setCursor(null); });

  /* ---------------------------------------------------------------- legend and table */
  legend.querySelectorAll("button[data-joint]").forEach(function (b) {
    b.addEventListener("click", function () {
      var j = +b.getAttribute("data-joint");
      var visible = 0;
      for (var k = 0; k < 6; k++) { if (!state.hidden[k]) { visible++; } }
      if (!state.hidden[j] && visible === 1) { return; }
      state.hidden[j] = !state.hidden[j];
      b.setAttribute("aria-pressed", state.hidden[j] ? "false" : "true");
      renderCharts();
    });
  });
  function renderTable() {
    var d = task(), step = Math.round(0.5 / d.dt);
    var tbl = h("table"), thead = h("thead"), trh = h("tr");
    var cols = ["t (s)", "J1 (°)", "J2 (°)", "J3 (°)", "J4 (°)", "J5 (°)", "J6 (°)", "gripper"];
    if (d.p) { cols = cols.concat(["x (m)", "y (m)", "z (m)"]); }
    cols.forEach(function (c) { trh.appendChild(h("th", null, c)); });
    thead.appendChild(trh); tbl.appendChild(thead);
    var tb = h("tbody");
    for (var i = 0; i < d.q.length; i += step) {
      var tr = h("tr"), t = i * d.dt;
      tr.appendChild(h("td", null, t.toFixed(1)));
      d.q[i].forEach(function (v) { tr.appendChild(h("td", null, fmt(v, 1))); });
      tr.appendChild(h("td", null, pct(gripAt(d, t))));
      if (d.p) { d.p[i].forEach(function (v) { tr.appendChild(h("td", null, fmt(v, 3))); }); }
      tb.appendChild(tr);
    }
    tbl.appendChild(tb);
    tableView.innerHTML = "";
    tableView.appendChild(tbl);
  }
  tableBtn.addEventListener("click", function () {
    var open = tableView.hasAttribute("hidden");
    if (open) { renderTable(); tableView.removeAttribute("hidden"); } else { tableView.setAttribute("hidden", ""); }
    tableBtn.setAttribute("aria-expanded", open ? "true" : "false");
    tableBtn.textContent = open ? "Hide table" : "Show table";
  });

  /* ---------------------------------------------------------------- tabs, resize, theme */
  function select(name, focus) {
    state.task = name; state.cursor = null;
    tabs.forEach(function (b) {
      var on = b.getAttribute("data-task") === name;
      b.setAttribute("aria-selected", on ? "true" : "false");
      b.setAttribute("tabindex", on ? "0" : "-1");
      if (on) { panel.setAttribute("aria-labelledby", b.id); if (focus) { b.focus(); } }
    });
    tip.classList.remove("show");
    renderCard(); renderCharts(); draw3D();
    if (!tableView.hasAttribute("hidden")) { renderTable(); }
    try { history.replaceState(null, "", "#task-" + name.toLowerCase()); } catch (e) { /* file:// or sandbox */ }
  }
  tabs.forEach(function (b, idx) {
    b.addEventListener("click", function () { select(b.getAttribute("data-task"), false); });
    b.addEventListener("keydown", function (ev) {
      var k = ev.key, next = null;
      if (k === "ArrowRight") { next = (idx + 1) % tabs.length; } else if (k === "ArrowLeft") { next = (idx - 1 + tabs.length) % tabs.length; }
      else if (k === "Home") { next = 0; } else if (k === "End") { next = tabs.length - 1; }
      if (next !== null) { ev.preventDefault(); select(tabs[next].getAttribute("data-task"), true); }
    });
  });
  var lastW = 0;
  function onResize() {
    var w = jointsEl.clientWidth;
    if (w !== lastW) { lastW = w; renderCharts(); }
    draw3D();
  }
  if ("ResizeObserver" in window) { new ResizeObserver(onResize).observe(box); } else { window.addEventListener("resize", onResize); }
  document.addEventListener("themechange", function () { draw3D(); if (state.cursor !== null) { setCursor(state.cursor); } });

  computeBounds();
  var start = DATA.order[0], m0 = /^#task-([a-z]+)$/.exec(window.location.hash || "");
  if (m0) { DATA.order.forEach(function (k) { if (k.toLowerCase() === m0[1]) { start = k; } }); }
  box.classList.add("ready");
  select(start, false);
})();
