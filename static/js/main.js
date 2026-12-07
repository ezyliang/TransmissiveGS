/* TransmissiveGS project page: scene / component pickers, split comparison, BibTeX copy.
   The lists of scenes, components and methods come from data.js (window.TGS). */
(function () {
  "use strict";
  var D = window.TGS;

  function el(tag, attrs, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }

  /* A row of buttons of which one is selected. items: [{key, label, group}]; a separator is drawn between groups. */
  function picker(root, items, selected, onSelect) {
    root.textContent = "";
    var buttons = {};
    items.forEach(function (item, i) {
      if (i > 0 && item.group !== items[i - 1].group) root.appendChild(el("span", { "class": "sep", "aria-hidden": "true" }));
      var b = el("button", { type: "button", role: "tab", "aria-selected": item.key === selected ? "true" : "false" }, item.label);
      b.addEventListener("click", function () {
        for (var k in buttons) buttons[k].setAttribute("aria-selected", k === item.key ? "true" : "false");
        onSelect(item.key);
      });
      buttons[item.key] = b;
      root.appendChild(b);
    });
  }

  function preload(urls) { urls.forEach(function (u) { new Image().src = u; }); }

  /* ---------------------------------------------------------------- decomposition viewer */
  (function () {
    var image = document.getElementById("decomp-image"), caption = document.getElementById("decomp-caption");
    var scene = D.decomp.scenes[0].key, map = D.decomp.maps[0].key;
    var url = function (s, m) { return "static/images/decomp/" + s + "/" + m + ".jpg"; };
    function show() {
      var m = D.decomp.maps.filter(function (x) { return x.key === map; })[0];
      var s = D.decomp.scenes.filter(function (x) { return x.key === scene; })[0];
      image.width = s.size[0]; image.height = s.size[1];
      image.src = url(scene, map);
      image.alt = scene + ": " + m.label;
      caption.innerHTML = m.caption;   /* captions are our own markup from data.js */
    }
    picker(document.getElementById("decomp-scenes"), D.decomp.scenes, scene, function (s) {
      scene = s; show();
      preload(D.decomp.maps.map(function (m) { return url(s, m.key); }));
    });
    picker(document.getElementById("decomp-maps"), D.decomp.maps, map, function (m) { map = m; show(); });
    show();
  })();

  /* ---------------------------------------------------------------- split comparisons */
  function comparison(kind, cfg) {
    var root = document.getElementById(kind + "-compare");
    var scene = cfg.scenes[0].key, method = cfg.default_method, position = 0.5;
    var url = function (s, m) { return "static/images/compare/" + kind + "/" + s + "/" + m + ".jpg"; };

    var split = el("div", { "class": "split" });
    var base = el("img", { alt: "" }), over = el("div", { "class": "over" }), top = el("img", { alt: "" });
    var divider = el("div", { "class": "divider" });
    var left = el("span", { "class": "tag left" }), right = el("span", { "class": "tag right" }, "TransmissiveGS");
    over.appendChild(top);
    split.appendChild(base); split.appendChild(over); split.appendChild(divider); split.appendChild(left); split.appendChild(right);
    var note = el("p", { "class": "compare-caption" });
    root.appendChild(split); root.appendChild(note);

    /* base image: ours (right side); the overlay shows the other method on the left of the divider */
    function place() {
      over.style.clipPath = "inset(0 " + (100 - position * 100) + "% 0 0)";
      divider.style.left = position * 100 + "%";
    }
    function move(ev) {
      var r = split.getBoundingClientRect();
      position = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width));
      place();
    }
    split.addEventListener("pointermove", function (ev) { if (ev.pointerType === "mouse" || ev.buttons || ev.pressure > 0) move(ev); });
    split.addEventListener("pointerdown", function (ev) { try { split.setPointerCapture(ev.pointerId); } catch (e) {} move(ev); });

    function methods() { return cfg.methods.filter(function (m) { return !m.only || m.only.indexOf(scene) >= 0; }); }
    function show() {
      var s = cfg.scenes.filter(function (x) { return x.key === scene; })[0];
      var m = cfg.methods.filter(function (x) { return x.key === method; })[0];
      base.width = top.width = s.size[0]; base.height = top.height = s.size[1];
      base.src = url(scene, "ours"); top.src = url(scene, method);
      base.alt = scene + ": TransmissiveGS"; top.alt = scene + ": " + m.label;
      left.textContent = m.label;
      note.textContent = s.note || "";
      place();
    }
    function methodPicker() {
      var list = methods();
      if (!list.some(function (m) { return m.key === method; })) method = cfg.default_method;
      picker(document.getElementById(kind + "-methods"), list, method, function (m) { method = m; show(); });
    }
    picker(document.getElementById(kind + "-scenes"), cfg.scenes, scene, function (s) {
      scene = s; methodPicker(); show();
      preload(methods().map(function (m) { return url(s, m.key); }));
    });
    methodPicker();
    show();
  }
  comparison("color", D.color);
  comparison("normal", D.normal);

  /* ---------------------------------------------------------------- BibTeX */
  var button = document.getElementById("copy-bibtex");
  button.addEventListener("click", function () {
    var text = document.getElementById("bibtex-text").textContent;
    var done = function () { button.textContent = "Copied"; setTimeout(function () { button.textContent = "Copy"; }, 1600); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, function () {});
    else {
      var range = document.createRange(); range.selectNodeContents(document.getElementById("bibtex-text"));
      var sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(range);
      try { document.execCommand("copy"); done(); } catch (e) {}
    }
  });
})();
