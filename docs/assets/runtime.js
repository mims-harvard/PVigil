/* Minimal runtime for the PVigil site templates: holes {{a.b}}, <sc-for list as>, <sc-if value>, onClick. */
(function () {
  function get(expr, sc) {
    expr = expr.trim();
    if (expr === 'true') return true;
    if (expr === 'false') return false;
    var p = expr.split('.'), v = sc;
    for (var i = 0; i < p.length; i++) { if (v == null) return undefined; v = v[p[i]]; }
    return v;
  }
  function sub(str, sc) {
    return str.replace(/\{\{([^}]+)\}\}/g, function (_, e) { var v = get(e, sc); return v == null ? '' : String(v); });
  }
  function hole(a) { return a.replace(/[{}]/g, ''); }
  function build(src, sc, out) {
    src.childNodes.forEach(function (ch) {
      if (ch.nodeType === 3) { out.appendChild(document.createTextNode(sub(ch.textContent, sc))); return; }
      if (ch.nodeType !== 1) return;
      var tag = ch.localName;
      if (tag === 'sc-for') {
        var l = get(hole(ch.getAttribute('list')), sc) || [], as = ch.getAttribute('as');
        l.forEach(function (it) { var s2 = Object.create(sc); s2[as] = it; build(ch, s2, out); });
        return;
      }
      if (tag === 'sc-if') { if (get(hole(ch.getAttribute('value')), sc)) build(ch, sc, out); return; }
      var el = ch.namespaceURI === 'http://www.w3.org/1999/xhtml' ? document.createElement(tag) : document.createElementNS(ch.namespaceURI, ch.tagName);
      for (var i = 0; i < ch.attributes.length; i++) {
        var a = ch.attributes[i];
        if (a.name === 'onclick') { el.__click = get(hole(a.value), sc); continue; }
        if (a.name.indexOf('hint-') === 0) continue;
        el.setAttribute(a.name, sub(a.value, sc));
      }
      if (el.__click !== undefined) bind(el);
      build(ch.content || ch, sc, el);
      out.appendChild(el);
    });
  }
  function bind(el) {
    if (el.__bound) return;
    el.__bound = true;
    el.addEventListener('click', function (e) { if (typeof el.__click === 'function') el.__click(e); });
  }
  function morph(a, b) {
    if (a.nodeType !== b.nodeType || a.nodeName !== b.nodeName) { a.parentNode.replaceChild(b, a); return; }
    if (a.nodeType === 3) { if (a.nodeValue !== b.nodeValue) a.nodeValue = b.nodeValue; return; }
    var i, n;
    for (i = a.attributes.length - 1; i >= 0; i--) { n = a.attributes[i].name; if (!b.hasAttribute(n)) a.removeAttribute(n); }
    for (i = 0; i < b.attributes.length; i++) { n = b.attributes[i]; if (a.getAttribute(n.name) !== n.value) a.setAttribute(n.name, n.value); }
    if (b.__click !== undefined) { a.__click = b.__click; bind(a); } else if (a.__click !== undefined) { a.__click = null; }
    var ac = a.childNodes, bc = Array.prototype.slice.call(b.childNodes);
    for (i = 0; i < bc.length; i++) {
      if (i < ac.length) morph(ac[i], bc[i]); else a.appendChild(bc[i]);
    }
    while (a.childNodes.length > bc.length) a.removeChild(a.lastChild);
  }
  window.DCLogic = function DCLogic(props) { this.props = props || {}; this.state = {}; };
  window.DCLogic.prototype.setState = function (s) {
    var self = this;
    Object.assign(this.state, typeof s === 'function' ? s(this.state) : s);
    if (this.__mounted && !this.__pending) {
      this.__pending = true;
      Promise.resolve().then(function () { self.__pending = false; self.__render(); });
    }
  };
  window.mountDC = function (Component, rootId, tplId) {
    var root = document.getElementById(rootId), tpl = document.getElementById(tplId);
    var c = new Component({});
    c.__render = function () {
      var frag = document.createElement('div');
      build(tpl.content, c.renderVals(), frag);
      if (!root.__init) { while (frag.firstChild) root.appendChild(frag.firstChild); root.__init = true; }
      else morph(root, (function () { var r = root.cloneNode(false); while (frag.firstChild) r.appendChild(frag.firstChild); return r; })());
    };
    c.__render();
    c.__mounted = true;
    if (c.componentDidMount) c.componentDidMount();
  };
})();
