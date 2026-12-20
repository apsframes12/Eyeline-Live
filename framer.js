/*
  Eyeline framing engine.
  Runs fully on the device:
  - MediaPipe object detection (80 kinds of things) and face detection with eye and nose points
  - a saliency map (multi-scale contrast, colour, edges), a sharpness map, an exposure map
  - horizon and tilt detection, a leading-lines map aimed at the subject
  Then it searches thousands of crops at many sizes and aspect ratios, scores each one,
  refines the best ones and returns the strongest few with the reasons they scored well.
*/
(function () {
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const ANIMALS = new Set(['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']);
  const VEHICLES = new Set(['bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat']);
  const WEAK = new Set(['dining table', 'bed', 'couch', 'chair', 'bench', 'toilet', 'tv', 'refrigerator', 'oven', 'sink']);
  const FOODS = new Set(['banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'bowl', 'cup']);
  const LIVELY = new Set(['potted plant', 'vase', 'teddy bear', 'cake', 'kite', 'umbrella']); // detailed by nature, not messy
  const NICE = { person: 'Person', 'cell phone': 'Phone', 'sports ball': 'Ball', 'wine glass': 'Glass', 'hot dog': 'Hot dog', 'teddy bear': 'Teddy bear' };
  const nice = l => NICE[l] || (l ? l[0].toUpperCase() + l.slice(1) : 'Subject');

  /* ---------- detectors ---------- */
  let od = null, fd = null, status = 'off', lastTs = 0;
  async function init() {
    if (status === 'loading' || status === 'ready') return status;
    status = 'loading';
    try {
      const base = new URL('./', location.href).href;
      const mp = await import(base + 'mp/vision_bundle.mjs');
      const fs = await mp.FilesetResolver.forVisionTasks(base + 'mp/wasm');
      const make = async (Cls, opts) => {
        for (const delegate of ['GPU', 'CPU']) {
          try { return await Cls.createFromOptions(fs, { ...opts, baseOptions: { ...opts.baseOptions, delegate } }); }
          catch (e) { if (delegate === 'CPU') throw e; }
        }
      };
      od = await make(mp.ObjectDetector, { baseOptions: { modelAssetPath: base + 'models/efficientdet_lite0.tflite' }, runningMode: 'VIDEO', scoreThreshold: 0.25, maxResults: 15 });
      try { fd = await make(mp.FaceDetector, { baseOptions: { modelAssetPath: base + 'models/blaze_face_short_range.tflite' }, runningMode: 'VIDEO', minDetectionConfidence: 0.5 }); } catch (e) { fd = null; }
      status = 'ready';
    } catch (e) { console.warn('Eyeline AI models failed to load', e); status = 'failed'; }
    return status;
  }
  function stamp() { let t = performance.now(); if (t <= lastTs) t = lastTs + 1; lastTs = t; return t; }
  function detect(src, sw, sh) {
    const out = { objects: [], faces: [] };
    if (status !== 'ready' || !sw || !sh) return out;
    try {
      const r = od.detectForVideo(src, stamp());
      for (const d of r.detections || []) {
        const b = d.boundingBox, c = d.categories[0];
        out.objects.push({ x: b.originX / sw, y: b.originY / sh, w: b.width / sw, h: b.height / sh, label: c.categoryName, score: c.score });
      }
    } catch (e) { }
    if (fd) try {
      const r = fd.detectForVideo(src, stamp());
      for (const d of r.detections || []) {
        const b = d.boundingBox;
        out.faces.push({ x: b.originX / sw, y: b.originY / sh, w: b.width / sw, h: b.height / sh, score: d.categories[0].score, kp: (d.keypoints || []).map(p => [p.x, p.y]) });
      }
    } catch (e) { }
    return out;
  }

  /* ---------- image maps ---------- */
  const cv = document.createElement('canvas');
  const cx = cv.getContext('2d', { willReadFrequently: true });

  function blur(src, w, h, r) {
    if (r < 1) return src.slice();
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h), k = 2 * r + 1;
    for (let y = 0; y < h; y++) {
      const row = y * w; let acc = 0;
      for (let x = -r; x <= r; x++) acc += src[row + clamp(x, 0, w - 1)];
      for (let x = 0; x < w; x++) { tmp[row + x] = acc / k; acc += src[row + Math.min(w - 1, x + r + 1)] - src[row + Math.max(0, x - r)]; }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let y = -r; y <= r; y++) acc += tmp[clamp(y, 0, h - 1) * w + x];
      for (let y = 0; y < h; y++) { out[y * w + x] = acc / k; acc += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x]; }
    }
    return out;
  }
  function norm(a) {
    const n = a.length, step = Math.max(1, Math.floor(n / 2000)), s = [];
    for (let i = 0; i < n; i += step) s.push(a[i]);
    s.sort((p, q) => p - q);
    const p = s[Math.floor(s.length * 0.995)] || 1e-6;
    const o = new Float32Array(n);
    for (let i = 0; i < n; i++) o[i] = Math.min(1.5, a[i] / (p + 1e-6));
    return o;
  }
  function sat(a, w, h) {
    const W1 = w + 1, T = new Float64Array(W1 * (h + 1));
    for (let y = 0; y < h; y++) { let acc = 0; for (let x = 0; x < w; x++) { acc += a[y * w + x]; const p = (y + 1) * W1 + x + 1; T[p] = T[p - W1] + acc; } }
    return T;
  }

  /* ---------- the analysis ---------- */
  function analyze(src, sw, sh, det, opt) {
    opt = opt || {};
    const M = opt.M || 128, K = opt.k || 3, live = !!opt.live;
    // never crop smaller than this many real pixels on the long side, so the photo stays sharp
    const minPx = opt.minPx || 0;
    const sc = M / Math.max(sw, sh);
    const w = Math.max(24, Math.round(sw * sc)), h = Math.max(24, Math.round(sh * sc)), n = w * h, W1 = w + 1;
    cv.width = w; cv.height = h;
    cx.drawImage(src, 0, 0, w, h);
    const px = cx.getImageData(0, 0, w, h).data;
    const L0 = new Float32Array(n), A0 = new Float32Array(n), B0 = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const r = px[j], g = px[j + 1], b = px[j + 2];
      L0[i] = 0.299 * r + 0.587 * g + 0.114 * b; A0[i] = r - g; B0[i] = (r + g) / 2 - b;
    }
    const r1 = Math.max(1, Math.round(M / 64)), r2 = Math.max(2, Math.round(M / 18)), r3 = Math.max(3, Math.round(M / 7));
    const L = blur(L0, w, h, 1), A = blur(A0, w, h, 1), B = blur(B0, w, h, 1);
    const Lb1 = blur(L, w, h, r1), Lb2 = blur(L, w, h, r2), Lb3 = blur(L, w, h, r3), Ab = blur(A, w, h, r3), Bb = blur(B, w, h, r3);
    let mL = 0, mA = 0, mB = 0;
    for (let i = 0; i < n; i++) { mL += L[i]; mA += A[i]; mB += B[i]; }
    mL /= n; mA /= n; mB /= n;

    const cs = new Float32Array(n), col = new Float32Array(n), E = new Float32Array(n), GX = new Float32Array(n), GY = new Float32Array(n), lap = new Float32Array(n);
    const HI = new Float32Array(n), LO = new Float32Array(n), LUM2 = new Float32Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      cs[i] = 0.5 * Math.abs(L[i] - Lb2[i]) + 0.8 * Math.abs(Lb1[i] - Lb3[i]);
      const da = A[i] - mA, db = B[i] - mB, la = A[i] - Ab[i], lb = B[i] - Bb[i];
      col[i] = 0.55 * Math.sqrt(da * da + db * db) + 0.6 * Math.sqrt(la * la + lb * lb) + 0.25 * Math.abs(L[i] - mL);
      const xl = Math.max(0, x - 1), xr = Math.min(w - 1, x + 1), yu = Math.max(0, y - 1), yd = Math.min(h - 1, y + 1);
      const gx = L[y * w + xr] - L[y * w + xl], gy = L[yd * w + x] - L[yu * w + x];
      GX[i] = gx; GY[i] = gy; E[i] = Math.sqrt(gx * gx + gy * gy);
      lap[i] = Math.abs(4 * L0[i] - L0[y * w + xl] - L0[y * w + xr] - L0[yu * w + x] - L0[yd * w + x]);
      HI[i] = L0[i] > 245 ? 1 : 0; LO[i] = L0[i] < 14 ? 1 : 0; LUM2[i] = L0[i] * L0[i];
    }
    const csN = norm(blur(cs, w, h, r1)), colN = norm(blur(col, w, h, r1)), eN = norm(blur(E, w, h, r1));
    // sparkle: small points of light (fairy lights, city lights, reflections) draw the eye
    const spk = new Float32Array(n);
    // isolated points only: brighter than their close neighbours and than the wider area, inside a darker surround
    const darkScene = mL < 120;
    for (let i = 0; i < n; i++) if (darkScene && L0[i] > 135 && L0[i] - Lb1[i] > 10 && L0[i] - Lb2[i] > 20 && Lb2[i] < 120 && A0[i] * 0.5 + B0[i] > 10) spk[i] = Math.min(1, (L0[i] - Lb2[i] - 20) / 30 + 0.4);
    const SP = norm(blur(spk, w, h, Math.max(2, r2)));
    for (let i = 0; i < n; i++) SP[i] = Math.min(1, SP[i]);
    const SH = blur(lap, w, h, r1);
    // background prior: the edges of a photo are mostly background, so colours unlike every edge stand out.
    // Each side is checked on its own, so a subject that touches one or two edges still counts.
    const BND = new Float32Array(n);
    {
      const Ls = blur(L, w, h, r1), As = blur(A, w, h, r1), Bs = blur(B, w, h, r1);
      const band = Math.max(2, Math.round(Math.min(w, h) * 0.06)), sides = [];
      const pick = (x0, y0, x1, y1) => { const out = [], stp = Math.max(1, Math.round(((x1 - x0) * (y1 - y0)) / 60)); let k = 0; for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (k++ % stp === 0) { const i = y * w + x; out.push([Ls[i], As[i] * 1.4, Bs[i] * 1.4]); } return out; };
      sides.push(pick(0, 0, w, band), pick(0, h - band, w, h), pick(0, 0, band, h), pick(w - band, 0, w, h));
      const d4 = new Float32Array(4);
      for (let i = 0; i < n; i++) {
        const c0 = Ls[i], c1 = As[i] * 1.4, c2 = Bs[i] * 1.4;
        for (let sd = 0; sd < 4; sd++) { let best = 1e9; for (const q of sides[sd]) { const e = (c0 - q[0]) ** 2 + (c1 - q[1]) ** 2 + (c2 - q[2]) ** 2; if (e < best) best = e; } d4[sd] = Math.sqrt(best); }
        const srt = Array.from(d4).sort((a, b) => a - b);
        BND[i] = 0.6 * srt[1] + 0.4 * srt[2];
      }
    }
    const bndN = norm(blur(BND, w, h, r1));
    const S = new Float32Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x, dx = x / w - 0.5, dy = y / h - 0.5;
      // photographers chase light, but only on things with detail: a plain lit wall is not a subject
      const detail = clamp(eN[i] * 2.2 - 0.15, 0, 1);
      const warmLit = clamp((A[i] * 0.6 + B[i] * 0.8 - 18) / 70, 0, 1) * clamp((L[i] - 80) / 110, 0, 1) * detail;
      const v = (0.42 * csN[i] + 0.3 * colN[i] + 0.16 * eN[i] + 0.2 * warmLit + 0.5 * SP[i]) * (0.35 + 0.65 * detail);
      S[i] = Math.pow(0.5 * Math.min(1, bndN[i]) * (0.6 + 0.4 * detail) + 0.5 * v, 1.5) * (0.82 + 0.18 * (1 - (dx * dx + dy * dy) * 2));
    }
    // chaotic texture: lots of edges pointing every which way. It is clutter, not a subject.
    const GXX = new Float32Array(n), GYY = new Float32Array(n), GXY = new Float32Array(n);
    for (let i = 0; i < n; i++) { GXX[i] = GX[i] * GX[i]; GYY[i] = GY[i] * GY[i]; GXY[i] = GX[i] * GY[i]; }
    const Jxx = blur(GXX, w, h, r2), Jyy = blur(GYY, w, h, r2), Jxy = blur(GXY, w, h, r2);
    const CHr = new Float32Array(n);
    const COH = new Float32Array(n);
    for (let i = 0; i < n; i++) { const tr = Jxx[i] + Jyy[i] + 1e-6, coh = Math.sqrt((Jxx[i] - Jyy[i]) ** 2 + 4 * Jxy[i] * Jxy[i]) / tr; COH[i] = coh; CHr[i] = Math.sqrt(tr) * (1 - coh); }
    const CH = norm(CHr);
    // long straight edges (door and window frames, wall corners) are structure, not subjects
    for (let i = 0; i < n; i++) { CH[i] = Math.min(1, CH[i]); S[i] *= (1 - 0.25 * CH[i] * (1 - SP[i])) * (1 - 0.55 * Math.max(0, COH[i] - 0.6) / 0.4); }
    let meanS = 0, meanE = 0, meanSH = 0;
    for (let i = 0; i < n; i++) { meanS += S[i]; meanE += E[i]; meanSH += SH[i]; }
    meanS /= n; meanE /= n; meanSH /= n;

    /* subjects from the detectors */
    const T0 = sat(S, w, h), Tsh0 = sat(SH, w, h);
    const sumR = (T, x0, y0, x1, y1) => {
      x0 = clamp(Math.round(x0), 0, w); x1 = clamp(Math.round(x1), 0, w); y0 = clamp(Math.round(y0), 0, h); y1 = clamp(Math.round(y1), 0, h);
      if (x1 <= x0 || y1 <= y0) return 0;
      return T[y1 * W1 + x1] - T[y0 * W1 + x1] - T[y1 * W1 + x0] + T[y0 * W1 + x0];
    };
    const boxStat = (T, b, mean) => { const a = Math.max(1, Math.round(b.w) * Math.round(b.h)); return sumR(T, b.x, b.y, b.x + b.w, b.y + b.h) / a / (mean + 1e-6); };
    const toMap = b => ({ x: b.x * w, y: b.y * h, w: b.w * w, h: b.h * h });
    const clipBox = b => { const x0 = clamp(b.x, 0, w), y0 = clamp(b.y, 0, h), x1 = clamp(b.x + b.w, 0, w), y1 = clamp(b.y + b.h, 0, h); return { x: x0, y: y0, w: Math.max(1, x1 - x0), h: Math.max(1, y1 - y0) }; };
    det = det || { objects: [], faces: [] };
    const faces = det.faces.filter(f => f.w * f.h > 0.0004).map(f => {
      const b = toMap(f);
      const head = clipBox({ x: b.x - 0.15 * b.w, y: b.y - 0.45 * b.h, w: b.w * 1.3, h: b.h * 1.6 });
      let anchor = [b.x + b.w / 2, b.y + b.h * 0.4], gaze = 0;
      if (f.kp && f.kp.length >= 3) {
        const ex = (f.kp[0][0] + f.kp[1][0]) / 2 * w, ey = (f.kp[0][1] + f.kp[1][1]) / 2 * h;
        const ed = Math.abs(f.kp[0][0] - f.kp[1][0]) * w + 1e-3;
        anchor = [ex, ey];
        const off = (f.kp[2][0] * w - ex) / ed;
        gaze = off > 0.18 ? 1 : off < -0.18 ? -1 : 0;
      }
      return { box: b, head, anchor, gaze, score: f.score, used: false };
    });
    const subs = [];
    for (const o of det.objects) {
      const b = clipBox(toMap(o)), a = (b.w * b.h) / n;
      if (a < 0.0015 || a > 0.97) continue;
      let kind = o.label === 'person' ? 'person' : ANIMALS.has(o.label) ? 'animal' : VEHICLES.has(o.label) ? 'vehicle' : WEAK.has(o.label) ? 'weak' : 'object';
      // the small detector mistakes big structures (decks, walls, buildings) for trains, cars and boats
      const minScore = LIVELY.has(o.label) ? 0.27 : { person: 0.4, animal: 0.5, vehicle: 0.62, object: 0.5, weak: 0.55 }[kind];
      if (o.score < minScore) continue;
      if (kind !== 'person' && kind !== 'animal' && !FOODS.has(o.label) && !LIVELY.has(o.label) && a > (kind === 'vehicle' ? 0.3 : 0.4) && o.score < 0.8) continue;
      if (kind !== 'person') {
        const sal = boxStat(T0, b, meanS);
        let ch = 0; for (let y = Math.floor(b.y); y < Math.min(h, b.y + b.h); y++) for (let x = Math.floor(b.x); x < Math.min(w, b.x + b.w); x++) ch += CH[y * w + x];
        ch /= Math.max(1, Math.round(b.w) * Math.round(b.h));
        const known = FOODS.has(o.label) || LIVELY.has(o.label);
        if ((sal < 0.85 && !(known && a > 0.25)) || (ch > 0.42 && kind !== 'animal' && !known)) continue; // doesn't stand out, or is a messy jumble
      }
      const s = { ...b, kind, label: o.label, score: o.score, face: null, head: null, gaze: 0, anchor: null };
      if (kind === 'person') {
        let best = null;
        for (const f of faces) {
          const fcx = f.box.x + f.box.w / 2, fcy = f.box.y + f.box.h / 2;
          if (fcx > b.x && fcx < b.x + b.w && fcy > b.y - 0.1 * b.h && fcy < b.y + 0.55 * b.h && (!best || f.score > best.score)) best = f;
        }
        if (best) { best.used = true; s.face = best; s.head = best.head; s.anchor = best.anchor; s.gaze = best.gaze; }
        else { s.head = clipBox({ x: b.x + b.w * 0.25, y: b.y, w: b.w * 0.5, h: Math.min(b.h * 0.2, b.w * 0.6) }); s.anchor = [b.x + b.w / 2, b.y + Math.min(b.h * 0.1, b.w * 0.3)]; }
      }
      subs.push(s);
    }
    for (const f of faces) if (!f.used) subs.push({ ...f.head, kind: 'face', label: 'face', score: f.score, face: f, head: f.head, anchor: f.anchor, gaze: f.gaze });
    // importance of each subject
    for (const s of subs) {
      const a = (s.w * s.h) / n;
      const base = { face: 3, person: s.face ? 3 : 2.2, animal: 2.3, vehicle: 1.3, object: 1.1, weak: 0.35 }[s.kind];
      const sal = clamp(boxStat(T0, s, meanS), 0.2, 3), shp = clamp(boxStat(Tsh0, s, meanSH), 0.2, 3);
      const cxn = (s.x + s.w / 2) / w - 0.5, cyn = (s.y + s.h / 2) / h - 0.5;
      const sizeF = Math.sqrt(Math.min(a, 0.3) / 0.3) * (s.kind === 'face' ? 2.2 : 1);
      s.imp = base * s.score * sizeF * (0.55 + 0.25 * sal) * (0.65 + 0.2 * shp) * (0.85 + 0.15 * (1 - Math.hypot(cxn, cyn) * 1.4));
      if (!s.anchor) {
        // visual centre of the subject from the saliency inside its box
        let m = 0, mx = 0, my = 0;
        for (let y = Math.floor(s.y); y < Math.min(h, s.y + s.h); y++) for (let x = Math.floor(s.x); x < Math.min(w, s.x + s.w); x++) { const v = S[y * w + x]; m += v; mx += v * x; my += v * y; }
        s.anchor = m > 0 ? [mx / m, s.kind === 'animal' ? Math.min(my / m, s.y + s.h * 0.4) : my / m] : [s.x + s.w / 2, s.y + s.h / 2];
      }
    }
    // a tapped point picks the subject: the detected thing under the finger wins outright
    const focus = opt.focus ? [opt.focus.x * w, opt.focus.y * h] : null;
    let focusHit = false;
    if (focus) for (const s of subs) if (focus[0] >= s.x && focus[0] <= s.x + s.w && focus[1] >= s.y && focus[1] <= s.y + s.h) { s.imp *= 8; focusHit = true; }
    subs.sort((p, q) => q.imp - p.imp);

    // main group: the strongest subject plus anything nearly as important close to it
    let G = null, group = [], gKind = 'blob', anchor = null, gaze = 0;
    if (subs.length && subs[0].imp > 0.05 && (!focus || focusHit)) {
      const p = subs[0]; group = [p]; G = { x: p.x, y: p.y, w: p.w, h: p.h };
      for (const s of subs.slice(1)) {
        const sameFamily = (k1, k2) => k1 === k2 || ((k1 === 'person' || k1 === 'face') && (k2 === 'person' || k2 === 'face'));
        if (s.imp < (sameFamily(s.kind, p.kind) || (s.kind === 'animal' && p.kind === 'animal') ? 0.25 : 0.45) * p.imp) continue;
        const gap = Math.max(0, Math.max(G.x, s.x) - Math.min(G.x + G.w, s.x + s.w), Math.max(G.y, s.y) - Math.min(G.y + G.h, s.y + s.h));
        if (gap > 0.22 * Math.max(w, h)) continue;
        group.push(s);
        const x0 = Math.min(G.x, s.x), y0 = Math.min(G.y, s.y), x1 = Math.max(G.x + G.w, s.x + s.w), y1 = Math.max(G.y + G.h, s.y + s.h);
        G = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
      }
      const people = group.filter(s => s.kind === 'person' || s.kind === 'face');
      gKind = people.length > 1 ? 'people' : people.length ? (people[0].kind === 'face' ? 'face' : 'person') : group[0].kind;
      if (group.length === 1) { anchor = p.anchor; gaze = p.gaze; }
      else {
        const hs = people.length ? people : group;
        let ax = 0, ay = 0, tw = 0;
        for (const s of hs) { ax += s.anchor[0] * s.imp; ay += s.anchor[1] * s.imp; tw += s.imp; }
        anchor = [ax / tw, ay / tw];
      }
    } else {
      // no detected subject: find the window that holds the most interest compared with the ring around it,
      // so a thing with an outline (a tree, a lamp, a sculpture) wins over long lines that run off the frame
      let best = null;
      const Sb = blur(S, w, h, Math.max(1, r2 * 2)), TB = sat(Sb, w, h); // wide blur fills the inside of outlines
      const box = (x0, y0, x1, y1) => sumR(TB, x0, y0, x1, y1);
      for (const f of [0.04, 0.08, 0.14, 0.22, 0.32, 0.45]) for (const ar of [0.35, 0.55, 0.8, 1.15, 1.6, 2.4]) {
        const bw = Math.round(Math.sqrt(f * n * ar)), bh = Math.round(Math.sqrt(f * n / ar)), st = Math.max(1, Math.round(Math.min(w, h) / 30));
        if (bw >= w || bh >= h) continue;
        const rw = Math.max(2, Math.round(bw * 0.25)), rh = Math.max(2, Math.round(bh * 0.25));
        for (let y = 0; y + bh <= h; y += st) for (let x = 0; x + bw <= w; x += st) {
          const inM = box(x, y, x + bw, y + bh), aIn = bw * bh;
          const ox0 = Math.max(0, x - rw), oy0 = Math.max(0, y - rh), ox1 = Math.min(w, x + bw + rw), oy1 = Math.min(h, y + bh + rh);
          const ringM = box(ox0, oy0, ox1, oy1) - inM, ringA = (ox1 - ox0) * (oy1 - oy0) - aIn;
          const dIn = inM / aIn, dRing = ringA > 0 ? ringM / ringA : 0;
          const cxn = (x + bw / 2) / w - 0.5, cyn = (y + bh / 2) / h - 0.5;
          let sc2 = (dIn - 1.25 * dRing) * Math.pow(aIn, 0.45) * (1 - 0.35 * (cxn * cxn + cyn * cyn));
          if (focus) { if (focus[0] < x || focus[0] > x + bw || focus[1] < y || focus[1] > y + bh) continue; sc2 = Math.max(sc2, 1e-6) * (1.2 - Math.hypot((x + bw / 2 - focus[0]) / bw, (y + bh / 2 - focus[1]) / bh)); }
          if (!best || sc2 > best.s) best = { x, y, w: bw, h: bh, s: sc2 };
        }
      }
      G = best || (focus ? { x: Math.round(clamp(focus[0] - w * 0.15, 0, w * 0.7)), y: Math.round(clamp(focus[1] - h * 0.15, 0, h * 0.7)), w: Math.round(w * 0.3), h: Math.round(h * 0.3) } : { x: Math.round(w * 0.25), y: Math.round(h * 0.25), w: Math.round(w * 0.5), h: Math.round(h * 0.5) });
      // tighten to where the interest inside the window really is
      let m = 0;
      const colM = new Float64Array(G.w), rowM = new Float64Array(G.h);
      for (let y = 0; y < G.h; y++) for (let x = 0; x < G.w; x++) { const v = Sb[(G.y + y) * w + G.x + x]; colM[x] += v; rowM[y] += v; m += v; }
      const span = arr => { let c = 0, a0 = 0, a1 = arr.length - 1; for (let i = 0; i < arr.length; i++) { c += arr[i]; if (c < m * 0.03) a0 = i + 1; } c = 0; for (let i = arr.length - 1; i >= 0; i--) { c += arr[i]; if (c < m * 0.03) a1 = i - 1; } return [a0, Math.max(a0, a1)]; };
      const [cx0, cx1] = span(colM), [cy0, cy1] = span(rowM);
      G = clipBox({ x: G.x + cx0, y: G.y + cy0, w: cx1 - cx0 + 1, h: cy1 - cy0 + 1 });
      let m2 = 0, mx2 = 0, my2 = 0;
      for (let y = Math.floor(G.y); y < Math.min(h, G.y + G.h); y++) for (let x = Math.floor(G.x); x < Math.min(w, G.x + G.w); x++) { const v = S[y * w + x]; m2 += v; mx2 += v * x; my2 += v * y; }
      anchor = m2 > 0 ? [mx2 / m2, my2 / m2] : [G.x + G.w / 2, G.y + G.h / 2];
      if (focus) { anchor = [(anchor[0] + focus[0]) / 2, (anchor[1] + focus[1]) / 2]; if (focus[0] < G.x || focus[0] > G.x + G.w || focus[1] < G.y || focus[1] > G.y + G.h) G = clipBox({ x: Math.min(G.x, focus[0] - 2), y: Math.min(G.y, focus[1] - 2), w: Math.max(G.x + G.w, focus[0] + 2) - Math.min(G.x, focus[0] - 2), h: Math.max(G.y + G.h, focus[1] + 2) - Math.min(G.y, focus[1] - 2) }); }
    }
    // a person the photo already cuts off (their body runs out of the frame) is a portrait:
    // frame the head and shoulders instead of keeping the whole cut-off body
    let portraitCut = false;
    if (G && (gKind === 'person' || gKind === 'people') && (G.w * G.h) / n > 0.3 && G.y + G.h >= h * 0.99) {
      const heads = group.map(s => s.head).filter(Boolean);
      if (heads.length) {
        let x0 = w, y0 = h, x1 = 0, y1 = 0;
        for (const b of heads) { x0 = Math.min(x0, b.x - b.w * 0.35); x1 = Math.max(x1, b.x + b.w * 1.35); y0 = Math.min(y0, b.y - b.h * 0.08); y1 = Math.max(y1, b.y + b.h * 1.55); }
        const SB = clipBox({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
        if (SB.w * SB.h < G.w * G.h * 0.85) { G = SB; portraitCut = true; }
      }
    }
    // boost saliency where the detectors found things, so balance and clutter see them
    const maxImp = subs.length ? subs[0].imp : 1;
    for (const s of subs) {
      const b = s.kind === 'face' ? s.head : s, k2 = 0.7 * clamp(s.imp / maxImp, 0, 1);
      const ccx = b.x + b.w / 2, ccy = b.y + b.h / 2, rx = b.w / 2 + 0.5, ry = b.h / 2 + 0.5;
      for (let y = Math.max(0, Math.floor(b.y)); y < Math.min(h, b.y + b.h); y++) for (let x = Math.max(0, Math.floor(b.x)); x < Math.min(w, b.x + b.w); x++) {
        const q = ((x - ccx) / rx) ** 2 + ((y - ccy) / ry) ** 2;
        if (q < 1) S[y * w + x] += k2 * (1 - q * 0.6);
      }
    }

    /* horizon and tilt */
    let horizon = null, tilt = null;
    {
      const rows = new Float32Array(h), cover = new Array(h).fill(0).map(() => new Uint8Array(16));
      const thr = meanE * 1.6;
      for (let y = 2; y < h - 2; y++) for (let x = 1; x < w - 1; x++) {
        const i = y * w + x, gy = GY[i], gx = GX[i];
        if (E[i] > thr && Math.abs(gy) > 3.5 * Math.abs(gx)) { rows[y] += E[i]; cover[y][Math.floor(x / w * 16)] = 1; }
      }
      let by = -1, bv = 0;
      for (let y = 2; y < h - 2; y++) { const v = rows[y] + 0.5 * (rows[y - 1] + rows[y + 1]); const c = cover[y].reduce((p, q) => p + q, 0); if (c >= 10 && v > bv) { bv = v; by = y; } }
      if (by > 0 && bv > meanE * w * 1.1) {
        horizon = by;
        let sa = 0, sw2 = 0;
        for (let y = Math.max(1, by - 3); y <= Math.min(h - 2, by + 3); y++) for (let x = 1; x < w - 1; x++) {
          const i = y * w + x;
          if (E[i] > thr && Math.abs(GY[i]) > 3.5 * Math.abs(GX[i])) { const ang = Math.atan2(-GX[i], GY[i]) * 180 / Math.PI; sa += ang * E[i]; sw2 += E[i]; }
        }
        // a straight line spanning the frame gives a steadier angle: fit the row of strongest edges per column
        const xs = [], ys = [];
        for (let c = 0; c < w; c += 2) {
          let bestY = -1, bestE = thr;
          for (let y = Math.max(1, by - Math.round(h * 0.08)); y <= Math.min(h - 2, by + Math.round(h * 0.08)); y++) { const i = y * w + c; if (E[i] > bestE && Math.abs(GY[i]) > 2.5 * Math.abs(GX[i])) { bestE = E[i]; bestY = y; } }
          if (bestY >= 0) { xs.push(c); ys.push(bestY); }
        }
        if (xs.length > w / 4) {
          const mx = xs.reduce((p, q) => p + q, 0) / xs.length, my = ys.reduce((p, q) => p + q, 0) / ys.length;
          let num = 0, den = 0;
          for (let i = 0; i < xs.length; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
          const slope = den ? num / den : 0;
          tilt = Math.atan(slope * (h / w) * (w / h)) * 180 / Math.PI;
        } else if (sw2) tilt = sa / sw2;
        if (tilt !== null && Math.abs(tilt) > 12) tilt = null;
      }
    }
    const hasPeople = subs.some(s => (s.kind === 'person' || s.kind === 'face') && s.imp > 0.3 * maxImp);

    /* leading lines aimed at the subject */
    const LL = new Float32Array(n), Es = new Float32Array(n);
    {
      const thr = meanE * 1.3, md = 0.06 * M;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (E[i] < thr) continue;
        Es[i] = E[i];
        const dx = anchor[0] - x, dy = anchor[1] - y, d = Math.hypot(dx, dy);
        if (d < md) continue;
        const lx = -GY[i] / E[i], ly = GX[i] / E[i];
        // leading lines are diagonal; flat and upright edges (horizons, walls) do not count
        const ang = Math.abs(Math.atan2(ly, lx) * 180 / Math.PI) % 90;
        if (ang < 14 || ang > 76) continue;
        const c = Math.abs(lx * dx / d + ly * dy / d);
        LL[i] = E[i] * c * c * c * c * c * c;
      }
    }

    /* summed-area tables for constant-time crop scoring */
    const TS = sat(S, w, h), TE = sat(E, w, h), TSH = sat(SH, w, h), THI = sat(HI, w, h), TLO = sat(LO, w, h), TL = sat(L0, w, h), TL2 = sat(LUM2, w, h), TLL = sat(LL, w, h), TES = sat(Es, w, h);
    const Sx = new Float32Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) Sx[y * w + x] = S[y * w + x] * x;
    const TSx = sat(Sx, w, h);
    const sv = []; for (let i = 0; i < n; i += Math.max(1, n >> 11)) sv.push(S[i]); sv.sort((p, q) => p - q);
    const s90 = sv[Math.floor(sv.length * 0.9)] || 1e-6;
    const DEAD = new Float32Array(n);
    for (let i = 0; i < n; i++) DEAD[i] = S[i] < 0.14 * s90 && E[i] < meanE * 0.7 ? 1 : 0;
    const TD = sat(DEAD, w, h), TCH = sat(CH, w, h);
    const sum = (T, x0, y0, x1, y1) => T[y1 * W1 + x1] - T[y0 * W1 + x1] - T[y1 * W1 + x0] + T[y0 * W1 + x0];
    const inter = (b, x, y, cw, ch) => { const ix = Math.min(b.x + b.w, x + cw) - Math.max(b.x, x), iy = Math.min(b.y + b.h, y + ch) - Math.max(b.y, y); return ix > 0 && iy > 0 ? ix * iy : 0; };
    let gSalD = sum(TS, Math.floor(G.x), Math.floor(G.y), Math.min(w, Math.ceil(G.x + G.w)), Math.min(h, Math.ceil(G.y + G.h))) / Math.max(1, G.w * G.h);
    // how clean the whole scene is around the subject: very clean scenes can take a smaller subject
    const bgAll = (sum(TS, 0, 0, w, h) - gSalD * G.w * G.h) / Math.max(1, n - G.w * G.h);
    const minimal = bgAll / (gSalD + 1e-6) < 0.25;
    const targets = { face: 0.42, person: 0.58, people: 0.55, animal: 0.5, vehicle: 0.5, object: 0.48, weak: 0.4, blob: 0.45 };
    let tgt = targets[gKind] || 0.26;
    if (minimal) tgt *= 0.95;
    // a big subject is the picture: frame around it rather than inside it
    const gFrac = (G.w * G.h) / n;
    if (gFrac > 0.3) tgt = Math.max(tgt, Math.min(0.8, gFrac * 1.15));
    // close in on detected subjects: fill more of the frame and leave less empty space around them
    tgt = Math.min(0.85, tgt * (gKind === 'blob' ? 1.15 : 1.15));
    if (portraitCut) tgt = Math.max(tgt, 0.7);
    const lnT = Math.log(tgt);
    const groupHead = group.map(s => s.head).filter(Boolean);
    const headTop = groupHead.length ? Math.min(...groupHead.map(b => b.y)) : null;
    const hasFace = group.some(s => s.face);

    function score(x, y, cw, ch, parts) {
      const area = cw * ch;
      let u = (anchor[0] - x) / cw, v = (anchor[1] - y) / ch;
      // a whole person or a whole group in frame is placed by their body, not by their eyes
      let bodyShot = false;
      if (!portraitCut && (gKind === 'person' || gKind === 'people') && G.y + G.h < h * 0.985 && inter(G, x, y, cw, ch) / (G.w * G.h) > 0.93 && G.h / ch > 0.6) { u = (G.x + G.w / 2 - x) / cw; v = (G.y + G.h / 2 - y) / ch; bodyShot = true; }
      // 1. completeness: nothing important cut off
      let comp = 1, cut = '';
      for (const s of subs) {
        const inG = group.includes(s);
        if (s.head && (s.kind === 'person' || s.kind === 'face')) {
          const hf = inter(s.head, x, y, cw, ch) / (s.head.w * s.head.h);
          if (hf > 0.03 && hf < 0.97) comp *= inG ? 0.1 : 0.55;
          else if (hf <= 0.03 && inG) comp *= 0.05;
        }
        if (s.kind === 'person') {
          const f = inter(s, x, y, cw, ch) / (s.w * s.h);
          if (inG && portraitCut) { /* body already cut by the photo: only the head has to stay whole */ }
          else if (inG) {
            if (f < 0.97) {
              const yc = (y + ch - s.y) / s.h;
              if (yc < 0.98) {
                // a person with arms or legs spread (wide box) is a full-body shot: don't cut them
                const spread = s.w / s.h > 0.6;
                if (!s.face || spread) comp *= spread ? 0.35 : 0.6;
                else if ((yc > 0.3 && yc < 0.42) || (yc > 0.5 && yc < 0.62) || (yc > 0.65 && yc < 0.72)) { comp *= 0.96; cut = yc < 0.45 ? 'chest' : yc < 0.63 ? 'waist' : 'thigh'; }
                else if (yc > 0.74 && yc < 0.84) comp *= 0.55;
                else if (yc > 0.86) comp *= 0.45;
                else comp *= 0.75;
              }
              const ov = Math.max(0, Math.min(s.x + s.w, x + cw) - Math.max(s.x, x)) / s.w;
              if (ov < 0.92) comp *= Math.max(0.35, 1 - (1 - ov) * 2.2);
            }
          } else if (f > 0.12 && f < 0.9) comp *= 0.78;
        } else if (s.kind !== 'face') {
          const f = inter(s, x, y, cw, ch) / (s.w * s.h);
          if (inG) { if (f < 0.95) comp *= 0.1 + 0.9 * f ** 4; }
          else if (f > 0.15 && f < 0.85) comp *= 0.92 - 0.22 * clamp(s.imp / maxImp, 0, 1);
        }
      }
      if (gKind === 'blob') { const f = inter(G, x, y, cw, ch) / (G.w * G.h); if (f < 0.97) comp *= 0.15 + 0.85 * f ** 4; }
      if (comp < 0.04) return 0;
      // 2. subject size
      const aG = inter(G, x, y, cw, ch), r = aG / area;
      const size = Math.exp(-((Math.log(r + 1e-4) - lnT) ** 2) / (2 * 0.5 * 0.5));
      // 3. placement on power points, with room in the direction a face looks
      const pts = bodyShot ? [[0.5, 0.5, 1], [0.5, 0.55, 1], [1 / 3, 0.5, 0.9], [2 / 3, 0.5, 0.9]]
        : hasFace || gKind === 'person' || gKind === 'people'
        ? [[1 / 3, 1 / 3, 1], [2 / 3, 1 / 3, 1], [0.5, 0.33, 0.92], [1 / 3, 0.4, 0.9], [2 / 3, 0.4, 0.9]]
        : [[1 / 3, 1 / 3, 1], [2 / 3, 1 / 3, 1], [1 / 3, 2 / 3, 1], [2 / 3, 2 / 3, 1], [0.5, 0.5, 0.78], [0.5, 1 / 3, 0.8], [0.5, 2 / 3, 0.8]];
      let place = 0.12, pp = null;
      for (const [pu, pv, wt0] of pts) {
        let wt = wt0;
        if (gaze > 0) wt *= pu > 0.55 ? 0.55 : pu < 0.45 ? 1.08 : 0.85;
        if (gaze < 0) wt *= pu < 0.45 ? 0.55 : pu > 0.55 ? 1.08 : 0.85;
        const q = wt * Math.exp(-((u - pu) ** 2 + (v - pv) ** 2) / (2 * 0.075 * 0.075));
        if (q > place) { place = q; pp = [pu, pv]; }
      }
      place = Math.min(1, place);
      // 4. headroom
      let head = 1;
      if (headTop !== null) {
        const hr = (headTop - y) / ch;
        head = hr < 0.015 ? 0.7 : hr <= 0.14 ? 1 : Math.max(0.4, Math.exp(-(((hr - 0.14) / 0.13) ** 2)));
      }
      // 5. background clutter
      const gx0 = clamp(Math.max(G.x, x), 0, w) | 0, gy0 = clamp(Math.max(G.y, y), 0, h) | 0, gx1 = clamp(Math.ceil(Math.min(G.x + G.w, x + cw)), 0, w), gy1 = clamp(Math.ceil(Math.min(G.y + G.h, y + ch)), 0, h);
      const giA = Math.max(1, (gx1 - gx0) * (gy1 - gy0));
      const sIn = gx1 > gx0 && gy1 > gy0 ? sum(TS, gx0, gy0, gx1, gy1) : 0;
      const sAll = sum(TS, x, y, x + cw, y + ch), bgA = Math.max(1, area - giA);
      const subD = sIn / giA, bgD = Math.max(0, sAll - sIn) / bgA;
      let clutter = Math.exp(-1.5 * bgD / (subD + 1e-6));
      const eIn = gx1 > gx0 && gy1 > gy0 ? sum(TE, gx0, gy0, gx1, gy1) : 0;
      const ebg = Math.max(0, sum(TE, x, y, x + cw, y + ch) - eIn) / bgA / (meanE + 1e-6);
      clutter *= Math.exp(-0.22 * Math.max(0, ebg - 0.9));
      clutter = 0.25 + 0.75 * clutter;
      // 6. things poking in at the edges
      const dens = sAll / area, band = Math.max(1, Math.round(Math.min(cw, ch) * 0.07));
      let pen = 0;
      const edge = bd => { const q = bd / (dens + 1e-6); if (q > 1.05) pen += (q - 1.05) * 0.12; };
      if (x > 0) edge(sum(TS, x, y, x + band, y + ch) / (band * ch));
      if (x + cw < w) edge(sum(TS, x + cw - band, y, x + cw, y + ch) / (band * ch));
      if (y > 0) edge(sum(TS, x, y, x + cw, y + band) / (band * cw));
      if (y + ch < h) edge(sum(TS, x, y + ch - band, x + cw, y + ch) / (band * cw));
      const border = Math.max(0.55, 1 - pen);
      // 7. subject separation: sharp subject, softer background
      const shIn = gx1 > gx0 && gy1 > gy0 ? sum(TSH, gx0, gy0, gx1, gy1) / giA : 0;
      const shBg = Math.max(0, sum(TSH, x, y, x + cw, y + ch) - shIn * giA) / bgA;
      const sepRaw = 1 / (1 + Math.exp(-1.4 * Math.log((shIn + 1) / (shBg + 1))));
      const sep = 0.6 + 0.4 * sepRaw;
      // 8. exposure inside the crop
      const hi = sum(THI, x, y, x + cw, y + ch) / area, lo = sum(TLO, x, y, x + cw, y + ch) / area;
      const m = sum(TL, x, y, x + cw, y + ch) / area, sd = Math.sqrt(Math.max(0, sum(TL2, x, y, x + cw, y + ch) / area - m * m));
      const expo = (1 - Math.min(0.8, hi * 2.5)) * (1 - Math.min(0.8, lo * 2)) * (0.55 + 0.45 * Math.exp(-(((m - 118) / 70) ** 2))) * Math.min(1, 0.55 + sd / 55);
      // 9. horizon on a third, not through the middle
      let hz = 1, hzGood = false;
      if (horizon !== null) {
        const vh = (horizon - y) / ch;
        if (vh > 0.04 && vh < 0.96) {
          const q = Math.max(Math.exp(-(((vh - 1 / 3) / 0.07) ** 2)), Math.exp(-(((vh - 2 / 3) / 0.07) ** 2)));
          hz = (hasPeople ? 0.88 : 0.72) + (hasPeople ? 0.12 : 0.28) * q;
          if (Math.abs(vh - 0.5) < 0.06) hz *= 0.9;
          hzGood = q > 0.6;
        } else if (vh > -0.02 && vh < 1.02) hz = 0.85;
      }
      // 10. leading lines into the subject
      const eS = sum(TES, x, y, x + cw, y + ch), llR = eS > 0 ? sum(TLL, x, y, x + cw, y + ch) / eS : 0;
      const llq = eS > area * meanE * 0.25 ? clamp((llR - 0.36) / 0.22, 0, 1) : 0;
      const ll = 0.88 + 0.12 * llq;
      // 11. visual balance
      const mx = sAll > 0 ? (sum(TSx, x, y, x + cw, y + ch) / sAll - x) / cw : 0.5;
      const bal = 1 - 0.3 * Math.max(0, Math.abs(mx - 0.5) - 0.22) / 0.28;
      // 12. dead space: empty bands along the edges and empty area overall
      let dead = 1;
      const bw = Math.max(1, Math.round(cw * 0.22)), bh = Math.max(1, Math.round(ch * 0.22));
      const side = (x0, y0, x1, y1) => { const a2 = (x1 - x0) * (y1 - y0), q = (sum(TS, x0, y0, x1, y1) / a2) / (dens + 1e-6); if (q < 0.4) dead *= 0.68 + 0.32 * (q / 0.4); };
      side(x, y, x + bw, y + ch); side(x + cw - bw, y, x + cw, y + ch); side(x, y, x + cw, y + bh); side(x, y + ch - bh, x + cw, y + ch);
      const emptyFrac = sum(TD, x, y, x + cw, y + ch) / area;
      dead *= Math.exp(-2.4 * Math.max(0, emptyFrac - 0.22));
      // messy jumble left in the background
      const chIn = gx1 > gx0 && gy1 > gy0 ? sum(TCH, gx0, gy0, gx1, gy1) : 0;
      const chBg = Math.max(0, sum(TCH, x, y, x + cw, y + ch) - chIn) / bgA;
      const mess = Math.exp(-1.3 * Math.max(0, chBg - 0.12));
      // 13. keep enough pixels
      const s = Math.sqrt(area / n);
      const res = s < (live ? 0.24 : 0.17) ? Math.pow(s / (live ? 0.24 : 0.17), 0.8) : 1;
      // prefer the decisive, tighter frame when two crops are otherwise close
      const tight = Math.pow(1 - 0.55 * s, 0.6);
      const total = Math.pow(comp, 1.5) * Math.pow(size, 0.9) * Math.pow(place, 0.8) * Math.pow(head, 0.6) * Math.pow(clutter, 0.8) * border * Math.pow(sep, 0.6) * Math.pow(expo, 0.5) * hz * ll * Math.pow(bal, 0.4) * res * tight * Math.pow(dead, 1.3) * mess;
      if (parts) Object.assign(parts, { dead, mess, comp, cut, size, place, pp, u, v, head, clutter, sep: sepRaw, expo, hz, hzGood, llq, bal });
      return total;
    }

    /* symmetry, checked only for the best crops */
    function symmetry(x, y, cw, ch) {
      const N = 14, vals = [];
      let sumv = 0;
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const v = L[clamp(Math.round(y + (j + 0.5) * ch / N), 0, h - 1) * w + clamp(Math.round(x + (i + 0.5) * cw / N), 0, w - 1)]; vals.push(v); sumv += v; }
      const mean = sumv / vals.length;
      let sd = 0, d = 0;
      for (const v of vals) sd += (v - mean) ** 2;
      sd = Math.sqrt(sd / vals.length);
      for (let j = 0; j < N; j++) for (let i = 0; i < N / 2; i++) d += Math.abs(vals[j * N + i] - vals[j * N + N - 1 - i]);
      d /= N * N / 2;
      return clamp(1 - d / (sd * 1.1 + 5), 0, 1);
    }

    /* search: many sizes, aspect ratios and positions */
    const aspects = live
      ? [[w / h, 'Original'], [1, '1:1'], [4 / 5, '4:5'], [3 / 4, '3:4'], [9 / 16, '9:16'], [16 / 9, '16:9']]
      : [[w / h, 'Original'], [1, '1:1'], [4 / 5, '4:5'], [3 / 4, '3:4'], [2 / 3, '2:3'], [9 / 16, '9:16'], [3 / 2, '3:2'], [16 / 9, '16:9']];
    const step = Math.max(1, Math.round(Math.min(w, h) / (live ? 18 : 30)));
    const top = [];
    const push = c => {
      if (top.length >= 60 && c.s <= top[top.length - 1].s) return;
      let i = top.length; while (i > 0 && top[i - 1].s < c.s) i--;
      top.splice(i, 0, c); if (top.length > 60) top.pop();
    };
    for (const [ar, label] of aspects) {
      const maxW = Math.min(w, h * ar);
      for (let s = live ? 0.2 : 0.14; s <= 1.0001; s += live ? 0.07 : 0.04) {
        const cw = Math.round(maxW * s), ch = Math.round(cw / ar);
        if (cw < 10 || ch < 10 || cw > w || ch > h) continue;
        if (Math.max(cw, ch) / sc < minPx && s < 0.999) continue;
        const xa = Math.max(0, Math.floor(anchor[0] - 0.9 * cw)), xb = Math.min(w - cw, Math.ceil(anchor[0] - 0.1 * cw));
        const ya = Math.max(0, Math.floor(anchor[1] - 0.9 * ch)), yb = Math.min(h - ch, Math.ceil(anchor[1] - 0.1 * ch));
        for (let y = ya; y <= yb; y += step) for (let x = xa; x <= xb; x += step) {
          const v = score(x, y, cw, ch);
          if (v > 0) push({ x, y, w: cw, h: ch, s: v, a: label, ar });
        }
        if (Math.abs(s - 1) < 0.03 && Math.abs(ar - w / h) < 0.01) push({ x: 0, y: 0, w, h, s: score(0, 0, w, h), a: label, ar });
      }
    }
    if (!top.length) push({ x: 0, y: 0, w, h, s: score(0, 0, w, h) || 0.01, a: 'Original', ar: w / h });
    // refine the best ones with small moves
    const refineN = live ? 8 : 16;
    for (const c of top.slice(0, refineN)) {
      for (let round = 0; round < (live ? 2 : 4); round++) {
        let improved = false;
        const moves = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
        for (const [dx, dy, ds] of moves) {
          const cw = clamp(Math.round(c.w * (1 + ds * 0.04)), 10, w), ch = Math.round(cw / c.ar);
          if (ch > h || ch < 10 || Math.max(cw, ch) / sc < minPx) continue;
          const st = Math.max(1, Math.round(step / (round + 2)));
          const x = clamp(c.x + dx * st - (cw - c.w) / 2 | 0, 0, w - cw), y = clamp(c.y + dy * st - (ch - c.h) / 2 | 0, 0, h - ch);
          const v = score(x, y, cw, ch);
          if (v > c.s) { Object.assign(c, { x, y, w: cw, h: ch, s: v }); improved = true; }
        }
        if (!improved) break;
      }
      // symmetric scenes look best centred
      const sym = symmetry(c.x, c.y, c.w, c.h);
      c.sym = sym;
      if (sym > 0.7) {
        const mxc = (anchor[0] - c.x) / c.w;
        c.s *= 1 + 0.3 * (sym - 0.7) / 0.3 * Math.exp(-((mxc - 0.5) ** 2) / (2 * 0.06 * 0.06));
      }
    }
    top.sort((p, q) => q.s - p.s);
    const iou = (p, q) => { const a = inter(p, q.x, q.y, q.w, q.h); return a / (p.w * p.h + q.w * q.h - a); };
    const keep = [];
    for (const c of top) { if (keep.every(q => iou(c, q) < 0.5)) keep.push(c); if (keep.length >= K) break; }

    /* describe the subject in plain words, from what it is and how the light falls on it */
    let outdoor = false;
    {
      // open sky: a smooth blue or glowing band right across the top of the frame
      let skyCols = 0;
      const band = Math.max(1, Math.round(h * 0.15));
      for (let x = 0; x < w; x++) {
        let ok = 0;
        for (let y = 0; y < band; y++) { const i = y * w + x, warm = A0[i] * 0.6 + B0[i] * 0.8; if (L0[i] > 60 && E[i] < meanE * 1.2 && (B0[i] < -6 || (warm > 20 && L0[i] > 110))) ok++; }
        if (ok > band * 0.6) skyCols++;
      }
      if (skyCols > w * 0.75) outdoor = true;
      if (subs.some(s => s.kind === 'weak' || ['tv', 'laptop', 'book', 'clock', 'cup', 'bottle', 'keyboard', 'mouse'].includes(s.label))) outdoor = false;
    }
    function describe() {
      const x0 = clamp(Math.floor(G.x), 0, w - 1), y0 = clamp(Math.floor(G.y), 0, h - 1), x1 = clamp(Math.ceil(G.x + G.w), x0 + 1, w), y1 = clamp(Math.ceil(G.y + G.h), y0 + 1, h);
      let sl = 0, sa = 0, sb = 0, sch = 0, ev = 0, et = 0, cnt = 0, spc = 0, gpx = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
        const i = y * w + x; sl += L0[i]; sa += A0[i]; sb += B0[i]; sch += CH[i]; spc += spk[i]; cnt++;
        if (A0[i] < -4 && B0[i] > -12) gpx++;
        const e = E[i]; et += e; if (Math.abs(GX[i]) > 1.5 * Math.abs(GY[i])) ev += e;
      }
      const sparkle = spc / cnt;
      const mLs = sl / cnt, mAs = sa / cnt, mBs = sb / cnt, chaos = sch / cnt, vert = et ? ev / et : 0, edgeD = et / cnt / (meanE + 1e-6);
      // the light on it, compared with the frame around it
      let around = 0, an = 0;
      for (let y = Math.max(0, y0 - 6); y < Math.min(h, y1 + 6); y++) for (let x = Math.max(0, x0 - 6); x < Math.min(w, x1 + 6); x++) if (x < x0 || x >= x1 || y < y0 || y >= y1) { around += L0[y * w + x]; an++; }
      around = an ? around / an : mL;
      const warmth = mAs * 0.6 + mBs * 0.8;
      let light = '';
      if (mLs < around * 0.62 && around > 120) light = 'backlit';
      else if (warmth > 22 && mLs > around * 1.05) light = mLs > 150 ? 'golden' : 'lit';
      else if (warmth > 18) light = 'warm';
      else if (mLs > around * 1.25) light = 'bright';
      else if (mLs < around * 0.8) light = 'shadowed';
      else if (warmth < -14) light = 'cool';
      // what it is
      let noun;
      if (gKind === 'people') noun = 'group';
      else if (gKind === 'face' || gKind === 'person') noun = 'person';
      else if (gKind !== 'blob' && group[0]) noun = nice(group[0].label).toLowerCase();
      else if (outdoor && (() => {
        // a glowing sky over a dark land line: a ridge or skyline
        const mid = (y0 + y1) / 2;
        let up = 0, dn = 0, nu = 0, nd = 0;
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const v = L0[y * w + x]; if (y < mid) { up += v; nu++; } else { dn += v; nd++; } }
        return nu && nd && up / nu > dn / nd * 1.6 && dn / nd < 110;
      })()) { noun = vert > 0.5 ? 'skyline' : 'mountain ridge'; if (warmth > 8 || light === 'golden' || light === 'lit' || light === 'warm') light = 'sunlit'; }
      else if (!outdoor) {
        noun = edgeD < 0.55 ? 'wall' : sparkle > 0.03 && gpx / cnt > 0.2 ? 'tree' : sparkle > 0.08 && mLs < 140 ? 'lights' : gpx / cnt > 0.35 ? 'plant' : 'subject';
      }
      else {
        const cy = (G.y + G.h / 2) / h, above = horizon !== null ? (G.y + G.h / 2) / h < horizon / h : cy < 0.4;
        const blue = mBs < -12, green = mAs < -8 && mBs > -10, earthy = mAs > 2 && mBs > 4 && mLs < 175;
        if (above && !earthy && edgeD < 0.9) noun = warmth > 18 ? 'sky glow' : chaos > 0.25 ? 'clouds' : 'sky';
        else if (blue && !above && vert < 0.45) noun = edgeD > 1.1 ? 'waves' : 'water';
        else if (green) noun = chaos > 0.3 ? 'trees' : 'greenery';
        else if (vert > 0.55 && chaos < 0.32 && edgeD > 0.9 && !earthy) noun = 'building';
        else if (edgeD < 0.55) noun = 'wall';
        else if (sparkle > 0.03 && gpx / cnt > 0.2) noun = 'tree';
        else if (sparkle > 0.08 && mLs < 140) noun = 'lights';
        else if (earthy && chaos > 0.15 && edgeD > 0.9 && (G.h / h > 0.3 || vert > 0.5) && horizon !== null) noun = G.h > G.w ? 'cliff face' : 'rock face';
        else if (earthy) noun = mLs > 150 ? 'sand' : 'rocks';
        else if (mLs > around * 1.6) noun = 'light';
        else noun = 'detail';
      }
      if (noun === 'lights') light = light === 'backlit' ? '' : 'warm';
      if (noun === 'tree' && sparkle > 0.08) light = 'lit';
      if (noun === 'subject' && !['backlit', 'golden', 'lit'].includes(light)) light = '';
      const name = (light && !(light === 'backlit' && noun === 'light') ? light + ' ' : '') + noun;
      // a short coaching line
      const short = noun.split(' ').slice(-1)[0];
      let hint;
      if (light === 'golden' || light === 'lit' || light === 'warm' || light === 'sunlit') hint = noun.includes('ridge') ? 'Beautiful light on the ridge, stay there' : `Beautiful light, hold the ${noun.includes('cliff') ? 'cliff edge' : short}`;
      else if (light === 'backlit') hint = noun === 'person' || noun === 'group' ? 'Backlit, keep the bright sky behind them' : 'Backlit, keep the glow behind it';
      else if (noun === 'person') hint = 'Give them room to look into';
      else if (noun === 'group') hint = 'Keep every face in';
      else if (noun === 'waves' || noun === 'water') hint = 'Let the shoreline lead in';
      else if (noun.startsWith('sky') || noun === 'clouds') hint = 'Keep the horizon low';
      else if (noun === 'building') hint = 'Keep the lines straight';
      else hint = 'Hold steady, it fills the frame';
      return { name, hint };
    }
    const desc = describe();
    const label = (() => {
      if (gKind === 'people') return group.filter(s => s.kind === 'person' || s.kind === 'face').length + ' people';
      if (gKind === 'face') return 'Face';
      if (gKind === 'blob') return 'Subject';
      return group.length > 1 ? nice(group[0].label) + ' +' + (group.length - 1) : nice(group[0].label);
    })();
    const bestS = keep.length ? keep[0].s : 1;
    function reasons(c) {
      const p = {}; score(c.x, c.y, c.w, c.h, p);
      const r = [];
      if (hasFace && p.comp > 0.9) r.push([0.98, group.filter(s => s.face).length > 1 ? 'Every face kept whole' : 'Face kept whole']);
      if (p.cut && p.comp > 0.85) r.push([0.9, `Cut at the ${p.cut}, not a joint`]);
      if (gaze && p.u !== undefined && ((gaze > 0 && p.u < 0.48) || (gaze < 0 && p.u > 0.52)) && p.place > 0.6) r.push([0.95, 'Room in the direction they look']);
      if (p.place > 0.7 && p.pp) {
        const centred = Math.abs(p.pp[0] - 0.5) < 0.05;
        if (c.sym > 0.75 && centred) r.push([0.93, 'Centred for symmetry']);
        else if (hasFace) r.push([0.85 * p.place, Math.abs(p.pp[1] - 1 / 3) < 0.05 ? 'Eyes on the top third' : 'Eyes high in the frame']);
        else r.push([0.8 * p.place, centred ? 'Subject centred' : 'Subject on a third']);
      }
      if (p.clutter > 0.72) r.push([0.84 * p.clutter, minimal ? 'Clean space around it' : 'Background kept clean']);
      if (p.sep > 0.7) r.push([0.8 * p.sep + 0.1, 'Subject sharp, background soft']);
      if (p.hzGood) r.push([0.86, 'Horizon on a third']);
      if (p.llq > 0.5) r.push([0.7 + 0.25 * p.llq, 'Lines lead to the subject']);
      if (headTop !== null && p.head >= 0.99) r.push([0.72, 'Good headroom']);
      if (p.size > 0.8) r.push([0.6 * p.size, 'Subject fills the frame well']);
      if (p.expo > 0.85) r.push([0.6, 'Good exposure']);
      if (p.dead > 0.95) r.push([0.83, 'No empty dead space']);
      if (p.mess > 0.95 && p.clutter > 0.6) r.push([0.74, 'Messy areas left out']);
      r.sort((a, b) => b[0] - a[0]);
      return r.slice(0, 3).map(q => q[1]);
    }
    const out = keep.map(c => ({
      x: c.x / w, y: c.y / h, w: c.w / w, h: c.h / h, a: c.a,
      score: Math.round(clamp(100 * Math.pow(c.s, 0.45), 1, 99)), raw: c.s, rel: c.s / bestS,
      reasons: reasons(c)
    }));
    return {
      list: out, label, name: desc.name, hint: desc.hint, subject: { x: G.x / w, y: G.y / h, w: G.w / w, h: G.h / h }, mode: status === 'ready' ? 'ai' : 'basic', tilt, horizon: horizon !== null ? horizon / h : null,
      subjects: subs.slice(0, 8).map(s => ({ x: s.x / w, y: s.y / h, w: s.w / w, h: s.h / h, label: nice(s.label), inGroup: group.includes(s) })),
      scoreOf(b) {
        let cw = Math.round(b.w * w), ch = Math.round(b.h * h);
        cw = clamp(cw, 10, w); ch = clamp(ch, 10, h);
        const x = clamp(Math.round(b.x * w), 0, w - cw), y = clamp(Math.round(b.y * h), 0, h - ch);
        const v = score(x, y, cw, ch);
        return { raw: v, score: Math.round(clamp(100 * Math.pow(v, 0.45), 1, 99)), reasons: reasons({ x, y, w: cw, h: ch, sym: symmetry(x, y, cw, ch) }) };
      }
    };
  }

  window.Framer = { init, detect, analyze, get status() { return status; } };
})();
