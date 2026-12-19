/*
  Eyeline auto edit: reads the scene on the device and picks an edit for it.
  It measures brightness, contrast, colour cast, how warm or blue the sky is,
  greenery, shadows and highlights, uses the AI detector's faces and food,
  then names the scene and sets levels, white balance, exposure, shadows,
  highlights, contrast, vibrance and warmth to suit it.
*/
(function () {
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const FOOD = new Set(['banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'bowl', 'cup', 'wine glass']);
  const cv = document.createElement('canvas');
  const cx = cv.getContext('2d', { willReadFrequently: true });

  function hue(r, g, b, mx, mn) {
    const d = mx - mn;
    if (d < 1e-6) return 0;
    let h = mx === r ? (g - b) / d % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
    h *= 60; return h < 0 ? h + 360 : h;
  }

  // crop: {x,y,w,h} in source pixels; det: detections normalised to the whole source
  function analyze(src, sw, sh, crop, det, size) {
    crop = crop || { x: 0, y: 0, w: sw, h: sh };
    const S = size || 160, k = S / Math.max(crop.w, crop.h);
    const w = Math.max(8, Math.round(crop.w * k)), h = Math.max(8, Math.round(crop.h * k)), n = w * h;
    cv.width = w; cv.height = h;
    cx.drawImage(src, crop.x, crop.y, crop.w, crop.h, 0, 0, w, h);
    const d = cx.getImageData(0, 0, w, h).data;
    const hist = new Uint32Array(256);
    let sumL = 0, sumL2 = 0, sumS = 0, warm = 0, topWarm = 0, topN = 0, sky = 0, green = 0, shad = 0, high = 0;
    let nr = 0, ng = 0, nb = 0, nn = 0, magenta = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const j = (y * w + x) * 4, r = d[j], g = d[j + 1], b = d[j + 2];
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b), L = 0.299 * r + 0.587 * g + 0.114 * b;
      const s = mx ? (mx - mn) / mx : 0, v = mx / 255, H = hue(r, g, b, mx, mn);
      hist[Math.round(L)]++; sumL += L; sumL2 += L * L; sumS += s;
      if (L < 40) shad++; if (L > 235) high++;
      const isWarm = s > 0.33 && v > 0.35 && (H < 50 || H > 320);
      if (isWarm) warm++;
      if (s > 0.25 && v > 0.3 && H > 280 && H < 335) magenta++;
      if (y < h * 0.45) { topN++; if (isWarm || (s > 0.25 && v > 0.3 && H > 280)) topWarm++; if (s > 0.18 && v > 0.4 && H > 185 && H < 250) sky++; }
      if (s > 0.25 && v > 0.15 && H > 65 && H < 165) green++;
      if (L > 45 && L < 220 && s < 0.3) { nr += r; ng += g; nb += b; nn++; }
    }
    const mean = sumL / n, sd = Math.sqrt(Math.max(0, sumL2 / n - mean * mean)), meanS = sumS / n;
    const pct = q => { let c = 0, t = q * n; for (let i = 0; i < 256; i++) { c += hist[i]; if (c >= t) return i; } return 255; };
    const p1 = pct(0.005), p99 = pct(0.995);
    const f = { warm: warm / n, topWarm: topN ? topWarm / topN : 0, sky: topN ? sky / topN : 0, green: green / n, shad: shad / n, high: high / n, magenta: magenta / n };
    // detections inside the crop
    const inCrop = b => { const cxn = (b.x + b.w / 2) * sw, cyn = (b.y + b.h / 2) * sh; return cxn > crop.x && cxn < crop.x + crop.w && cyn > crop.y && cyn < crop.y + crop.h; };
    const faces = (det && det.faces || []).filter(inCrop);
    const faceArea = faces.reduce((a, b) => a + (b.w * sw * b.h * sh) / (crop.w * crop.h), 0);
    const food = (det && det.objects || []).filter(o => FOOD.has(o.label) && inCrop(o) && o.score > 0.4).length;
    const people = (det && det.objects || []).filter(o => o.label === 'person' && inCrop(o) && o.score > 0.5).length;

    let scene = 'Everyday', p = { bri: 0, con: 6, sat: 0, vib: 15, warm: 0, sh: 10, hl: 10, fade: 0 }, wbAmt = 0.6;
    if (mean < 62 && p99 < 215) {
      scene = 'Night'; p = { bri: 6, con: 10, sat: 0, vib: 12, warm: 0, sh: 40, hl: 15, fade: 0 }; wbAmt = 0.3;
    } else if ((f.topWarm > 0.28 || (f.warm > 0.3 && meanS > 0.3)) && faceArea < 0.05) {
      scene = 'Sunset'; p = { bri: 0, con: 18, sat: 8, vib: 38, warm: 12, sh: 12, hl: 30, fade: 0 }; wbAmt = 0;
    } else if (faces.length && faceArea > 0.012) {
      scene = faces.length > 1 || people > 1 ? 'Group portrait' : 'Portrait';
      p = { bri: 0, con: 6, sat: -4, vib: 16, warm: 6, sh: 25, hl: 18, fade: 4 }; wbAmt = 0.55;
    } else if (food) {
      scene = 'Food'; p = { bri: 6, con: 10, sat: 4, vib: 26, warm: 10, sh: 15, hl: 12, fade: 0 }; wbAmt = 0.5;
    } else if (f.shad > 0.2 && f.high > 0.07) {
      scene = 'Backlit'; p = { bri: 4, con: -4, sat: 0, vib: 14, warm: 0, sh: 55, hl: 40, fade: 0 };
    } else if (f.sky > 0.25 || (f.green > 0.25 && f.sky > 0.1)) {
      scene = 'Landscape'; p = { bri: 0, con: 12, sat: 0, vib: 32, warm: 0, sh: 16, hl: 30, fade: 0 };
    } else if (f.green > 0.35) {
      scene = 'Nature'; p = { bri: 0, con: 10, sat: 0, vib: 28, warm: 4, sh: 18, hl: 15, fade: 0 };
    } else if (mean > 185 && meanS < 0.15) {
      scene = 'Bright'; p = { bri: -4, con: 12, sat: 0, vib: 10, warm: -4, sh: 0, hl: 30, fade: 0 };
    } else if (sd < 42 && meanS < 0.22) {
      scene = 'Flat light'; p = { bri: 0, con: 22, sat: 0, vib: 26, warm: 8, sh: 10, hl: 10, fade: 0 };
    }
    // exposure toward a healthy middle, gentler for night and sunsets
    const target = scene === 'Night' ? 85 : scene === 'Sunset' ? 112 : 122;
    p.bri += clamp((target - mean) * (scene === 'Night' ? 0.25 : 0.32), -18, 22);
    // levels: stretch to use the full range
    const bp = clamp(p1 - 2, 0, 32), wp = clamp(p99 + 2, 215, 255);
    // white balance from the neutral pixels, keeping a little of the mood
    let gains = [1, 1, 1];
    if (nn > n * 0.05 && wbAmt > 0) {
      const ar = nr / nn, ag = ng / nn, ab = nb / nn, m = (ar + ag + ab) / 3;
      gains = [ar, ag, ab].map(c => clamp(1 + ((m / c) - 1) * wbAmt, 0.85, 1.18));
      if (ar - ab > 25 && wbAmt) gains = gains.map((g, i) => i === 2 ? clamp(g * 1.02, 0.85, 1.2) : g); // strong indoor warm light
    }
    p.bri = clamp(p.bri, -20, 24);
    for (const key of Object.keys(p)) p[key] = Math.round(p[key]);
    const notes = [];
    if (p.vib >= 25) notes.push('Colours boosted');
    if (p.con >= 15) notes.push('More contrast');
    if (p.sh >= 35) notes.push('Shadows lifted');
    if (p.hl >= 28) notes.push('Bright sky recovered');
    if (Math.abs(gains[0] - gains[2]) > 0.04) notes.push('Colour cast fixed');
    if (p.bri >= 8) notes.push('Brightened'); else if (p.bri <= -8) notes.push('Toned down');
    if (scene === 'Portrait' || scene === 'Group portrait') notes.unshift('Skin tones kept natural');
    return { scene, params: { ...p, bp, wp, gains }, notes: notes.slice(0, 3) };
  }

  // a light CSS approximation of the look, for the live preview
  function cssFilter(a) {
    if (!a) return 'none';
    const p = a.params;
    return `brightness(${(1 + p.bri / 220).toFixed(3)}) contrast(${(1 + p.con / 180).toFixed(3)}) saturate(${(1 + (p.sat + p.vib * 0.55) / 100).toFixed(3)})${p.warm > 0 ? ` sepia(${(p.warm / 320).toFixed(3)})` : ''}`;
  }

  window.AutoEdit = { analyze, cssFilter };
})();
