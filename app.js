import { FilesetResolver, PoseLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
const MODEL = m => `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${m}/float16/latest/pose_landmarker_${m}.task`;

/* ---------- geometry ---------- */
const deg = r => r * 180 / Math.PI;
const ang = (a, b, c) => { let d = Math.abs(deg(Math.atan2(a.y - b.y, a.x - b.x) - Math.atan2(c.y - b.y, c.x - b.x))); return d > 180 ? 360 - d : d; };
const fromDown = (a, b) => Math.abs(deg(Math.atan2(b.x - a.x, b.y - a.y)));   // segment a→b vs straight down
const fromUp = (a, b) => Math.abs(deg(Math.atan2(b.x - a.x, a.y - b.y)));     // segment a→b vs straight up
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, v: Math.min(a.v, b.v) });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const SIDES = { L: { sh: 11, el: 13, wr: 15, hp: 23, kn: 25, an: 27, ft: 31 }, R: { sh: 12, el: 14, wr: 16, hp: 24, kn: 26, an: 28, ft: 32 } };
const raiseL = J => ang(J.L.hp, J.L.sh, J.L.el), raiseR = J => ang(J.R.hp, J.R.sh, J.R.el);
const elbow = s => ang(s.sh, s.el, s.wr);
const lean = s => fromUp(s.hp, s.sh);

/* ---------- exercises ----------
   hi: true  → the resting position is the HIGH angle (curl starts straight-armed)
   rest / peak: thresholds that define "back at rest" and "reached the top of the rep"
   checks: [name, test(rep), coaching cue]                                         */
const EX = [
  { id: "curl", name: "Dumbbell curl", view: "Side view", hint: "Stand side-on. Shoulder, elbow, wrist and hip in frame.",
    need: ["sh", "el", "wr", "hp"], chain: ["sh", "el", "wr"], guide: "sh", label: "Elbow",
    value: elbow, hi: true, rest: 145, peak: 70,
    track: s => ({ ua: fromDown(s.sh, s.el), lean: lean(s) }),
    live: [["Elbow", elbow], ["Upper arm", s => fromDown(s.sh, s.el)], ["Torso lean", lean]],
    checks: [
      ["Full extension at the bottom", r => r.rest >= 155, "Straighten your arm all the way"],
      ["Full squeeze at the top", r => r.peak <= 55, "Curl higher and squeeze"],
      ["Elbow stays pinned", r => r.max("ua") <= 30, "Keep your elbow pinned"],
      ["No body swing", r => r.span("lean") <= 10, "Stop swinging"],
      ["Slow lowering", r => r.tBack >= 0.9, "Lower slower"],
    ] },
  { id: "squat", name: "Squat", view: "Side view", hint: "Side-on, whole body from head to feet in frame.",
    need: ["sh", "hp", "kn", "an"], chain: ["hp", "kn", "an"], label: "Knee",
    value: s => ang(s.hp, s.kn, s.an), hi: true, rest: 155, peak: 115,
    track: s => ({ lean: lean(s), drop: (s.hp.y - s.kn.y) / (dist(s.hp, s.kn) || 1) }),
    live: [["Knee", s => ang(s.hp, s.kn, s.an)], ["Hip", s => ang(s.sh, s.hp, s.kn)], ["Torso lean", lean]],
    checks: [
      ["Hips down to parallel", r => r.peak <= 95 || r.max("drop") >= -0.05, "Sit deeper"],
      ["Full lockout at the top", r => r.rest >= 165, "Stand all the way up"],
      ["Chest up", r => r.max("lean") <= 50, "Keep your chest up"],
      ["Controlled descent", r => r.tTo >= 0.8, "Lower under control"],
    ] },
  { id: "row", name: "Dumbbell row", view: "Side view", hint: "Side-on, bent over a bench. Shoulder, arm and hip in frame.",
    need: ["sh", "el", "wr", "hp"], chain: ["sh", "el", "wr"], label: "Elbow",
    value: elbow, hi: true, rest: 140, peak: 105,
    track: s => ({ lean: lean(s) }),
    live: [["Elbow", elbow], ["Torso angle", lean], ["Arm to torso", s => ang(s.hp, s.sh, s.el)]],
    checks: [
      ["Full stretch at the bottom", r => r.rest >= 150, "Let the arm hang fully"],
      ["Elbow past the torso", r => r.peak <= 90, "Pull higher, elbow back"],
      ["Torso stays still", r => r.span("lean") <= 12, "Keep your torso still"],
      ["Hinged over", r => r.min("lean") >= 45, "Hinge further forward"],
      ["Controlled lowering", r => r.tBack >= 0.8, "Lower slower"],
    ] },
  { id: "pushup", name: "Push-up", view: "Side view", hint: "Phone on the floor, side-on, head to feet in frame.",
    need: ["sh", "el", "wr", "hp", "an"], chain: ["sh", "el", "wr"], label: "Elbow",
    value: elbow, hi: true, rest: 150, peak: 110,
    track: s => ({ line: ang(s.sh, s.hp, s.an) }),
    live: [["Elbow", elbow], ["Body line", s => ang(s.sh, s.hp, s.an)], ["Hip", s => ang(s.sh, s.hp, s.kn)]],
    checks: [
      ["Chest to depth", r => r.peak <= 90, "Go lower"],
      ["Full lockout", r => r.rest >= 160, "Push all the way up"],
      ["Straight body", r => r.min("line") >= 160, "Brace, hips in line"],
      ["Controlled lowering", r => r.tTo >= 0.7, "Lower slower"],
    ] },
  { id: "press", name: "Shoulder press", view: "Front or side", hint: "Face the camera or stand side-on. Upper body in frame.",
    need: ["sh", "el", "wr", "hp"], chain: ["sh", "el", "wr"], label: "Elbow",
    value: elbow, hi: false, rest: 100, peak: 150,
    track: s => ({ lean: lean(s) }),
    live: [["Elbow", elbow], ["Upper arm", s => 180 - fromDown(s.sh, s.el)], ["Torso lean", lean]],
    checks: [
      ["Full lockout", r => r.peak >= 165, "Press to full lockout"],
      ["Full depth", r => r.rest <= 85, "Lower to shoulder level"],
      ["No back arch", r => r.span("lean") <= 10, "Brace, don't lean back"],
      ["Controlled lowering", r => r.tBack >= 0.9, "Lower slower"],
    ] },
  { id: "raise", name: "Lateral raise", view: "Front view", hint: "Face the camera. Hips to hands in frame.",
    both: true, need: ["sh", "el", "hp"], chain: ["hp", "sh", "el"], label: "Arm",
    value: (s, J) => (raiseL(J) + raiseR(J)) / 2, hi: false, rest: 35, peak: 65,
    track: (s, J) => ({ asym: Math.abs(raiseL(J) - raiseR(J)), lean: fromUp(mid(J.L.hp, J.R.hp), mid(J.L.sh, J.R.sh)) }),
    live: [["Left arm", (s, J) => raiseL(J)], ["Right arm", (s, J) => raiseR(J)], ["Torso lean", (s, J) => fromUp(mid(J.L.hp, J.R.hp), mid(J.L.sh, J.R.sh))]],
    checks: [
      ["Reach shoulder height", r => r.peak >= 80, "Raise to shoulder height"],
      ["Stop at shoulder height", r => r.peak <= 105, "Don't go above shoulders"],
      ["Both arms even", r => r.max("asym") <= 15, "Raise both arms evenly"],
      ["No body swing", r => r.span("lean") <= 8, "Stay still, no swinging"],
      ["Controlled lowering", r => r.tBack >= 0.9, "Lower slower"],
    ] },
];

/* ---------- rep tracker ---------- */
class Tracker {
  constructor(ex) { this.ex = ex; this.reset(); }
  reset() { this.state = "wait"; this.since = null; this.rep = null; this.pend = null; this.rx = null; this.rxT = 0; }
  inRest(v) { return this.ex.hi ? v >= this.ex.rest : v <= this.ex.rest; }
  inPeak(v) { return this.ex.hi ? v <= this.ex.peak : v >= this.ex.peak; }
  towardPeak(a, b) { return this.ex.hi ? a < b : a > b; }   // is a further toward the peak than b
  push(f) {
    const v = f.v; let out = null;
    if (this.pend) {                                  // settle the rest position after a rep, then score it
      const p = this.pend; p.post.push(f);
      if (this.towardPeak(p.rx, v)) p.rx = v;
      const back = Math.abs(v - p.rx) > 8 && this.towardPeak(v, p.rx);
      if (back || f.t - p.end > 700 || !this.inRest(v)) out = this.finish();
    }
    switch (this.state) {
      case "wait":
        if (this.inRest(v)) { this.since ??= f.t; if (f.t - this.since > 300) { this.state = "rest"; this.rx = v; this.rxT = f.t; } }
        else this.since = null;
        break;
      case "rest":
        if (this.rx == null || this.towardPeak(this.rx, v)) this.rx = v;
        if (Math.abs(v - this.rx) <= 4) this.rxT = f.t;          // last moment still at the rest position
        if (!this.inRest(v)) this.rep = { fr: [f], pk: v, pkT: f.t, t0: this.rxT, hit: false };
        if (this.rep) this.state = "move";
        break;
      case "move": {
        const r = this.rep; r.fr.push(f);
        if (this.towardPeak(v, r.pk)) { r.pk = v; r.pkT = f.t; }
        if (this.inPeak(v)) r.hit = true;
        if (this.inRest(v)) {
          this.state = "rest"; this.rx = v; this.rxT = f.t;
          if (r.hit) this.pend = { r, end: f.t, rx: v, post: [f] };
          else {
            const go = Math.abs(r.pk - this.ex.rest) / Math.abs(this.ex.peak - this.ex.rest);
            if (go > 0.4) out = { partial: true };
          }
          this.rep = null;
        }
      }
    }
    return out;
  }
  finish() {
    const { r, rx, post } = this.pend; this.pend = null;
    const rxT = (post.find(f => Math.abs(f.v - rx) <= 4) || post[0]).t;   // first moment back at rest
    const col = k => r.fr.map(f => f[k]);
    const rep = {
      peak: r.pk, rest: rx, tTo: (r.pkT - r.t0) / 1000, tBack: (rxT - r.pkT) / 1000,
      max: k => Math.max(...col(k)), min: k => Math.min(...col(k)), span: k => Math.max(...col(k)) - Math.min(...col(k)),
    };
    rep.res = this.ex.checks.map(([name, test, tip]) => ({ name, tip, ok: !!test(rep) }));
    rep.score = Math.round(100 * rep.res.filter(c => c.ok).length / rep.res.length);
    return rep;
  }
}

/* ---------- state ---------- */
const $ = s => document.querySelector(s);
const vid = $("#vid"), cv = $("#cv"), ctx = cv.getContext("2d"), gcv = $("#graph"), gctx = gcv.getContext("2d");
let ex = EX[0], landmarker = null, loadedModel = null, stream = null, facing = "user", source = "cam";
let running = false, tracker, reps = [], partials = 0, hist = [], smooth = null, side = "R", sideScore = { L: 0, R: 0 };
let lastVT = -1, lastV = null, lastT = 0, speed = 0, voice = true, wake = null, W = 0, H = 0;
const store = { get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } }, set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} } };
voice = store.get("fc-voice", true);

/* ---------- home ---------- */
const exPick = store.get("fc-ex", "curl");
$("#exList").innerHTML = EX.map(e => `<label><input type="radio" name="ex" value="${e.id}" ${e.id === exPick ? "checked" : ""}><span><b>${e.name}</b><small>${e.view}</small></span></label>`).join("");
const pickEx = () => { ex = EX.find(e => e.id === document.querySelector("input[name=ex]:checked").value) || EX[0]; store.set("fc-ex", ex.id); renderTips(); };
const renderTips = () => {
  $("#tips").innerHTML = [ex.hint, "Prop the phone about 2–3 m away at hip height, held steady.", "Hold the start position for a moment; counting begins once you're still.", "Good light helps. Wear clothes that contrast with the background."].map(t => `<li>${t}</li>`).join("");
};
$("#exList").addEventListener("change", pickEx); pickEx();
for (const k of ["cam", "model"]) {
  const saved = store.get("fc-" + k, null);
  const el = saved && document.querySelector(`input[name=${k}][value=${saved}]`);
  if (el) el.checked = true;
  document.querySelectorAll(`input[name=${k}]`).forEach(i => i.addEventListener("change", () => store.set("fc-" + k, i.value)));
}
const renderHist = () => {
  const h = store.get("fc-hist", []);
  $("#histWrap").hidden = !h.length;
  $("#hist").innerHTML = h.slice(0, 8).map(s => `<div class="hrow"><div><b>${esc(s.name)}</b> <span>${esc(s.when)}</span></div><div><b>${s.reps}</b> reps <span>·</span> <b class="${cls(s.avg)}">${s.avg}</b></div></div>`).join("");
};
const esc = t => String(t).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const cls = s => s >= 85 ? "g" : s >= 60 ? "a" : "r";
renderHist();

/* ---------- model loading (cached for offline use) ---------- */
async function fetchModel(m) {
  const url = MODEL(m);
  let cache = null;
  try { cache = await caches.open("fc-models"); const hit = await cache.match(url); if (hit) return new Uint8Array(await hit.arrayBuffer()); } catch {}
  const res = await fetch(url); if (!res.ok) throw new Error("Model download failed");
  const total = +res.headers.get("content-length") || 0, rd = res.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; progress(got, total); }
  const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  try { await cache?.put(url, new Response(buf)); } catch {}
  return buf;
}
function progress(got, total) {
  const mb = (got / 1048576).toFixed(1);
  $("#loadTxt").textContent = total ? `Downloading pose model… ${mb} of ${(total / 1048576).toFixed(1)} MB` : `Downloading pose model… ${mb} MB`;
  $("#loadBar").style.width = total ? (100 * got / total) + "%" : "50%";
}
async function ensureModel() {
  const m = document.querySelector("input[name=model]:checked").value;
  if (landmarker && loadedModel === m) return;
  $("#load").hidden = false; $("#loadTxt").textContent = "Loading pose model…"; $("#loadTxt").classList.remove("err");
  const [files, buf] = await Promise.all([FilesetResolver.forVisionTasks(WASM), fetchModel(m)]);
  $("#loadTxt").textContent = "Starting tracker…"; $("#loadBar").style.width = "100%";
  landmarker?.close();
  const opts = d => ({ baseOptions: { modelAssetBuffer: buf, delegate: d }, runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  try { landmarker = await PoseLandmarker.createFromOptions(files, opts("GPU")); }
  catch { landmarker = await PoseLandmarker.createFromOptions(files, opts("CPU")); }
  loadedModel = m; $("#load").hidden = true;
}
const CONN = PoseLandmarker.POSE_CONNECTIONS.filter(c => c.start >= 11 && c.end >= 11);

/* ---------- start / stop ---------- */
$("#go").addEventListener("click", () => start("cam"));
$("#file").addEventListener("change", e => { const f = e.target.files[0]; e.target.value = ""; if (f) start("file", f); });
async function start(src, file) {
  unlockSpeech();
  try {
    await ensureModel();
    source = src; facing = document.querySelector("input[name=cam]:checked").value;
    showWork();
    if (src === "cam") await openCam(); else await openFile(file);
    try { wake = await navigator.wakeLock?.request("screen"); } catch {}
    running = true; requestAnimationFrame(loop);
  } catch (err) {
    stopMedia(); $("#work").hidden = true; $("#home").hidden = false;
    $("#load").hidden = false; $("#loadTxt").classList.add("err");
    $("#loadTxt").textContent = err?.name === "NotAllowedError" ? "Camera access was blocked. Allow it in Settings › Safari › Camera, then try again." : "Couldn't start: " + (err?.message || err);
  }
}
function showWork() {
  $("#home").hidden = true; $("#work").hidden = false; $("#sum").hidden = true;
  $("#exName").textContent = ex.name; $("#side").textContent = "Finding you…";
  $("#gTitle").textContent = `${ex.label} angle, last 8 seconds`;
  $("#flip").hidden = source !== "cam";
  $("#voice").classList.toggle("off", !voice);
  tracker = new Tracker(ex); reps = []; partials = 0; hist = []; smooth = null; lastV = null; speed = 0; sideScore = { L: 0, R: 0 };
  $("#repN").textContent = "0"; $("#scoreN").textContent = "–"; $("#scoreN").className = "num"; $("#tip").hidden = true;
  $("#tiles").innerHTML = [...ex.live.map(l => l[0]), "Speed"].map((l, i) => `<div class="tile"><small>${l}</small><div class="num" id="t${i}">–</div></div>`).join("");
  $("#checks").innerHTML = ex.checks.map(c => `<li><i></i>${c[0]}</li>`).join(""); $("#ckTitle").textContent = "Rep checks";
  $("#chips").innerHTML = ""; msg("Starting camera…");
}
async function openCam() {
  stopMedia();
  stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
  vid.removeAttribute("src"); vid.srcObject = stream; vid.classList.toggle("mirror", facing === "user");
  await vid.play(); msg(null);
}
async function openFile(f) {
  stopMedia();
  vid.srcObject = null; vid.src = URL.createObjectURL(f); vid.classList.remove("mirror"); vid.loop = false;
  vid.onended = () => endSet();
  await vid.play(); msg(null);
}
function stopMedia() {
  stream?.getTracks().forEach(t => t.stop()); stream = null;
  if (vid.src) { URL.revokeObjectURL(vid.src); vid.removeAttribute("src"); }
  vid.onended = null; vid.srcObject = null;
}
$("#flip").addEventListener("click", async () => { facing = facing === "user" ? "environment" : "user"; try { await openCam(); smooth = null; } catch (e) { msg("Couldn't switch camera"); } });
$("#voice").addEventListener("click", () => { voice = !voice; store.set("fc-voice", voice); $("#voice").classList.toggle("off", !voice); if (voice) say("Voice on"); else speechSynthesis?.cancel(); });
$("#end").addEventListener("click", () => endSet());
$("#done").addEventListener("click", () => { $("#sum").hidden = true; $("#work").hidden = true; $("#home").hidden = false; renderHist(); });
$("#again").addEventListener("click", () => { $("#sum").hidden = true; if (source === "cam") start("cam"); else { $("#work").hidden = true; $("#home").hidden = false; $("#file").click(); } });

function endSet() {
  if (!running) return;
  running = false; stopMedia(); try { wake?.release(); } catch {} wake = null;
  if (tracker?.pend) addRep(tracker.finish());
  if (!reps.length) { $("#work").hidden = true; $("#home").hidden = false; return; }
  const avg = Math.round(reps.reduce((a, r) => a + r.score, 0) / reps.length);
  const d = new Date(), when = d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + ", " + d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  const h = store.get("fc-hist", []); h.unshift({ name: ex.name, reps: reps.length, avg, when }); store.set("fc-hist", h.slice(0, 50));
  const tempo = (reps.reduce((a, r) => a + r.tTo + r.tBack, 0) / reps.length).toFixed(1);
  $("#sumTitle").textContent = `${ex.name}: set complete`;
  $("#sumBig").innerHTML = `<div><small>Reps</small><div class="num">${reps.length}</div></div><div><small>Avg score</small><div class="num ${cls(avg)}">${avg}</div></div><div><small>Sec / rep</small><div class="num">${tempo}</div></div>`;
  $("#sumBars").innerHTML = ex.checks.map((c, i) => {
    const p = Math.round(100 * reps.filter(r => r.res[i].ok).length / reps.length);
    return `<div><span><span>${c[0]}</span><b class="${cls(p)}">${p}%</b></span><i><b style="width:${p}%;background:var(--${p >= 85 ? "lime" : p >= 60 ? "amber" : "red"})"></b></i></div>`;
  }).join("") + (partials ? `<div><span><span>Half reps not counted</span><b class="r">${partials}</b></span></div>` : "");
  $("#sum").hidden = false;
  const worst = ex.checks.map((c, i) => [c[2], reps.filter(r => !r.res[i].ok).length]).sort((a, b) => b[1] - a[1])[0];
  say(`Set done. ${reps.length} reps, average score ${avg}.` + (worst[1] ? ` Next set: ${worst[0]}.` : " Great form."));
}

/* ---------- main loop ---------- */
function msg(t) { const m = $("#msg"); m.hidden = !t; if (t) m.textContent = t; }
function loop() {
  if (!running) return;
  requestAnimationFrame(loop);
  if (vid.readyState < 2 || vid.currentTime === lastVT) return;
  lastVT = vid.currentTime;
  if (W !== vid.videoWidth || H !== vid.videoHeight) { W = cv.width = vid.videoWidth; H = cv.height = vid.videoHeight; }
  if (!W) return;
  const t = source === "file" ? vid.currentTime * 1000 : performance.now();
  let res; try { res = landmarker.detectForVideo(vid, performance.now()); } catch { return; }
  frame(res.landmarks?.[0], t);
}
function frame(raw, t) {
  ctx.clearRect(0, 0, W, H);
  if (!raw) { msg(`Step into view: ${ex.hint}`); tracker.state = "wait"; tracker.since = null; tracker.rep = null; smooth = null; return; }
  // light smoothing to stop the skeleton jittering
  const a = 0.55;
  smooth = raw.map((p, i) => smooth ? { x: smooth[i].x + a * (p.x - smooth[i].x), y: smooth[i].y + a * (p.y - smooth[i].y), visibility: p.visibility ?? 1 } : { x: p.x, y: p.y, visibility: p.visibility ?? 1 });
  const pt = i => ({ x: smooth[i].x * W, y: smooth[i].y * H, v: smooth[i].visibility });
  const J = { L: {}, R: {} };
  for (const k in SIDES.L) { J.L[k] = pt(SIDES.L[k]); J.R[k] = pt(SIDES.R[k]); }
  // pick the side facing the camera (with hysteresis)
  for (const sd of ["L", "R"]) sideScore[sd] += 0.2 * (ex.need.reduce((s, k) => s + J[sd][k].v, 0) - sideScore[sd]);
  if (!ex.both && sideScore[side === "L" ? "R" : "L"] > sideScore[side] + 0.4) { side = side === "L" ? "R" : "L"; tracker.reset(); }
  const s = J[side];
  const vis = (ex.both ? [J.L, J.R] : [s]).every(c => ex.need.every(k => c[k].v > 0.5));
  drawPose(smooth, J, s, vis);
  $("#side").textContent = ex.both ? "Tracking both arms" : `Tracking your ${side === "L" ? "left" : "right"} side`;
  if (!vis) { msg(ex.hint); tracker.state = "wait"; tracker.since = null; tracker.rep = null; return; }
  msg(null);
  const v = ex.value(s, J);
  if (lastV != null && t > lastT) speed += 0.3 * (Math.abs(v - lastV) / ((t - lastT) / 1000) - speed);
  lastV = v; lastT = t;
  ex.live.forEach((l, i) => { $("#t" + i).textContent = Math.round(l[1](s, J)) + "°"; });
  $("#t" + ex.live.length).textContent = Math.round(speed) + "°/s";
  hist.push({ t, v }); while (hist.length && t - hist[0].t > 8000) hist.shift();
  const out = tracker.push({ t, v, ...ex.track(s, J) });
  if (out?.partial) { partials++; showTip("Half rep, not counted. Use the full range", false); say("Full range"); }
  else if (out) addRep(out);
  drawGraph();
}
function addRep(r) {
  r.t = lastT; reps.push(r);
  const n = $("#repN"); n.textContent = reps.length; n.classList.remove("pop"); void n.offsetWidth; n.classList.add("pop");
  const sc = $("#scoreN"); sc.textContent = r.score; sc.className = "num " + cls(r.score);
  const miss = r.res.find(c => !c.ok);
  showTip(miss ? miss.tip : "Perfect rep", !miss);
  say(miss ? `${reps.length}. ${miss.tip}` : `${reps.length}`);
  $("#ckTitle").textContent = `Rep ${reps.length} checks · up ${r.tTo.toFixed(1)} s, down ${r.tBack.toFixed(1)} s`;
  $("#checks").innerHTML = r.res.map(c => `<li class="${c.ok ? "ok" : "no"}"><i>${c.ok ? "✓" : "✕"}</i>${c.name}</li>`).join("");
  $("#chips").insertAdjacentHTML("afterbegin", `<span class="chip">#${reps.length}<b class="${cls(r.score)}">${r.score}</b></span>`);
}
let tipTimer;
function showTip(text, good) { const p = $("#tip"); p.textContent = text; p.className = "pill " + (good ? "good" : "bad"); p.hidden = false; clearTimeout(tipTimer); tipTimer = setTimeout(() => p.hidden = true, 2600); }

/* ---------- drawing ---------- */
function drawPose(lm, J, s, vis) {
  const mir = vid.classList.contains("mirror"), X = x => mir ? W - x : x, lw = Math.max(2, W / 280);
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.lineWidth = lw;
  for (const c of CONN) {
    const p = lm[c.start], q = lm[c.end]; if (p.visibility < 0.4 || q.visibility < 0.4) continue;
    ctx.beginPath(); ctx.moveTo(X(p.x * W), p.y * H); ctx.lineTo(X(q.x * W), q.y * H); ctx.stroke();
  }
  if (!vis) return;
  if (ex.guide) { const g = s[ex.guide]; ctx.save(); ctx.setLineDash([lw * 3, lw * 3]); ctx.strokeStyle = "rgba(200,255,61,.6)"; ctx.lineWidth = lw * 0.8; ctx.beginPath(); ctx.moveTo(X(g.x), g.y - H * 0.08); ctx.lineTo(X(g.x), g.y + H * 0.35); ctx.stroke(); ctx.restore(); }
  for (const c of ex.both ? [J.L, J.R] : [s]) {
    const [p, q, r] = ex.chain.map(k => ({ x: X(c[k].x), y: c[k].y }));
    ctx.strokeStyle = "#c8ff3d"; ctx.lineWidth = lw * 2.4;
    ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.lineTo(r.x, r.y); ctx.stroke();
    const a1 = Math.atan2(p.y - q.y, p.x - q.x); let d = Math.atan2(r.y - q.y, r.x - q.x) - a1;
    if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI;
    const rad = Math.min(dist(p, q), dist(q, r)) * 0.35;
    ctx.fillStyle = "rgba(200,255,61,.25)"; ctx.beginPath(); ctx.moveTo(q.x, q.y); ctx.arc(q.x, q.y, rad, a1, a1 + d, d < 0); ctx.closePath(); ctx.fill();
    for (const o of [p, q, r]) { ctx.fillStyle = "#0e100d"; ctx.beginPath(); ctx.arc(o.x, o.y, lw * 2.6, 0, 7); ctx.fill(); ctx.fillStyle = "#c8ff3d"; ctx.beginPath(); ctx.arc(o.x, o.y, lw * 1.6, 0, 7); ctx.fill(); }
    const bis = a1 + d / 2 + Math.PI, fs = Math.round(W / 18);
    const txt = Math.round(ang(c[ex.chain[0]], c[ex.chain[1]], c[ex.chain[2]])) + "°";
    ctx.font = `700 ${fs}px "Barlow Condensed", sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const tx = q.x + Math.cos(bis) * fs * 1.3, ty = q.y + Math.sin(bis) * fs * 1.3;
    ctx.lineWidth = lw * 2; ctx.strokeStyle = "rgba(0,0,0,.7)"; ctx.strokeText(txt, tx, ty); ctx.fillStyle = "#fff"; ctx.fillText(txt, tx, ty);
  }
}
function drawGraph() {
  const dpr = devicePixelRatio || 1, w = gcv.clientWidth, h = gcv.clientHeight;
  if (gcv.width !== w * dpr) { gcv.width = w * dpr; gcv.height = h * dpr; }
  const g = gctx; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const now = hist.at(-1)?.t ?? 0, x = t => w - (now - t) / 8000 * w, y = v => h - 6 - (v / 180) * (h - 12);
  g.font = "13px Barlow, sans-serif"; g.textBaseline = "bottom";
  for (const [v, lab] of [[ex.rest, `start ${ex.rest}°`], [ex.peak, `rep counts past ${ex.peak}°`]]) {
    g.strokeStyle = "#3a4234"; g.setLineDash([4, 4]); g.lineWidth = 1; g.beginPath(); g.moveTo(0, y(v)); g.lineTo(w, y(v)); g.stroke();
    g.setLineDash([]); g.fillStyle = "#9aa392"; g.fillText(lab, 4, y(v) - 2);
  }
  g.strokeStyle = "#c8ff3d"; g.lineWidth = 2.5; g.lineJoin = "round"; g.beginPath();
  hist.forEach((p, i) => i ? g.lineTo(x(p.t), y(p.v)) : g.moveTo(x(p.t), y(p.v))); g.stroke();
  for (const r of reps) { if (now - r.t > 8000) continue; g.fillStyle = r.score >= 85 ? "#c8ff3d" : r.score >= 60 ? "#ffc23d" : "#ff5a4e"; g.beginPath(); g.arc(x(r.t), 8, 4, 0, 7); g.fill(); }
}

/* ---------- voice ---------- */
function unlockSpeech() { try { if (voice) { const u = new SpeechSynthesisUtterance(" "); u.volume = 0; speechSynthesis.speak(u); } } catch {} }
function say(t) { if (!voice || !("speechSynthesis" in window)) return; try { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(t); u.rate = 1.05; speechSynthesis.speak(u); } catch {} }

document.addEventListener("visibilitychange", () => { if (document.hidden && running && source === "cam") endSet(); });
