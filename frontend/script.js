/* DermaAI v2 frontend. Plain JavaScript, no build step.
 *
 * The backend is chosen automatically: the local one (http://127.0.0.1:8000) when the page is
 * opened from this computer, the Render one everywhere else.
 * The tool card shows one state at a time through its data-state attribute:
 *   idle -> preview -> loading -> result | retake | error
 */
"use strict";

// Locally one server (python backend/app.py, port 5500) serves both this page and the API.
const SAME_SERVER = location.protocol.startsWith("http") && ["localhost", "127.0.0.1"].includes(location.hostname);
const LOCAL = SAME_SERVER || location.protocol === "file:";
const API = SAME_SERVER ? "" : LOCAL ? "http://127.0.0.1:5500" : "https://dermaai-0h90.onrender.com";
const TIMEOUT_MS = 100000;   // Render's free tier can take about a minute to wake up
const WAKE_NOTE_MS = 7000;
const MAX_SIDE = 1280;       // photos are shrunk before upload; the model uses 240 px anyway

// Short, careful descriptions. Order matches ml/classes.py.
const CONDITIONS = {
  "Acne": {
    about: "Blocked hair follicles that cause spots, blackheads or deeper lumps, mostly on the face, chest and back.",
    advice: "Often helped by pharmacy or prescribed treatments. See a doctor if it is severe, leaves scars or affects how you feel."
  },
  "Eczema / Dermatitis": {
    about: "Dry, itchy, inflamed skin. It can run in families or be set off by soaps, metals, plants and other irritants.",
    advice: "Moisturise often and avoid what triggers it. See a doctor if it spreads, weeps, looks infected or does not improve."
  },
  "Psoriasis": {
    about: "A long-term condition with thick, red or darker patches and silvery scale, often on elbows, knees and the scalp.",
    advice: "It is not contagious and there are good treatments. A doctor can confirm it and suggest what to use."
  },
  "Ringworm": {
    about: "A common fungal infection (not a worm) that makes a ring-shaped, scaly, itchy patch with a clearer centre.",
    advice: "Usually cleared with antifungal cream from a pharmacy. See a doctor if it spreads, is on the scalp or does not clear in two weeks."
  },
  "Nail Fungus": {
    about: "A fungal infection that makes nails thick, yellow or white, and crumbly at the edges.",
    advice: "It is slow to clear. A pharmacist or doctor can advise on treatment, especially if you have diabetes."
  },
  "Scabies": {
    about: "Tiny mites that burrow into the skin and cause intense itching, often worse at night, between fingers and on wrists.",
    advice: "Needs treatment from a pharmacist or doctor, for you and the people you live with at the same time."
  },
  "Warts": {
    about: "Small, rough growths caused by a common virus (HPV), often on hands and feet.",
    advice: "Many go away on their own. See a doctor if they are painful, spreading, bleeding, or on the face or genitals."
  },
  "Hives": {
    about: "Raised, itchy welts that come and go within hours, often an allergic reaction to food, medicine or other triggers.",
    advice: "Antihistamines often help. Get urgent help at once if the lips, tongue or throat swell or breathing is difficult."
  },
  "Herpes (cold sore / shingles)": {
    about: "Blisters from herpes viruses: cold sores around the mouth, or shingles, a painful band of blisters on one side of the body.",
    advice: "For shingles, see a doctor within a few days, and urgently if it is near the eye. Antiviral medicine works best early."
  },
  "Mole": {
    about: "A common, usually harmless spot of pigment cells. Most adults have between 10 and 40.",
    advice: "Watch for changes in size, shape or colour, or bleeding and itching, and show a doctor any mole that changes."
  },
  "Benign Keratosis": {
    about: "Harmless growths, such as seborrhoeic keratosis, that look waxy or ‘stuck on’ and become common with age.",
    advice: "They are not cancer, but they can look like it. Have a new or changing spot checked by a doctor."
  },
  "Actinic Keratosis": {
    about: "Rough, scaly patches caused by years of sun. A small share can slowly turn into skin cancer.",
    advice: "See a doctor to have it checked. It is easy to treat, and sun protection helps prevent more.",
    doctor: true
  },
  "Possible Skin Cancer": {
    about: "Melanoma, basal cell and squamous cell carcinoma, grouped together because the next step is the same.",
    advice: "Please see a doctor or dermatologist soon. Most skin cancers can be treated well when found early. This app cannot diagnose cancer.",
    doctor: true
  }
};

const RETAKE_TITLES = {
  "too dark": "This photo is too dark",
  "too bright": "This photo is too bright",
  "blurry": "This photo is too blurry",
  "does not look like a skin photo": "This doesn’t look like a skin photo"
};

// ---------- elements ----------
const $ = (id) => document.getElementById(id);
const tool = $("tool");
const fileInput = $("file-input");
const cameraInput = $("camera-input");
const dropzone = $("dropzone");
const previewImg = $("preview-img");
const steps = [...$("steps").children];
const live = $("live");

let photo = null;       // the File the user chose
let photoUrl = null;    // object URL of that file, for previews
let busy = false;
let timers = [];

// ---------- motion: GSAP + Lenis, kept quiet (Clean mood) ----------
const motion = (() => {
  const api = { lenis: null, enterPane() {} };
  const root = document.documentElement;
  const g = window.gsap;
  window.__motion = true;
  if (!g || !root.classList.contains("motion")) {
    root.classList.remove("motion");           // no GSAP or reduced motion: everything just shows
    return api;
  }
  try {
    let settle = "power3.out";
    if (window.CustomEase) {
      g.registerPlugin(CustomEase);
      CustomEase.create("settle", ".2,.8,.2,1");
      CustomEase.create("spring", ".3,1.35,.4,1");
      settle = "settle";
    }
    if (window.Lenis) {
      const lenis = new Lenis({ lerp: 0.1 });
      g.ticker.add((t) => lenis.raf(t * 1000));
      g.ticker.lagSmoothing(0);
      api.lenis = lenis;
    }
    const lift = { autoAlpha: 0, y: 18 };
    const tl = g.timeline({ defaults: { ease: settle, duration: 0.8 } });

    // Headline: words rise from under their own line.
    const head = document.querySelector("[data-split]");
    if (head && window.SplitText) {
      g.registerPlugin(SplitText);
      const split = new SplitText(head, { type: "words", mask: "words" });
      g.set(head, { visibility: "visible" });
      tl.from(split.words, { yPercent: 110, stagger: 0.035, duration: 0.9 }, 0);
    } else if (head) {
      tl.fromTo(head, lift, { autoAlpha: 1, y: 0 }, 0);
    }
    tl.fromTo(".hero [data-enter]", lift, { autoAlpha: 1, y: 0, stagger: 0.1 }, 0.15);

    // Later sections fade and lift in once, when they come into view.
    const io = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (!e.isIntersecting) return;
      io.unobserve(e.target);
      if (e.target.dataset.stagger !== undefined) {
        g.set(e.target, { visibility: "visible" });
        g.fromTo(e.target.children, lift, { autoAlpha: 1, y: 0, duration: 0.8, ease: settle, stagger: 0.06 });
      } else {
        g.fromTo(e.target, lift, { autoAlpha: 1, y: 0, duration: 0.8, ease: settle });
      }
    }), { rootMargin: "0px 0px -8% 0px" });
    document.querySelectorAll("main > section:not(.hero) [data-enter]").forEach((el) => io.observe(el));

    api.enterPane = (pane) => {
      if (pane) g.fromTo(pane, lift, { autoAlpha: 1, y: 0, duration: 0.8, ease: settle, clearProps: "transform" });
    };
  } catch (err) {
    console.warn("Motion off:", err);
    root.classList.remove("motion");
    g.set("[data-enter], [data-split]", { clearProps: "all" });
  }
  return api;
})();

// ---------- state ----------
const hero = document.querySelector(".hero");

function setState(state) {
  const changed = tool.dataset.state !== state && !(state === "loading" && tool.dataset.state === "preview");
  tool.dataset.state = state;
  hero.classList.toggle("focus", ["result", "retake", "error"].includes(state));
  $("bar-label").textContent = BAR_LABELS[state] || "photo check";
  if (changed) motion.enterPane(tool.querySelector(`.pane-${state === "loading" ? "preview" : state}`));
}

const BAR_LABELS = { idle: "photo check", preview: "ready", loading: "checking…", result: "result", retake: "retake", error: "error" };

function scrollToTool(block = "nearest") {
  if (motion.lenis) motion.lenis.scrollTo(tool, { offset: -100, duration: 1 });
  else tool.scrollIntoView({ behavior: "smooth", block });
}

function announce(text) {
  live.textContent = "";
  requestAnimationFrame(() => { live.textContent = text; });
}

function reset() {
  busy = false;
  clearTimers();
  photo = null;
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = null;
  fileInput.value = "";
  cameraInput.value = "";
  delete tool.dataset.status;
  setState("idle");
}

// ---------- choosing a photo ----------
function choose(file) {
  if (!file) return;
  if (!file.type.startsWith("image/") && file.type !== "") {
    return showError("That isn’t a photo", "Please choose a JPG or PNG photo of the skin area.", false);
  }
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photo = file;
  photoUrl = URL.createObjectURL(file);
  previewImg.src = photoUrl;
  setState("preview");
  $("analyse-btn").focus({ preventScroll: true });
  scrollToTool();
}

previewImg.addEventListener("error", () => {
  if (tool.dataset.state === "preview" && photo) {
    showError("This photo can’t be opened", "Your browser can’t read this file. Please try a JPG or PNG photo.", false);
  }
});

fileInput.addEventListener("change", () => choose(fileInput.files[0]));
cameraInput.addEventListener("change", () => choose(cameraInput.files[0]));

["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (e) => {
  e.preventDefault();
  dropzone.classList.add("dragging");
}));
["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragging");
}));
dropzone.addEventListener("drop", (e) => choose(e.dataTransfer.files[0]));
// The whole box opens the file picker, not only the button.
dropzone.addEventListener("click", (e) => { if (!e.target.closest("label, button")) fileInput.click(); });
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => {
  e.preventDefault();
  if (tool.dataset.state === "idle") choose(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item && !busy) choose(item.getAsFile());
});

$("change-btn").addEventListener("click", () => { reset(); fileInput.click(); });
document.querySelectorAll(".restart").forEach((b) => b.addEventListener("click", () => {
  reset();
  tool.focus({ preventScroll: true });
  scrollToTool();
}));

// Phones and tablets get a "Take a photo" button that opens the camera directly.
if (window.matchMedia("(pointer: coarse)").matches) {
  document.body.classList.add("has-camera");
  document.querySelector(".drop-sub").textContent = "Take one now, or choose one from your gallery.";
}

// ---------- upload ----------
/** Shrink big phone photos before upload (faster, and well under the 10 MB limit). */
async function prepare(file) {
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    if (scale === 1 && file.size < 3e6) { bitmap.close(); return file; }
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    const blob = await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.92));
    return blob ? new File([blob], "photo.jpg", { type: "image/jpeg" }) : file;
  } catch {
    return file;   // let the server decide
  }
}

function clearTimers() {
  timers.forEach(clearTimeout);
  timers = [];
}

function runSteps() {
  steps.forEach((s) => s.classList.remove("active", "done"));
  $("wake-note").hidden = true;
  steps[0].classList.add("active");
  // The server does all four steps in about a second; this only shows what it is doing.
  [700, 1400, 2100].forEach((ms, i) => timers.push(setTimeout(() => {
    steps[i].classList.replace("active", "done");
    steps[i + 1].classList.add("active");
  }, ms)));
  timers.push(setTimeout(() => { $("wake-note").hidden = false; }, WAKE_NOTE_MS));
}

function finishSteps() {
  clearTimers();
  steps.forEach((s) => { s.classList.remove("active"); s.classList.add("done"); });
  return new Promise((done) => setTimeout(done, 350));
}

async function analyse() {
  if (!photo || busy) return;
  busy = true;
  setState("loading");
  announce("Checking your photo");
  runSteps();

  const controller = new AbortController();
  const stop = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const body = new FormData();
    body.append("file", await prepare(photo));
    let response;
    try {
      response = await fetch(`${API}/predict`, { method: "POST", body, signal: controller.signal });
    } catch (err) {
      if (err.name === "AbortError") throw err;
      throw new FriendlyError("Can’t reach the server",
        LOCAL ? "Is the server running? In the DermaAI folder run: python backend/app.py"
              : "Please check your internet connection and try again.", true);
    }
    let data = null;
    try { data = await response.json(); } catch { /* not JSON */ }

    if (!response.ok) {
      const detail = data && typeof data.detail === "string" ? data.detail : "";
      if (response.status === 400 || response.status === 413) {
        throw new FriendlyError("This photo can’t be checked", detail || "Please try a JPG or PNG photo.", false);
      }
      if (response.status === 503) {
        throw new FriendlyError("The AI is still starting", "Please try again in a few seconds.", true);
      }
      throw new FriendlyError("The server had a problem", "Please try again in a moment.", true);
    }
    if (data && !data.status && data.disease) data = fromV1(data);
    if (!data || !data.status) {
      throw new FriendlyError("Unexpected answer", "The server sent an answer this page doesn’t understand.", true);
    }
    await finishSteps();
    if (data.status === "retake") showRetake(data);
    else showResult(data);
  } catch (err) {
    if (err instanceof FriendlyError) showError(err.title, err.message, err.retry);
    else if (err.name === "AbortError") showError("The server took too long", "It may be very busy or still waking up. Please try again.", true);
    else {
      console.error(err);
      showError("Something went wrong on this page", "Please try again. If it keeps happening, reload the page.", true);
    }
  } finally {
    clearTimeout(stop);
    clearTimers();
    busy = false;
  }
}

/** The v1 server (still live while Render deploys v2) answers without status, top3 or heatmap. */
function fromV1(data) {
  const alts = (data.alternatives || []).map((a) => ({
    disease: a.disease, probability: parseFloat(a.probability) / 100 || 0
  }));
  return {
    ...data,
    status: data.confidence < 0.55 ? "uncertain" : "ok",
    top3: [{ disease: data.disease, probability: data.confidence }, ...alts],
    cancer_warning: /melanoma|carcinoma/i.test(data.disease),
    heatmap: null
  };
}

class FriendlyError extends Error {
  constructor(title, message, retry) {
    super(message);
    this.title = title;
    this.retry = retry;
  }
}

$("analyse-btn").addEventListener("click", analyse);
$("retry-btn").addEventListener("click", analyse);

// ---------- results ----------
const pct = (p) => `${Math.round(p * 100)}%`;

function matchItem(name, probability) {
  const li = document.createElement("li");
  const label = document.createElement("span");
  label.className = "name";
  label.textContent = name;
  const value = document.createElement("span");
  value.className = "pct";
  value.textContent = pct(probability);
  li.append(label, value);
  return li;
}

function setView(view) {
  document.querySelectorAll(".segmented button").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.view === view));
  });
  const img = $("result-img");
  const heat = view === "heatmap";
  img.src = heat ? tool.dataset.heatmap : photoUrl;
  img.alt = heat ? "Your photo with a heatmap: warmer colours mark the areas that influenced the answer most"
                 : "The photo you checked";
  $("heat-legend").hidden = !heat;
  document.querySelector(".segmented").classList.toggle("second", heat);
}

document.querySelectorAll(".segmented button").forEach((b) => {
  b.addEventListener("click", () => setView(b.dataset.view));
});

function showResult(data) {
  const uncertain = data.status === "uncertain";
  const top3 = Array.isArray(data.top3) ? data.top3 : [];
  tool.dataset.status = data.status;

  $("cancer-warning").hidden = !data.cancer_warning;
  $("result-eyebrow").textContent = uncertain ? "No clear answer" : "Most likely";
  $("result-name").textContent = uncertain ? "The AI is not sure" : data.disease;

  $("confidence").hidden = uncertain;
  $("confidence-fill").style.width = "0";
  if (!uncertain) {
    $("confidence-label").textContent = data.confidence >= 0.7 ? "Fairly sure" : "Somewhat sure";
    $("confidence-value").textContent = pct(data.confidence);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      $("confidence-fill").style.width = pct(data.confidence);
    }));
  }
  $("uncertain-note").hidden = !uncertain;

  const info = CONDITIONS[data.disease];
  $("about").hidden = uncertain || !info;
  if (info) {
    $("about-text").textContent = info.about;
    $("advice-text").textContent = info.advice;
  }

  const others = uncertain ? top3 : top3.slice(1).filter((t) => t.probability >= 0.02);
  $("others-title").textContent = uncertain ? "Closest matches" : "Other possibilities";
  const list = $("others");
  list.replaceChildren(...others.map((t) => matchItem(t.disease, t.probability)));
  if (!others.length) {
    const li = document.createElement("li");
    li.className = "none";
    li.textContent = "No other close matches.";
    list.append(li);
  }

  tool.dataset.heatmap = data.heatmap || "";
  document.querySelector('.segmented [data-view="heatmap"]').disabled = !data.heatmap;
  setView("photo");

  setState("result");
  tool.focus({ preventScroll: true });
  scrollToTool("start");
  announce(uncertain
    ? `The AI is not sure. Closest matches: ${top3.map((t) => t.disease).join(", ")}.`
    : `Most likely ${data.disease}, ${pct(data.confidence)} confidence.` +
      (data.cancer_warning ? " Please show this spot to a doctor." : ""));
}

function showRetake(data) {
  delete tool.dataset.status;
  $("retake-img").src = photoUrl;
  $("retake-title").textContent = RETAKE_TITLES[data.reason] || "Please take another photo";
  $("retake-msg").textContent = data.message || "This photo can’t be checked reliably.";
  setState("retake");
  tool.focus({ preventScroll: true });
  scrollToTool("start");
  announce(`${$("retake-title").textContent}. ${$("retake-msg").textContent}`);
}

function showError(title, message, canRetry) {
  delete tool.dataset.status;
  $("error-title").textContent = title;
  $("error-msg").textContent = message;
  $("retry-btn").hidden = !canRetry || !photo;
  setState("error");
  announce(`${title}. ${message}`);
}

// ---------- page ----------
function renderConditions() {
  const grid = $("condition-grid");
  for (const [name, info] of Object.entries(CONDITIONS)) {
    const li = document.createElement("li");
    const h = document.createElement("h3");
    h.textContent = name;
    if (info.doctor) {
      const tag = document.createElement("span");
      tag.className = "see-doctor";
      tag.textContent = "see a doctor";
      h.append(" ", tag);
    }
    const p = document.createElement("p");
    p.textContent = info.about;
    li.append(h, p);
    grid.append(li);
  }
}


renderConditions();

// ---------- nav pill: the white indicator springs under the hovered or current link ----------
(() => {
  const nav = document.querySelector(".nav-pill");
  const links = [...nav.querySelectorAll("a")];
  const ind = nav.querySelector(".nav-ind");
  let current = 0;
  const go = (i) => {
    const a = links[i];
    ind.style.width = `${a.offsetWidth}px`;
    ind.style.transform = `translateX(${a.offsetLeft - 5}px)`;
    links.forEach((l, j) => l.classList.toggle("on", i === j));
  };
  links.forEach((a, i) => {
    a.addEventListener("mouseenter", () => go(i));
    a.addEventListener("focus", () => go(i));
    a.addEventListener("click", (e) => {
      current = i;
      go(i);
      if (motion.lenis) {
        e.preventDefault();
        const target = a.getAttribute("href");
        motion.lenis.scrollTo(target === "#top" ? 0 : target, { offset: -90 });
      }
    });
  });
  nav.addEventListener("mouseleave", () => go(current));
  new IntersectionObserver(([e]) => { current = e.isIntersecting ? 1 : 0; go(current); },
    { rootMargin: "-40% 0px -40% 0px" }).observe($("conditions"));
  addEventListener("resize", () => go(current));
  if (document.fonts) document.fonts.ready.then(() => go(current));
  go(0);
})();
// Wake the free server early, so it is ready by the time a photo is chosen.
fetch(`${API}/api`).catch(() => {});
