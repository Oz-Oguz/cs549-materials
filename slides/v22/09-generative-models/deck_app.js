const SLIDES = window.SLIDES_DATA || [];
const VIDEO_URL = "https://www.youtube.com/watch?v=qd6Ldsuu46I";
const DECK_BASE = ".";
let idx = 0;
let sub = 0;

const stage = document.getElementById('stage');
const sel = document.getElementById('slide-select');
const counter = document.getElementById('counter');
const notesBar = document.getElementById('notes-bar');
const gridOverlay = document.getElementById('grid-overlay');
const gridList = document.getElementById('grid-list');
const btnGrid = document.getElementById('btn-grid');
const btnNotes = document.getElementById('btn-notes');

const SVGS = {
  ae: '<svg viewBox="0 0 490 205" class="diag-svg"><defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 1L10 5L0 9z" fill="#334155"/></marker></defs><circle cx="95" cy="38" r="22" fill="#fff" stroke="#1e293b" stroke-width="2"/><text x="95" y="45" text-anchor="middle" font-size="20" font-style="italic">x</text><line x1="120" y1="38" x2="215" y2="38" stroke="#991b1b" stroke-width="2" marker-end="url(#arr)"/><circle cx="245" cy="38" r="22" fill="#fff" stroke="#1e293b" stroke-width="2"/><text x="245" y="45" text-anchor="middle" font-size="20" font-style="italic">z</text><line x1="270" y1="38" x2="365" y2="38" stroke="#991b1b" stroke-width="2" marker-end="url(#arr)"/><circle cx="395" cy="38" r="22" fill="#fff" stroke="#1e293b" stroke-width="2"/><text x="395" y="45" text-anchor="middle" font-size="20" font-style="italic">x\'</text><polygon points="45,92 160,115 160,165 45,188" fill="#fef3c7" stroke="#d97706" stroke-width="2"/><text x="102" y="146" text-anchor="middle" font-size="18" font-weight="600">Encoder</text><line x1="163" y1="140" x2="205" y2="140" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/><rect x="210" y="111" width="76" height="58" rx="6" fill="#ffedd5" stroke="#ea580c" stroke-width="2"/><text x="248" y="135" text-anchor="middle" font-size="16" font-style="italic">z</text><text x="248" y="157" text-anchor="middle" font-size="15" font-weight="600">Latent</text><line x1="289" y1="140" x2="331" y2="140" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/><polygon points="336,115 451,92 451,188 336,165" fill="#fef3c7" stroke="#d97706" stroke-width="2"/><text x="394" y="146" text-anchor="middle" font-size="18" font-weight="600">Decoder</text></svg>',
  vae: '<svg viewBox="0 0 840 150" class="diag-svg"><defs><marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 1L10 5L0 9z" fill="#334155"/></marker></defs><polygon points="20,16 165,40 165,110 20,134" fill="#fef3c7" stroke="#d97706" stroke-width="2"/><text x="90" y="70" text-anchor="middle" font-size="18" font-weight="700">Encoder</text><text x="90" y="94" text-anchor="middle" font-size="15" font-style="italic" fill="#475569">q<tspan baseline-shift="sub" font-size="11">φ</tspan><tspan baseline-shift="baseline">(z | x)</tspan></text><line x1="168" y1="60" x2="215" y2="40" stroke="#334155" stroke-width="2" marker-end="url(#arr2)"/><line x1="168" y1="90" x2="215" y2="110" stroke="#334155" stroke-width="2" marker-end="url(#arr2)"/><rect x="222" y="16" width="58" height="44" rx="6" fill="#fef9c3" stroke="#ca8a04" stroke-width="2"/><text x="251" y="45" text-anchor="middle" font-size="20" font-style="italic">μ</text><rect x="222" y="90" width="58" height="44" rx="6" fill="#fef9c3" stroke="#ca8a04" stroke-width="2"/><text x="251" y="119" text-anchor="middle" font-size="20" font-style="italic">σ²</text><line x1="283" y1="38" x2="336" y2="64" stroke="#334155" stroke-width="2" marker-end="url(#arr2)"/><line x1="283" y1="112" x2="336" y2="86" stroke="#334155" stroke-width="2" marker-end="url(#arr2)"/><rect x="342" y="52" width="114" height="46" rx="8" fill="#fde68a" stroke="#b45309" stroke-width="2"/><text x="399" y="81" text-anchor="middle" font-size="18" font-weight="700">Sample</text><line x1="459" y1="75" x2="506" y2="75" stroke="#334155" stroke-width="2" marker-end="url(#arr2)"/><rect x="512" y="43" width="90" height="64" rx="6" fill="#ffedd5" stroke="#ea580c" stroke-width="2"/><text x="557" y="69" text-anchor="middle" font-size="17" font-style="italic">z</text><text x="557" y="93" text-anchor="middle" font-size="15" font-weight="600">Latent</text><line x1="605" y1="75" x2="652" y2="75" stroke="#334155" stroke-width="2" marker-end="url(#arr2)"/><polygon points="658,40 805,16 805,134 658,110" fill="#fef3c7" stroke="#d97706" stroke-width="2"/><text x="736" y="70" text-anchor="middle" font-size="18" font-weight="700">Decoder</text><text x="736" y="94" text-anchor="middle" font-size="15" font-style="italic" fill="#475569">p<tspan baseline-shift="sub" font-size="11">θ</tspan><tspan baseline-shift="baseline">(x | z)</tspan></text></svg>'
};

function buildSlideHtml(s) {
  if (s.layout === 'title') {
    return '<div class="title-slide"><div class="kicker">CS 549</div>' +
      '<h1>' + s.title + '</h1><div class="subtitle">' + s.subtitle + '</div>' +
      '<div class="byline">' + s.byline + '</div></div>';
  }
  const p = [];
  if (s.bridge && !s.cards) p.push('<div class="bridge-q">' + s.bridge + '</div>');
  if (s.bullets) p.push('<ul class="clean-list">' + s.bullets.map(b => '<li>' + b + '</li>').join('') + '</ul>');
  if (s.numbered) p.push('<ol class="steps-list">' + s.numbered.map(b => '<li>' + b + '</li>').join('') + '</ol>');
  if (s.algorithm) {
    // Formal pseudocode: numbered lines, indentation for loop bodies, right-aligned ▷ comments.
    const a = s.algorithm;
    p.push('<div class="algo-box"><div class="algo-title">' + a.title + '</div>' +
      (a.require ? '<div class="algo-require"><strong>Require:</strong> ' + a.require + '</div>' : '') + '<ol class="algo-lines">' +
      a.lines.map(l => '<li><span class="algo-code" style="padding-left:' + (2.4 * (l.indent || 0)) + 'cqw">' + l.code + '</span>' +
        (l.comment ? '<span class="algo-comment">▷ ' + l.comment + '</span>' : '') + '</li>').join('') + '</ol></div>');
  }
  if (s.svg) p.push('<div class="svg-center">' + SVGS[s.svg] + '</div>');
  if (s.math_box) p.push('<div class="math-box">' + s.math_box + '</div>');
  if (s.caption_top) p.push('<div class="math-caption">' + s.caption_top + '</div>');
  if (s.figure) {
    const img = '<figure class="fig-box fig-' + (s.fig_size || 'med') + '"><img src="assets/' + s.figure + '" alt="' + s.sid + '"/></figure>';
    if (s.overlay_bullets) {
      p.push('<div class="overlay-stage">' + img + '<div class="floating-callout step-item" data-step="1"><ul>' +
        s.overlay_bullets.map(x => '<li>' + x + '</li>').join('') + '</ul></div></div>');
    } else {
      p.push(img);
    }
  }
  if (s.caption) p.push('<div class="math-caption">' + s.caption + '</div>');
  if (s.cards) {
    p.push('<div class="three-col">' + s.cards.map(c =>
      '<div class="col-card"><div class="col-head">' + c.head + '</div>' +
      (c.tag ? '<div class="col-tag">' + c.tag + '</div>' : '') +
      '<p>' + c.body + '</p></div>').join('') + '</div>');
  }
  if (s.bridge && s.cards) p.push('<div class="bridge-q">' + s.bridge + '</div>');
  if (s.callout) p.push('<div class="callout-box">' + (Array.isArray(s.callout)
    ? s.callout.map(x => '<div class="callout-line">' + x + '</div>').join('') : s.callout) + '</div>');
  if (s.pros && s.cons) {
    p.push('<div class="two-col"><div class="pro-box">' + s.pros.map(x => '<div>✓ ' + x + '</div>').join('') +
      '</div><div class="con-box">' + s.cons.map(x => '<div>✗ ' + x + '</div>').join('') + '</div></div>');
  }
  if (s.derivation) {
    const cls = s.compact ? 'deriv-stack compact' : 'deriv-stack';
    const rows = s.derivation.map(r => {
      const st = r.step || 0;
      const sc = st > 0 ? ' step-item' : '';
      const sa = st > 0 ? ' data-step="' + st + '"' : '';
      if (r.subhead) return '<div class="deriv-subhead' + sc + '"' + sa + '>' + r.subhead + '</div>';
      const hl = r.highlight ? ' highlight-row' : '';
      // Labelled rows follow the source layout: label on the left, formula, then a side result on the right.
      if (r.label !== undefined || r.right !== undefined) {
        return '<div class="deriv-row labeled' + hl + sc + '"' + sa + '><div class="deriv-label">' + (r.label || '') + '</div>' +
          '<div class="deriv-eq">' + r.eq + '</div><div class="deriv-right">' + (r.right || '') + '</div></div>';
      }
      return '<div class="deriv-row' + hl + sc + '"' + sa + '><div class="deriv-eq">' + r.eq + '</div><div class="deriv-note">' + (r.note || '') + '</div></div>';
    }).join('');
    // Optional per-slide row spacing (container-width units), for slides with room to spare.
    const gap = Number.isFinite(s.row_gap) ? ' style="gap:' + s.row_gap + 'cqw"' : '';
    p.push('<div class="' + cls + '"' + gap + '>' + rows + '</div>');
  }
  if (s.takeaway) p.push('<div class="takeaway' + (s.takeaway_step ? ' step-item" data-step="' + s.takeaway_step : '') + '">' + s.takeaway + '</div>');
  if (s.unify) {
    p.push('<div class="unify-bar"><div class="unify-node"><strong>DDPM</strong><span>Stochastic</span></div>' +
      '<div class="unify-arrow"><span>$\\eta = 0$<br/>(Song et al.\'s generalized sampler)</span>$\\longrightarrow$</div>' +
      '<div class="unify-node"><strong>DDIM</strong><span>Deterministic ODE</span></div>' +
      '<div class="unify-arrow"><span>linear schedule<br/>$\\alpha_t = t,\\; \\sigma_t = 1-t$</span>$\\longleftrightarrow$</div>' +
      '<div class="unify-node"><strong>Flow Matching</strong><span>same deterministic update = Euler step</span></div></div>');
  }
  if (s.refs) p.push('<ul class="ref-list">' + s.refs.map(r => '<li>' + r + '</li>').join('') + '</ul>');
  if (s.aside_note) p.push('<aside class="aside-note">' + s.aside_note + '</aside>');
  if (s.citation) p.push('<div class="citation">' + s.citation + '</div>');
  return p.join('\n');
}

function renderMath(el) {
  if (typeof renderMathInElement === 'function') {
    renderMathInElement(el, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false }
      ],
      throwOnError: false
    });
  }
}

const CONTENT_TOTAL = SLIDES.length - 1;

SLIDES.forEach((s, i) => {
  const numLabel = i === 0 ? 'Title' : String(i);
  const opt = document.createElement('option');
  opt.value = i;
  opt.textContent = numLabel + ' · ' + s.title.replace(/\$.*?\$/g, 'π₀');
  sel.appendChild(opt);

  const card = document.createElement('button');
  card.type = 'button';
  card.className = 'grid-card';
  card.innerHTML =
    '<div class="gc-top"><span>' + (i === 0 ? 'Title' : 'Slide ' + i) + '</span></div>' +
    '<div class="gc-title">' + s.title + '</div>';
  card.onclick = () => {
    idx = i;
    sub = 0;
    gridOverlay.classList.remove('open');
    btnGrid.classList.remove('active');
    render();
  };
  gridList.appendChild(card);
});
renderMath(gridList);


// Each render owns its media elements and their pending playback requests.
let disposeClips = () => {};
function mountClips(slide) {
  const full = slide.figure_video;
  const files = full ? [full.file] : slide.clips;
  if (!files?.length) return;
  const noun = files.length === 1 ? 'clip' : 'clips';
  const figure = stage.querySelector('.fig-box');
  const image = figure?.querySelector('img');
  if (!image) return;
  figure.classList.add('has-clips');
  const controls = document.createElement('div');
  controls.className = 'clip-controls';
  controls.innerHTML = '<button id="clips-toggle" type="button"></button>' +
    '<span class="clip-status" role="status" aria-live="polite"></span>';
  const host = full ? figure : stage.querySelector('.slide-body');
  host.appendChild(controls);
  const toggle = controls.querySelector('#clips-toggle');
  const status = controls.querySelector('.clip-status');
  const layer = document.createElement('div');
  layer.className = 'clip-layer';
  layer.hidden = true;
  figure.appendChild(layer);
  const abort = new AbortController();
  const videos = [];
  let disposed = false, failed = false, mode = 'snapshot', request = 0;
  function stop() {
    request++;
    videos.forEach(video => {
      video.pause();
      if (video.readyState >= 1) video.currentTime = 0;
    });
    mode = 'snapshot';
    layer.hidden = true;
    toggle.textContent = 'Play ' + noun;
  }
  function fail() {
    if (disposed || failed) return;
    failed = true;
    stop();
    toggle.disabled = true;
    status.textContent = full ? 'Clip unavailable — showing snapshot.' : 'Clips unavailable — showing snapshot.';
  }
  // The layer follows the actual displayed image, not its flexbox container.
  function align() {
    const w = image.naturalWidth, h = image.naturalHeight;
    if (disposed || !w || !h) return;
    const img = image.getBoundingClientRect(), host = figure.getBoundingClientRect();
    Object.assign(layer.style, {
      left: (img.left-host.left)+'px', top: (img.top-host.top)+'px',
      width: img.width+'px', height: img.height+'px'
    });
    // Tile coordinates are in pixels of the original figure, which varies by slide.
    if (!full) {
      for (const [i, video] of videos.entries()) {
        const [x0,y0,x1,y1] = window.CLIPS_DATA[files[i]].box;
        if (x1 > w || y1 > h) return fail();
        Object.assign(video.style, {left: (100*x0/w)+'%', top: (100*y0/h)+'%',
          width: (100*(x1-x0)/w)+'%', height: (100*(y1-y0)/h)+'%'});
      }
    }
  }
  const observer = new ResizeObserver(align);
  observer.observe(figure);
  observer.observe(image);
  image.addEventListener('load', align, {signal: abort.signal});
  disposeClips = () => {
    disposed = true;
    request++;
    abort.abort();
    observer.disconnect();
    videos.forEach(video => { video.pause(); video.removeAttribute('src'); video.load(); });
    disposeClips = () => {};
  };
  for (const file of files) {
    const clip = full || window.CLIPS_DATA?.[file];
    const video = document.createElement('video');
    video.muted = true;
    video.defaultMuted = true;
    video.loop = true;
    video.playsInline = true;
    video.preload = 'metadata';
    if (full) {
      image.alt = clip.label;
      video.poster = image.src;
      Object.assign(video.style, {width: '100%', height: '100%', objectFit: 'contain'});
    } else {
      if (!Array.isArray(clip?.box) || clip.box.length !== 4) { fail(); break; }
      const [x0,y0,x1,y1] = clip.box;
      if (![x0,y0,x1,y1].every(Number.isFinite) || x0<0 || y0<0 || x1<=x0 || y1<=y0) { fail(); break; }
      if (clip.poster) video.poster = 'assets/clips/' + clip.poster;
    }
    video.setAttribute('aria-label', clip.label);
    video.setAttribute('tabindex', '-1');
    video.addEventListener('error', fail, {signal: abort.signal});
    video.src = 'assets/clips/' + file;
    videos.push(video);
    layer.appendChild(video);
  }
  // Clips start on their own when the slide opens; the snapshot shows until playback starts.
  async function start(auto) {
    if (disposed || failed || mode === 'starting' || mode === 'playing') return;
    const ticket = ++request;
    mode = 'starting';
    toggle.textContent = 'Starting…';
    align();
    try {
      await Promise.all(videos.map(video => video.play()));
      if (disposed || failed || ticket !== request) return;
      layer.hidden = false;
      mode = 'playing';
      toggle.textContent = 'Pause ' + noun;
    } catch (error) {
      if (disposed || ticket !== request) return;
      // A browser that blocks autoplay leaves the snapshot up and the presenter starts the clips.
      if (auto && error?.name === 'NotAllowedError') { videos.forEach(video => video.pause()); stop(); }
      else fail();
    }
  }
  toggle.onclick = (event) => {
    if (event.detail > 0) event.currentTarget.blur();
    if (disposed || failed || mode === 'starting') return;
    if (mode === 'playing') {
      request++;
      videos.forEach(video => video.pause());
      mode = 'paused';
      toggle.textContent = 'Play ' + noun;
      return;
    }
    start(false);
  };
  align();
  start(true);
}

// Reveals update in place so they keep playback position and pause state.
function renderStep() {
  const maxSteps = SLIDES[idx].steps || 1;
  stage.querySelectorAll('.step-item').forEach((el) => {
    const req = Number(el.dataset.step || 0);
    el.classList.toggle('step-hidden', sub < req);
  });
  if (idx === 0) {
    counter.textContent = 'Title';
    return;
  }
  const count = idx + ' / ' + CONTENT_TOTAL;
  const step = maxSteps > 1 ? 'step ' + (sub + 1) + '/' + maxSteps : '';
  counter.textContent = step ? count + ' (' + step + ')' : count;
  stage.querySelector('.slide-number').textContent = step ? step + ' · ' + count : count;
}

function render() {
  disposeClips();
  const s = SLIDES[idx];
  stage.dataset.sid = s.sid;
  stage.className = 'stage' + (s.layout === 'title' ? ' is-title' : '');
  if (s.layout === 'title') {
    stage.innerHTML = buildSlideHtml(s);
  } else {
    stage.innerHTML =
      '<h2 class="slide-head">' + s.title + '</h2>' +
      '<div class="slide-body">' + buildSlideHtml(s) + '</div>' +
      '<div class="slide-foot"><span>CS 549 · Generative Models' +
      (s.deck_link ? '<a class="deck-link" href="' + (s.deck_link.url || DECK_BASE + '/' + s.deck_link.path) + '" target="_blank" rel="noopener">Deck: ' + s.deck_link.label + '</a>' : '') +
      '</span>' +
      '<span class="slide-number"></span></div>';
  }
  if (s.demo_link) {
    const link = document.createElement('a');
    link.className = 'deck-link demo-link';
    link.href = s.demo_link.href;
    link.textContent = s.demo_link.label;
    link.target = '_blank';
    link.rel = 'noopener';
    stage.querySelector('.slide-foot > span').append(link);
  }
  renderStep();
  renderMath(stage);
  mountClips(s);

  sel.value = idx;
  document.getElementById('n-sid').textContent = s.sid;
  document.getElementById('n-text').textContent = s.notes;
  renderMath(document.getElementById('n-text'));
  document.getElementById('n-yt').href = VIDEO_URL + '&t=' + s.provenance.ts_sec + 's';
  document.querySelectorAll('.grid-card').forEach((c, i) => c.classList.toggle('current', i === idx));
  history.replaceState(null, '', '#' + s.sid);
}

function move(d) {
  const maxSteps = SLIDES[idx].steps || 1;
  if (d > 0) {
    if (sub < maxSteps - 1) { sub++; renderStep(); return; }
    if (idx < SLIDES.length - 1) { idx++; sub = 0; render(); }
  } else {
    if (sub > 0) { sub--; renderStep(); return; }
    if (idx > 0) { idx--; sub = (SLIDES[idx].steps || 1) - 1; render(); }
  }
}

document.getElementById('btn-prev').onclick = (e) => { move(-1); if (e.detail > 0) e.currentTarget.blur(); };
document.getElementById('btn-next').onclick = (e) => { move(1); if (e.detail > 0) e.currentTarget.blur(); };
sel.onchange = () => { idx = Number(sel.value); sub = 0; render(); sel.blur(); };
btnNotes.onclick = () => { notesBar.classList.toggle('hidden'); btnNotes.classList.toggle('active'); btnNotes.blur(); };
btnGrid.onclick = () => { gridOverlay.classList.toggle('open'); btnGrid.classList.toggle('active'); btnGrid.blur(); };

document.addEventListener('keydown', (e) => {
  if (e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target instanceof Element ? e.target : null;
  const isPageKey = e.key === 'PageDown' || e.key === 'PageUp';
  const isSideArrow = e.key === 'ArrowRight' || e.key === 'ArrowLeft';
  // A dismissed jump menu must not swallow the next clicker key.
  if (t === sel && (isPageKey || isSideArrow)) sel.blur();
  else if (!isPageKey && t && t.closest('input:not([type="checkbox"]):not([type="button"]):not([type="submit"]):not([type="reset"]), select, textarea, [contenteditable]:not([contenteditable="false"]), [role="slider"], [role="spinbutton"], [role="textbox"], [role="combobox"]')) return;
  // Preserve native activation while allowing navigation from focused buttons.
  if ((e.key === ' ' || e.key === 'Enter') && t && t.closest('button, a[href], summary, input[type="checkbox"], input[type="button"], input[type="submit"], input[type="reset"], [role="button"]')) return;
  if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') { e.preventDefault(); move(1); }
  else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); move(-1); }
  else if (e.key === 'Home') { e.preventDefault(); idx = 0; sub = 0; render(); }
  else if (e.key === 'End') { e.preventDefault(); idx = SLIDES.length - 1; sub = 0; render(); }
  else if (e.key === 'g' || e.key === 'G') btnGrid.click();
  else if (e.key === 'Escape') { gridOverlay.classList.remove('open'); btnGrid.classList.remove('active'); }
});

if (location.hash) {
  const found = SLIDES.findIndex((s) => s.sid === location.hash.slice(1).toUpperCase());
  if (found >= 0) idx = found;
}
render();
