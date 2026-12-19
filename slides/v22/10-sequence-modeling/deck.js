'use strict';

const get = selector => document.querySelector(selector);
const slides = Array.from(document.querySelectorAll('main > section'));
const lecture = get('main').dataset.lecture;
const jump = get('#jump');
const grid = get('dialog');
const notes = get('aside');
const play = get('#play');
const statusLine = get('#status');
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
const printing = matchMedia('print');
let current = -1;
let video = null;

for (const element of document.querySelectorAll('.math')) {
  katex.render(element.textContent, element, {
    displayMode: element.classList.contains('display'), throwOnError: false
  });
}

slides.forEach((slide, i) => {
  const title = slide.querySelector('h2');
  const label = (i + 1) + ' · ' + title.textContent;
  jump.add(new Option(label, i));
  const button = document.createElement('button');
  button.textContent = label;
  button.onclick = () => { grid.close(); show(i); };
  grid.querySelector('div').append(button);

  const unit = document.createElement('div');
  unit.className = 'unit';
  unit.textContent = 'CS 549   /   Lecture ' + lecture + '   /   ' + slide.dataset.unit;
  slide.prepend(unit);
  const foot = document.createElement('footer');
  const number = document.createElement('span');
  number.textContent = (i + 1) + ' / ' + slides.length;
  foot.append(slide.querySelector('.credit') || document.createElement('div'), number);
  if (slide.dataset.demo) {
    const [name, stage] = slide.dataset.demo.split('#');
    const demo = document.createElement('a');
    demo.className = 'demo-link';
    demo.href = 'demos/' + name + '_10/' + name + '_10.html' + (name === 'act' ? '?act.mode=replay' : '') + '#' + stage;
    demo.textContent = 'Demo · ' + slide.dataset.label + ' ↗';
    foot.insertBefore(demo, number);
  }
  slide.append(foot);

  const body = document.createElement('div');
  body.className = 'body';
  title.after(body);
  // On two-column slides an equation following the figure spans both columns.
  const figure = slide.querySelector('figure');
  const endNotes = slide.querySelector('.notes');
  if (!endNotes || (slide.classList.contains('side') && !figure)) {
    throw new Error('Missing notes or side figure on ' + slide.id);
  }
  if (slide.classList.contains('side')) {
    const prose = document.createElement('div');
    while (body.nextElementSibling !== figure) prose.append(body.nextElementSibling);
    body.append(prose, figure);
  } else {
    while (body.nextElementSibling !== endNotes) {
      body.append(body.nextElementSibling);
    }
  }
});

for (const link of document.querySelectorAll('a')) {
  link.target = '_blank';
  link.rel = 'noopener';
}

function clearClip() {
  if (video) {
    const old = video;
    video = null;
    old.pause();
    old.removeAttribute('src');
    old.load();
    old.remove();
  }
  play.hidden = true;
  statusLine.textContent = '';
}

function startClip(image) {
  const clip = document.createElement('video');
  video = clip;
  clip.muted = true;
  clip.loop = true;
  clip.playsInline = true;
  clip.poster = image.src;
  clip.setAttribute('aria-label', image.alt);
  play.hidden = false;
  play.textContent = 'Play clip (P)';
  clip.onplaying = () => {
    if (video !== clip) return;
    clip.className = 'visible';
    play.textContent = 'Pause clip (P)';
  };
  clip.onpause = () => {
    if (video === clip) play.textContent = 'Play clip (P)';
  };
  clip.onerror = () => {
    if (video !== clip) return;
    clearClip();
    statusLine.textContent = 'Clip unavailable. Showing still.';
  };
  image.after(clip);
  clip.src = image.dataset.video;
  if (!reduceMotion.matches && !printing.matches) toggleClip();
}

// The optional figure script reports both automatic and manual changes. Ignore
// events from the previous slide while the next one is being activated.
document.addEventListener('figureplayback', event => {
  if (video || !slides[current]?.contains(event.target)) return;
  const {playing, ended, available} = event.detail;
  play.hidden = !available;
  play.textContent = (playing ? 'Pause' : ended ? 'Replay' : 'Play') + ' figure (P)';
});

function togglePlayback() {
  if (printing.matches) return;
  if (video) toggleClip();
  else window.DeckFigures?.toggle(slides[current]);
}

for (const setting of [reduceMotion, printing]) {
  setting.addEventListener('change', event => {
    if (event.matches) video?.pause();
  });
}

function toggleClip() {
  const clip = video;
  if (!clip) return;
  if (!clip.paused) return clip.pause();
  clip.play().catch(error => {
    if (video === clip && !clip.error && error.name !== 'AbortError') {
      play.textContent = 'Play clip (P)';
    }
  });
}

function show(i) {
  i = Math.max(0, Math.min(slides.length - 1, i));
  if (i === current) return;
  clearClip();
  slides[current]?.classList.remove('active');
  current = i;
  const slide = slides[i];
  slide.classList.add('active');
  jump.value = i;
  get('#counter').textContent = (i + 1) + ' / ' + slides.length;
  get('#prev').disabled = i === 0;
  get('#next').disabled = i === slides.length - 1;
  const poster = slide.querySelector('[data-video]');
  if (poster) startClip(poster);
  if (location.hash !== '#' + slide.id) history.replaceState(null, '', '#' + slide.id);
}

function fromHash() {
  show(slides.findIndex(s => s.id === location.hash.slice(1)));
}

function toggleNotes() {
  notes.hidden = !notes.hidden;
  get('#notes').setAttribute('aria-pressed', String(!notes.hidden));
}

function toggleGrid() {
  if (grid.open) return grid.close();
  grid.showModal();
  grid.querySelector('div').children[current].focus();
}

function present() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen().catch(() => {
    statusLine.textContent = 'Fullscreen unavailable';
  });
}

get('#prev').onclick = () => show(current - 1);
get('#next').onclick = () => show(current + 1);
get('#grid').onclick = toggleGrid;
get('#present').onclick = present;
play.onclick = togglePlayback;
jump.onchange = () => { show(Number(jump.value)); jump.blur(); };
get('nav').addEventListener('click', e => {
  if (e.detail && e.target.matches('button')) e.target.blur();
});

document.addEventListener('keydown', e => {
  if (e.defaultPrevented || e.isComposing || e.metaKey || e.ctrlKey || e.altKey) return;
  const key = e.key.toLowerCase();
  if (grid.open && key !== 'g') return;
  if (e.target === jump && ['arrowright','arrowleft','pagedown','pageup'].includes(key)) jump.blur();
  else if (e.target.closest('input,textarea,select,[contenteditable=true]')) return;
  if ([' ', 'enter'].includes(key) && e.target.closest('button,a')) return;
  switch (key) {
    case 'arrowright': case 'pagedown': case ' ': show(current + 1); break;
    case 'arrowleft': case 'pageup': show(current - 1); break;
    case 'home': show(0); break;
    case 'end': show(slides.length - 1); break;
    case 'g': toggleGrid(); break;
    case 'p': if (!e.repeat) togglePlayback(); break;
    case 'f': present(); break;
    default: return;
  }
  e.preventDefault();
});
window.addEventListener('hashchange', fromHash);
fromHash();
