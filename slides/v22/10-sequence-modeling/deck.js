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
  const film = slide.querySelector('.attention-film');
  if (film) {
    const button = document.createElement('button');
    button.className = 'attention-mode';
    button.textContent = 'Two keys';
    button.onclick = () => {
      const numeric = slide.classList.toggle('numeric');
      button.textContent = numeric ? 'Show animation' : 'Two keys';
      if (numeric) clearClip();
      else startClip(film.querySelector('img'));
    };
    foot.insertBefore(button, number);
    film.querySelector('.attention-play').onclick = togglePlayback;
    for (const step of film.querySelectorAll('[data-at]')) {
      step.onclick = () => {
        if (!video) return;
        video.pause();
        video.currentTime = Number(step.dataset.at) + 2;
      };
    }
  }
  if (slide.dataset.demo || slide.dataset.demoFile) {
    const [name, stage] = (slide.dataset.demo || '').split('#');
    const demo = document.createElement('a');
    demo.className = 'demo-link';
    if (slide.dataset.demoFile) demo.href = 'demos/' + slide.dataset.demoFile;
    else demo.href = 'demos/' + name + '_10/' + name + '_10.html' + (name === 'act' ? '?act.mode=replay' : '') + '#' + stage;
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
  const film = image.closest('.attention-film');
  if (film) {
    const steps = Array.from(film.querySelectorAll('[data-at]'));
    const control = film.querySelector('.attention-play');
    const sync = () => {
      if (video !== clip) return;
      const index = steps.findLastIndex(step => clip.currentTime >= Number(step.dataset.at));
      steps.forEach((step, i) => step.setAttribute('aria-pressed', String(i === index)));
      control.textContent = clip.paused ? 'Play (P)' : 'Pause (P)';
    };
    clip.ontimeupdate = clip.onplay = sync;
    clip.onseeked = () => { clip.classList.add('visible'); sync(); };
    clip.addEventListener('pause', sync);
    clip.onclick = togglePlayback;
    sync();
  }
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
    if (film) film.closest('section').querySelector('.attention-mode').click();
    statusLine.textContent = film ? 'Clip unavailable. Showing the two-key example.' : 'Clip unavailable. Showing still.';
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

const pilot = get('#S28A');
const stages = new Map([
  [get('#S27A'), ['S27A', 'S27A-backbone', 'S27A-command']],
  [get('#S32A'), ['S32A', 'S32A-tokens', 'S32A-chunks']],
  [pilot, ['S28A', 'S28A-evidence', 'S28A-result']],
  [get('#S29'), ['S29', 'S29-requery', 'S29-overlap', 'S29-column', 'S29-weights']],
  [get('#S30'), ['S30', 'S30-execute']]
]);

function move(delta) {
  const slide = slides[current];
  const step = Number(slide.dataset.step) + delta;
  if (step >= 1 && step <= stages.get(slide)?.length) return show(current, step);
  const next = current + delta;
  show(next, delta < 0 ? stages.get(slides[next])?.length : 1);
}

// Each printed reveal occupies its own page. Restore the live nodes afterwards.
const printCopies = new Map();
window.addEventListener('beforeprint', () => {
  if (printCopies.size) return;
  for (const [original, hashes] of stages) {
    if (!original) continue;
    const copies = hashes.map((id, index) => {
      const copy = original.cloneNode(true);
      copy.querySelector('video')?.remove();
      copy.id = id + '-print';
      copy.dataset.step = index + 1;
      copy.querySelector('footer span:last-child').textContent += ' · ' + (index + 1) + ' of ' + hashes.length;
      if (original === pilot) {
        if (!index) copy.querySelector('.pilot-plot').remove();
        else {
          if (index === 1) copy.querySelector('#pilot-highlight').remove();
          const svg = copy.querySelector('svg');
          svg.removeAttribute('aria-labelledby');
          svg.querySelectorAll('[id]').forEach(n => n.removeAttribute('id'));
        }
      }
      return copy;
    });
    printCopies.set(original, copies);
    original.replaceWith(...copies);
  }
});
window.addEventListener('afterprint', () => {
  for (const [original, copies] of printCopies) {
    copies[0].replaceWith(original);
    copies.slice(1).forEach(copy => copy.remove());
  }
  printCopies.clear();
});

function show(i, step = 1) {
  i = Math.max(0, Math.min(slides.length - 1, i));
  const isPilot = slides[i] === pilot;
  const hashes = stages.get(slides[i]);
  if (i === current && (!hashes || Number(slides[i].dataset.step) === step)) return;
  if (hashes) {
    slides[i].dataset.step = step;
    if (i === current) {
      // A reveal on the active slide keeps the current playback and notes.
      statusLine.textContent = step + ' of ' + hashes.length;
      history.replaceState(null, '', '#' + hashes[step-1]);
      return;
    }
  }
  clearClip();
  slides[current]?.classList.remove('active');
  current = i;
  const slide = slides[i];
  slide.classList.add('active');
  jump.value = i;
  get('#counter').textContent = (i + 1) + ' / ' + slides.length;
  if (hashes) statusLine.textContent = step + ' of ' + hashes.length;
  get('#prev').disabled = i === 0;
  get('#next').disabled = i === slides.length - 1;
  const poster = slide.querySelector('[data-video]');
  const mode = slide.querySelector('.attention-mode');
  if (mode) {
    slide.classList.remove('numeric');
    mode.textContent = 'Two keys';
  }
  if (poster) startClip(poster);
  const hash = '#' + (hashes ? hashes[step-1] : slide.id);
  if (location.hash !== hash) history.replaceState(null, '', hash);
}

function fromHash() {
  const id = location.hash.slice(1);
  for (const [slide, hashes] of stages) {
    const index = hashes.indexOf(id);
    if (slide && index >= 0) return show(slides.indexOf(slide), index + 1);
  }
  show(slides.findIndex(s => s.id === id));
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

get('#prev').onclick = () => move(-1);
get('#next').onclick = () => move(1);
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
    case 'arrowright': case 'pagedown': case ' ': move(1); break;
    case 'arrowleft': case 'pageup': move(-1); break;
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
