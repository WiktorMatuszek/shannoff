import { Viewer } from './viewer.js';
import { open } from './source.js';
import { is_ours, make_pdf, picture_of } from './shn.js';

const tests = new URLSearchParams(location.search); // ?gpu, ?nogpu, ?threads=4 and ?pages=100, to compare
const $ = id => document.getElementById(id);
const FIRST = 20, MOST = 100; // pages at once
const size = bytes => bytes < 1e6 ? `${(bytes / 1000).toFixed(bytes < 1e5 ? 1 : 0)} kB` : `${(bytes / 1e6).toFixed(1)} MB`;
const pages_of = n => n === 1 ? '1 page' : `${n} pages`;

let book = null;  // what is shown: { name, ppi, original, scans, pages, alphabet, file, raw, zip, fax, jbig2, djvu, seconds }
let finished = null; // the last one that was packed or opened to the end, to go back to
let at = 0, letter = -1, run = null, aside = null; // aside is the run of the DjVu encoder for the finished book

const viewer = new Viewer($('view'), () => {
  $('view').classList.toggle('near', viewer.near);
  $('zoom').setAttribute('aria-pressed', viewer.near);
  $('zoom').setAttribute('aria-label', viewer.near ? 'Zoom out' : 'Zoom in');
});

// ---- showing ----

let turn = 0;
async function show(page) {
  const now = ++turn, b = book;
  at = page;
  $('page').value = page + 1, $('pages').textContent = b.count;
  $('back').disabled = !page, $('next').disabled = page + 1 >= b.count;
  const scan = b.scans?.[page], done = b.pages?.[page], before = scan && await createImageBitmap(await (typeof scan === 'function' ? scan() : scan));
  if (now !== turn) return before?.close();
  let after = null;
  if (done) after = document.createElement('canvas'), after.width = done.width, after.height = done.height, after.getContext('2d').putImageData(picture_of(done), 0, 0);
  viewer.show(before, after), before?.close();
  $('tag-left').hidden = !scan, $('tag-right').hidden = !done;
  mark();
}

function mark() {
  const found = [];
  if (letter >= 0 && book.alphabet)
    for (const m of book.alphabet.marks) {
      const s = book.alphabet.shapes[m.shape];
      if (m.page === at && s.letter === letter) found.push({ left: m.left, top: m.top, width: s.width, height: s.height });
    }
  viewer.mark(found);
}

function show_letters() {
  const box = $('case'), a = book.alphabet;
  box.replaceChildren(), letter = -1;
  $('letters').hidden = !a;
  if (!a) return;
  $('count').innerHTML = `<strong>${a.shapes.length.toLocaleString('en')}</strong> shapes print all <strong>${a.marks.length.toLocaleString('en')}</strong> marks`;
  const used = a.letters.filter(l => l.best.height <= 160 && l.best.width <= 200).sort((x, y) => y.used - x.used).slice(0, 90);
  const heights = used.slice(0, 40).map(l => l.best.height).sort((x, y) => x - y), scale = Math.min(1, 26 / (heights[heights.length >> 1] || 26));
  for (const l of used) {
    const { width, height, pixels } = l.best, whole = document.createElement('canvas'), shape = new ImageData(width, height);
    const ink = getComputedStyle(document.body).color.match(/\d+/g).map(Number);
    for (let i = 0; i < pixels.length; ++i) if (pixels[i]) shape.data.set([ink[0], ink[1], ink[2], 255], 4 * i);
    whole.width = width, whole.height = height, whole.getContext('2d').putImageData(shape, 0, 0);
    const small = document.createElement('canvas'), dpr = Math.max(2, devicePixelRatio), fit = Math.min(scale, 44 / height);
    small.width = Math.ceil(width * fit * dpr), small.height = Math.ceil(height * fit * dpr);
    small.style.width = `${small.width / dpr}px`, small.style.height = `${small.height / dpr}px`;
    const pen = small.getContext('2d');
    pen.imageSmoothingQuality = 'high', pen.drawImage(whole, 0, 0, small.width, small.height);
    const button = document.createElement('button'), times = document.createElement('small');
    times.textContent = l.used.toLocaleString('en');
    button.setAttribute('aria-label', `Shape used ${l.used} times, show it on the page`), button.setAttribute('aria-pressed', false);
    button.append(small, times), box.append(button);
    const pick = on => { letter = on ? l.number : -1; mark(); };
    button.onpointerenter = e => { if (e.pointerType === 'mouse') pick(true); };
    button.onpointerleave = e => { if (e.pointerType === 'mouse') pick(false), held?.(); };
    button.onclick = () => {
      const on = button.getAttribute('aria-pressed') !== 'true';
      box.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed', false), button.setAttribute('aria-pressed', on);
      held = on ? () => pick(true) : null, pick(on);
    };
  }
  held = null;
}
let held = null; // brings back the letter that was clicked

function bars(list, rows) {
  const most = Math.max(...rows.map(r => r.cut ? 0 : r.size || 0)); // a cut bar would leave no room for the others
  list.replaceChildren(...rows.map(r => {
    const li = document.createElement('li'), name = document.createElement('span'), value = document.createElement('span'), bar = document.createElement('b');
    li.className = r.us ? 'us' : r.cut ? 'cut' : r.size ? '' : 'wait', name.textContent = r.name, value.textContent = r.size ? size(r.size) : r.failed ? 'did not work' : 'working';
    bar.style.setProperty('--w', `${r.cut ? 100 : 100 * (r.size || 0) / most}%`), li.append(name, value, bar);
    return li;
  }));
}

function show_result() {
  const b = book, us = b.file.length;
  $('result').hidden = false;
  $('what').textContent = `${b.name}, ${pages_of(b.count)}${b.total > b.count ? ` of ${b.total}` : ''} at ${b.ppi} ppi`;
  $('big').innerHTML = `${size(us)} <small>${size(us / b.count)} a page</small>`;
  const rows = [{ name: 'shannoff', size: us, us: true }];
  const before = (b.original || 0) * b.count / b.total, most = Math.max(before, b.zip), came = `The ${b.kind} as ${b.kind === 'pictures' ? 'they' : 'it'} came`; // the share of the pages packed
  if (b.fax) rows.unshift({ name: 'No compression', size: b.raw, cut: b.raw > 1.5 * most }, ...before ? [{ name: b.count < b.total ? `${came}, about` : came, size: before }] : [], { name: 'ZIP', size: b.zip }, { name: 'Fax (CCITT G4)', size: b.fax }, { name: 'JBIG2, lossless', size: b.jbig2 }, { name: 'DjVu, lossy', size: b.djvu, failed: b.djvu === 0 });
  $('same').hidden = !b.fax, $('cut').hidden = !rows[0].cut, $('times').textContent = (b.raw / most).toFixed(b.raw < 3 * most ? 1 : 0), bars($('bars'), rows);
  const notes = [];
  if (b.colour) notes.push('This file is in colour, but only its ink is shown and saved here.');
  if (b.seconds) notes.push(`Packed in ${b.seconds < 60 ? `${b.seconds.toFixed(0)} s` : `${Math.floor(b.seconds / 60)} min ${Math.round(b.seconds % 60)} s`}${b.card ? ' with your graphics card' : ''}.`);
  if (b.guessed) notes.push(`${b.ppi} ppi is a guess.`);
  if (b.skipped?.length) notes.push(`Left out: ${b.skipped.slice(0, 3).join(', ')}${b.skipped.length > 3 ? ` and ${b.skipped.length - 3} more` : ''}.`);
  if (b.smoothed?.length) notes.push(`Smoothed texture: page ${b.smoothed.map(i => i + 1).join(', ')}.`);
  $('fine').textContent = notes.join(' ');
  $('again').hidden = false, $('save-shn').hidden = !!b.opened && !b.sample; // that file is on their disk already
  const more = $('more');
  more.hidden = !(b.total > b.count && b.count < MOST), more.replaceChildren();
  if (!more.hidden) {
    const next = Math.min(b.total, MOST), button = document.createElement('button');
    button.textContent = next === b.total ? `Pack all ${next} pages` : `Pack the first ${next} pages`, button.onclick = () => pack(b.files, next);
    more.append(button);
  }
}

function busy(text, part) {
  $('work').hidden = !text, $('result').hidden = !!text, $('error').hidden = true, $('choose').disabled = $('again').disabled = !!text;
  if (text) $('doing').textContent = text, $('bar').firstChild.style.width = `${100 * part}%`, $('bar').setAttribute('aria-valuenow', Math.round(100 * part));
}

// ---- working ----

class Stopped extends Error {}

// Workers of one run. Stopping it ends them all.
class Run {
  workers = []; stopped = false; rejects = new Set();
  worker(file) {
    const worker = new Worker(new URL(file, import.meta.url), { type: 'module' });
    this.workers.push(worker);
    return worker;
  }
  // Rejects when the run is stopped, whatever <start> does.
  wait(start) {
    if (this.stopped) return Promise.reject(new Stopped());
    return new Promise((resolve, reject) => {
      const done = fn => value => { this.rejects.delete(reject), fn(value); };
      this.rejects.add(reject), start(done(resolve), done(reject));
    });
  }
  stop() {
    this.stopped = true, this.workers.forEach(w => w.terminate()), this.workers = [];
    this.rejects.forEach(reject => reject(new Stopped())), this.rejects.clear();
  }
  engine(job, data, step) {
    const worker = this.worker('./engine.js');
    return this.wait((resolve, reject) => {
      worker.onerror = e => reject(Error(e.message || 'The packer could not start.'));
      worker.onmessage = ({ data }) => data.step ? step?.(data.step, data.part) : (worker.terminate(), data.error ? reject(Error(data.error)) : resolve(data.done));
      worker.postMessage({ job, ...data });
    });
  }
}

// Pages in turn to a few workers.
class Hands {
  constructor(run, count) {
    this.free = [], this.queue = [], this.run = run;
    for (let i = 0; i < count; ++i) this.free.push(run.worker('./page-worker.js'));
  }
  do(data, transfer) {
    return this.run.wait((resolve, reject) => { this.queue.push({ data, transfer, resolve, reject }), this.next(); });
  }
  next() {
    if (!this.free.length || !this.queue.length) return;
    const worker = this.free.pop(), { data, transfer, resolve, reject } = this.queue.shift();
    const done = () => { this.free.push(worker), this.next(); };
    worker.onmessage = ({ data }) => { done(), data.error ? reject(Error(data.error)) : resolve(data); };
    worker.onerror = e => { done(), reject(Error(e.message || 'A page could not be read.')); };
    worker.postMessage(data, transfer);
  }
}

const hands_for = count => Math.min(count, Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 4) - 1)));

async function pack(files, most = +tests.get('pages') || FIRST, more = {}) {
  if (!files.length) return;
  if (!crossOriginIsolated) return $('error').hidden = false, $('error').textContent = 'This browser gives the page no shared memory, which the packer needs. Try a current Chrome, Edge, Firefox or Safari.';
  run?.stop();
  const mine = run = new Run();
  const started = performance.now();
  let source;
  try {
    busy('Opening', 0);
    const ours = (await Promise.all(files.map(is_ours))).indexOf(true);
    if (mine.stopped) throw new Stopped();
    if (ours >= 0 || /\.shnf?$/i.test(files[0].name)) {
      const opened = files[Math.max(ours, 0)], file = new Uint8Array(await opened.arrayBuffer()), out = await mine.engine('decode', { file }, (text, part) => busy(text, part));
      if (mine.stopped) return;
      book = { ...out, name: opened.name, count: out.pages.length, opened: true, ...more };
      if (!more.sample) at = 0;
      aside?.stop();
    } else {
      source = await mine.wait((resolve, reject) => open(files, hands_for(FIRST)).then(s => mine.stopped ? s.close() : resolve(s), reject));
      const count = Math.min(source.count, most), ppi = await mine.wait((resolve, reject) => source.resolution(count).then(resolve, reject)), hands = new Hands(mine, hands_for(count));
      book = { files, name: source.kind === 'pictures' ? 'Your pictures' : source.file.name, count, total: source.count, ppi, guessed: source.guessed, skipped: source.skipped, scans: [], ...more,
               original: source.bytes, kind: source.kind };
      viewer.mark([]), letter = -1, $('letters').hidden = true;
      const pages = [];
      let ready = 0, next = 0;
      const lane = async () => {
        for (let i; (i = next++) < count;) {
          const canvas = await mine.wait((resolve, reject) => source.page(i, ppi).then(resolve, reject)), { width, height } = canvas;
          const pixels = canvas.getContext('2d').getImageData(0, 0, width, height).data.buffer;
          book.scans[i] = new Promise(resolve => canvas.toBlob(blob => { canvas.width = 0, resolve(blob); }, 'image/jpeg', .88));
          if (!i || i === at) show(i); // or the page that was turned to before it was there
          pages[i] = await hands.do({ id: i, pixels, width, height, ppi }, [pixels]);
          busy(`Finding the ink, page ${++ready} of ${count}`, .02 + .38 * ready / count);
        }
      };
      busy(`Finding the ink of ${pages_of(count)}`, .02);
      await Promise.all(Array.from({ length: hands_for(count) }, lane));
      const inks = pages.map(p => p.ink);
      const out = await mine.engine('encode', { inks, scans: pages.map(p => p.scan), ppi, gpu: tests.has('gpu') ? true : tests.has('nogpu') ? false : undefined, most: +tests.get('threads') }, (text, part) => busy(text, .4 + .6 * part));
      const sum = key => pages.reduce((n, p) => n + p[key], 0);
      Object.assign(book, out, { raw: sum('raw'), zip: sum('zip'), fax: sum('fax'), jbig2: sum('jbig2'), smoothed: pages.flatMap((p, i) => p.smoothed ? [i] : []), seconds: (performance.now() - started) / 1000 });
      const now = book;
      aside?.stop(), aside = new Run();
      aside.engine('djvu', { inks, ppi }).then(({ size }) => size, error => error instanceof Stopped ? null : 0).then(size => {
        now.djvu = size;
        if (book === now && size !== null) show_result();
      });
    }
    finished = book;
    busy(''), show_letters(), show_result(), await show(Math.min(at, book.count - 1));
  } catch (error) {
    if (run !== mine) return;
    mine.stop(), busy('');
    book = finished;
    if (book) show_letters(), show_result(), show(Math.min(at, book.count - 1)); else $('result').hidden = true;
    if (!(error instanceof Stopped)) $('error').hidden = false, $('error').textContent = error?.name === 'PasswordException' ? 'This PDF is locked with a password.' : error.message || 'That did not work.';
  } finally {
    mine.stop(), source?.close();
  }
}

// ---- the page ----

function save(data, name, type) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([data], { type })), link.download = name, link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}
const stem = () => book.name.replace(/\.[^.]+$/, '');

$('choose').onclick = () => $('file').click();
$('file').onchange = e => { pack([...e.target.files]), e.target.value = ''; };
$('stop').onclick = () => run?.stop();
$('back').onclick = () => show(at - 1);
$('next').onclick = () => show(at + 1);
$('page').onfocus = () => $('page').select();
$('page').onchange = () => { if (book) show(Math.min(Math.max(Math.round(+$('page').value) || at + 1, 1), book.count) - 1); };
$('zoom').onclick = () => viewer.zoom(!viewer.near);
$('save-shn').onclick = () => save(book.file, `${stem()}.shnf`, 'application/octet-stream');
$('save-pdf').onclick = async () => {
  const b = book, name = stem(), button = $('save-pdf'), work = new Run(), hands = new Hands(work, hands_for(b.count));
  button.disabled = true;
  try {
    const pages = [];
    let next = 0;
    const lane = async () => { // a few at a time, a whole book does not fit into memory pixel by pixel
      for (let i; (i = next++) < b.count;) pages[i] = await fax_page(b.pages[i], i);
    };
    const fax_page = async (page, i) => {
      const { width, height, bits } = page, pixels = new Uint8Array(width * height), stride = (width + 7) >> 3;
      for (let y = 0; y < height; ++y) for (let x = 0; x < width; ++x) pixels[y * width + x] = bits[y * stride + (x >> 3)] >> (7 - (x & 7)) & 1;
      return { width, height, fax: (await hands.do({ id: i, fax: true, pixels: pixels.buffer, width, height }, [pixels.buffer])).fax };
    };
    await Promise.all(Array.from({ length: hands_for(b.count) }, lane));
    save(make_pdf(pages, b.ppi), `${name}-packed.pdf`, 'application/pdf');
  } catch (error) {
    $('error').hidden = false, $('error').textContent = error.message;
  }
  work.stop(), button.disabled = false;
};
$('again').onclick = async () => {
  const button = $('again');
  button.disabled = true;
  try {
    const answer = await fetch('sample.pdf');
    if (!answer.ok) throw Error('The sample could not be loaded.');
    pack([new File([await answer.blob()], 'Sherlock Holmes.pdf', { type: 'application/pdf' })]);
  } catch (error) {
    $('error').hidden = false, $('error').textContent = error.message, button.disabled = false;
  }
};

let depth = 0;
// The files that were dropped, also those in directories.
async function dropped(data) {
  const out = [], entries = [...data.items].map(i => i.webkitGetAsEntry?.()), files = [...data.files];
  if (!entries.some(e => e?.isDirectory)) return files;
  const walk = async entry => {
    if (entry.isFile) return out.push(await new Promise((resolve, reject) => entry.file(resolve, reject)));
    const reader = entry.createReader();
    for (let some; (some = await new Promise((resolve, reject) => reader.readEntries(resolve, reject))).length;) for (const one of some) if (one.name[0] !== '.') await walk(one);
  };
  for (const entry of entries) if (entry) await walk(entry);
  return out;
}
const with_files = e => e.dataTransfer?.types.includes('Files');
addEventListener('dragenter', e => { if (with_files(e)) e.preventDefault(), ++depth, document.body.classList.add('over'); });
addEventListener('dragover', e => { if (with_files(e)) e.preventDefault(); });
addEventListener('dragleave', e => { if (with_files(e) && !--depth) document.body.classList.remove('over'); });
addEventListener('drop', e => {
  if (!with_files(e)) return;
  e.preventDefault(), depth = 0, document.body.classList.remove('over'), dropped(e.dataTransfer).then(pack);
});
addEventListener('paste', e => { if (e.clipboardData.files.length) pack([...e.clipboardData.files]); });
addEventListener('keydown', e => {
  if (e.key === 'PageDown' && at + 1 < book?.count) e.preventDefault(), show(at + 1);
  if (e.key === 'PageUp' && at) e.preventDefault(), show(at - 1);
});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { viewer.draw(); if (book) show_letters(); });

// The sample was packed beforehand and is opened like any other file.
(async () => {
  try {
    const facts = await (await fetch('sample.json')).json(), file = await (await fetch('sample.shnf')).blob();
    if (run) return; // something was dropped already
    const scans = Array.from({ length: facts.count }, (_, i) => () => fetch(`sample/${i + 1}.jpg`).then(r => r.blob()));
    await pack([new File([file], 'sample.shnf')], FIRST, { ...facts, scans, sample: true });
  } catch (error) {
    if (!run) $('result').hidden = true;
  }
})();
