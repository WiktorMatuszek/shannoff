// Runs the tools of the command line in the browser, in the order of code_mask() in
// tools/shannoff/shannoff.cpp and with the same rules.
import { wrap, unwrap, page_count, read_pbm, read_alphabet } from './shn.js';

let threads = Math.min(Math.max(navigator.hardwareConcurrency || 4, 2) - 1, 12);

// The worker that talks to the graphics card, if there is one that can be used.
async function find_card() {
  if (!navigator.gpu) return null;
  const worker = new Worker(new URL('./gpu-worker.js', import.meta.url), { type: 'module' });
  const name = await new Promise(resolve => { worker.onmessage = ({ data }) => resolve(data.name), worker.onerror = () => resolve(''), setTimeout(resolve, 15000, ''); });
  if (name) return { worker, name };
  worker.terminate();
  return null;
}

// Runs a tool on files by name and returns the files <wanted>, or all pages of a directory.
// <page> hears how many pages the tool has begun to write.
async function run(name, args, files, wanted, card, page) {
  let said = '';
  const say = line => { said += line + '\n'; };
  const m = await (await import(`./codec/${name}.mjs`)).default({ threads, gpu: card?.worker, print: say, printErr: say, preRun: [m => { if (m.ENV) m.ENV.JB2_THREADS = String(threads), m.ENV.JB2_GPU = card ? '1' : '0'; }] });
  m.FS.mkdir('/work'), m.FS.mkdir('/work/mask');
  for (const [path, data] of Object.entries(files)) m.FS.writeFile('/work/' + path, data);
  m.FS.chdir('/work');
  const open = m.FS.open;
  if (page) {
    let count = 0;
    m.FS.open = (path, ...how) => { if (/\.pbm$/.test(path)) page(++count); return open(path, ...how); };
  }
  const code = m.callMain(args.map(String));
  m.FS.open = open; // reading the pages back is not writing them
  if (code) throw Error(`${name} failed: ${said.trim().split('\n').pop()}`);
  const out = {};
  for (const path of wanted)
    if (path === 'mask/') for (const page of m.FS.readdir('/work/mask').filter(n => n.endsWith('.pbm')).sort((a, b) => a.localeCompare(b, 'en', { numeric: true }))) out['mask/' + page] = m.FS.readFile('/work/mask/' + page), m.FS.unlink('/work/mask/' + page); // a whole book is large
    else out[path] = m.FS.analyzePath('/work/' + path).exists ? m.FS.readFile('/work/' + path) : new Uint8Array();
  return out;
}

async function decode(mask, page) {
  const { alphabet, ...pages } = await run('shn', ['decode', 'mask.shn', 'mask', 'alphabet'], { 'mask.shn': mask }, ['mask/', 'alphabet'], null, page);
  return { pages: Object.values(pages).map(read_pbm), alphabet: read_alphabet(alphabet) };
}

const jobs = {
  async encode({ inks, scans, ppi, gpu, most }) {
    if (most) threads = Math.min(threads, most);
    const step = (text, part) => postMessage({ step: text, part });
    const ink = inks.map((_, i) => `ink${String(i).padStart(5, '0')}.pbm`), scan = inks.map((_, i) => `scan${String(i).padStart(5, '0')}.scan`);
    const files = { 'pages.txt': `pages ${ppi}\n${ink.map(n => `/work/${n}\n`).join('')}` };
    inks.forEach((data, i) => files[ink[i]] = data);
    const tolerance = Math.max(1, Math.floor(ppi / 200)), coarse = ppi < 400, snap = coarse ? 0 : 1; // see code_mask in tools/shannoff/shannoff.cpp
    const merge = ['pages.txt', 'marks', tolerance, coarse ? 0.9 : 0.1, coarse ? 0.9 : 0.3, 0.1, coarse ? 1 : 3, coarse ? 1 : Math.round(8 * (ppi / 500) ** 2), 1], draw = ['draw', 'marks', 'mask', snap, snap, 'marks.patches'];
    step('Building the alphabet', 0);
    const wanted = ['marks', 'marks.patches'];
    // Four threads are as fast as a large card on ten pages, more are faster. The file is the same.
    let card = gpu ?? threads < 4 ? await find_card() : null, marks;
    if (card) marks = await run('jb2merge', merge, files, wanted, card).catch(error => { console.warn(error), card = null; });
    marks ??= await run('jb2merge', merge, files, wanted);
    card?.worker.terminate();
    step('Setting the pages', .45);
    const drawn = await run('shn', draw, marks, ['mask/']);
    step('Checking against the scan', .5);
    scans.forEach((data, i) => files[scan[i]] = data);
    files['scans.txt'] = scan.map(n => `/work/${n}\n`).join('');
    const guarded = await run('digitguard', ['pages.txt', 'marks', 'marks.patches', 'guarded', 'mask', coarse ? 0 : tolerance + 1, 'scans.txt'], { ...files, ...marks, ...drawn }, ['guarded']);
    step('Packing', .7);
    const packed = await run('shn', ['encode', 'marks', 'mask.shn', snap, snap, 'guarded'], { marks: marks.marks, ...guarded }, ['mask.shn']);
    step('Opening the packed file', .85);
    return { file: wrap(packed['mask.shn'], ppi), ppi, threads, card: card?.name, ...await decode(packed['mask.shn']) };
  },

  async decode({ file }) {
    const { mask, ppi, colour } = unwrap(file), pages = page_count(mask), step = n => postMessage({ step: `Opening page ${n} of ${pages}`, part: .5 + .5 * n / pages });
    postMessage({ step: 'Reading the alphabet', part: .1 });
    return { file, ppi, colour, ...await decode(mask, step) };
  },

  // The strongest DjVu encoder there is for black and white, with its usual loss.
  async djvu({ inks, ppi }) {
    const names = inks.map((_, i) => `p${String(i).padStart(5, '0')}.pbm`), files = Object.fromEntries(inks.map((data, i) => [names[i], data]));
    const out = await run('minidjvu', ['-a', 100, '-d', ppi, '-p', names.length, ...names, 'out.djvu'], files, ['out.djvu']);
    return { size: out['out.djvu'].length };
  },
};

onmessage = async ({ data: { job, ...rest } }) => {
  try {
    const done = await jobs[job](rest);
    postMessage({ done }, done.pages ? [...new Set(done.pages.map(p => p.bits.buffer))] : []); // moved, not copied
  } catch (error) {
    postMessage({ error: String(error?.message ?? error) });
  }
};
