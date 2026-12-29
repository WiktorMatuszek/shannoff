// Pages of what was dropped, drawn at the resolution they were scanned at.

import { by_name, hidden, kind_by, kind_of, pdf_of_jp2, pdf_of_tiff, resolution, tiff_pages, tiff_resolution, unzip } from './pictures.js';

const MOST = 16.7e6; // pixels of a page, more than that and telephones give up

const canvas_for = (width, height) => {
  const canvas = document.createElement('canvas');
  canvas.width = width, canvas.height = height;
  const pen = canvas.getContext('2d', { willReadFrequently: true });
  pen.fillStyle = '#fff', pen.fillRect(0, 0, width, height);
  return { canvas, pen };
};

// From 300 to 600 ppi like the command, or less if the page is too large.
const clamped = (ppi, inches) => Math.round(Math.min(600, Math.max(300, ppi), Math.sqrt(MOST / inches)));

// Which of <list>, with their kinds, are pages. The names of the others go to <skipped>.
function sorted_out(list, skipped) {
  const out = list.filter(f => {
    if (f.kind === 'pnm') throw Error(`${f.name} is a PNM picture, which this page cannot read. The command can.`);
    const page = ['jp2', 'tiff', 'jpeg', 'png', 'other'].includes(f.kind);
    if (!page) skipped.push(f.name);
    return page;
  });
  return out.sort(by_name);
}

// With <lanes> pages may be asked for at once.
export async function open(all, lanes) {
  const files = all.length > 1 ? all.filter(f => !hidden(f.name)) : all, skipped = [];
  const kinds = await Promise.all(files.map(f => kind_of(f).catch(() => { throw Error(`${f.name} cannot be read.`); }))), first = kinds.find(k => k) ?? '', file = files[kinds.indexOf(first)];
  if (['pdf', 'zip'].includes(first)) skipped.push(...files.filter(f => f !== file).map(f => f.name)); // one book at a time
  if (first === 'pdf') return Object.assign(await read_pdf(file, lanes), { kind: 'PDF', file, bytes: file.size, skipped });
  if (first === 'djvu') throw Error('DjVu files open only in the command, see GitHub. This page takes PDF, pictures and ZIP.');
  if (first === 'archive') throw Error('Of archives this page opens ZIP only. The command takes others too.');
  if (first === 'zip') {
    const inside = await unzip(file);
    for (const f of inside) f.kind = kind_by(await f.head());
    const list = sorted_out(inside, skipped);
    if (!list.length) throw Error('This ZIP file holds no pictures.');
    return Object.assign(await pictures(list, lanes), { kind: 'ZIP file', file, bytes: file.size, skipped });
  }
  const read = sorted_out(files.map((f, i) => ({ name: f.name, kind: kinds[i], size: f.size, file: f, open: async () => f })), skipped);
  if (!read.length) throw Error('This is neither a PDF, a picture, a ZIP file nor a .shnf file.');
  return Object.assign(await pictures(read, lanes), { kind: read.length > 1 ? 'pictures' : 'picture', file: read[0].file, skipped, bytes: read.reduce((n, f) => n + f.size, 0) }); // of the files that are read
}

async function pdf_reader() {
  const pdf = await import('./pdfjs/pdf.min.mjs'), at = name => new URL(`./pdfjs/${name}/`, import.meta.url).href;
  pdf.GlobalWorkerOptions.workerSrc = new URL('./pdfjs/pdf.worker.min.mjs', import.meta.url).href;
  return { pdf, read: (data, worker) => pdf.getDocument({ data, worker, wasmUrl: at('wasm'), standardFontDataUrl: at('standard_fonts'), cMapUrl: at('cmaps'), cMapPacked: true, iccUrl: at('iccs'), isEvalSupported: false }).promise };
}

async function read_pdf(file, lanes) {
  const { pdf, read: start } = await pdf_reader();
  Pdf.ops = pdf.OPS, Pdf.turn = pdf.Util.transform;
  // One reader takes a page at a time, so there are several. Each holds the file.
  const data = await file.arrayBuffer(), readers = file.size > 1e8 ? 1 : lanes;
  const workers = [], read = () => start(data.slice(0), workers[workers.push(new pdf.PDFWorker()) - 1]);
  try {
    const first = await read();
    return new Pdf([first, ...await Promise.all(Array.from({ length: Math.min(readers, first.numPages) - 1 }, read))], workers);
  } catch (error) {
    workers.forEach(w => w.destroy());
    throw error;
  }
}

class Pdf {
  constructor(readers, workers) { this.readers = readers, this.workers = workers, this.count = readers[0].numPages; }

  reader(i) { return this.readers[i % this.readers.length]; }

  // That of the largest picture of most pages, as the command does it.
  async resolution(count) {
    const found = [];
    let area = 0;
    for (let i = 0; i < count; ++i) {
      const view = (await this.readers[0].getPage(i + 1)).getViewport({ scale: 1 / 72 });
      area = Math.max(area, view.width * view.height);
    }
    await Promise.all([...new Set([0, 1, 2, 3, 4].map(k => Math.floor(k * (count - 1) / 4)))].map(async (i, k) => {
      const page = await this.reader(k).getPage(i + 1), { fnArray, argsArray } = await page.getOperatorList(), o = Pdf.ops;
      let at = [1, 0, 0, 1, 0, 0], best = [0, 0];
      const held = [];
      fnArray.forEach((fn, k) => {
        const a = argsArray[k];
        if (fn === o.save) held.push(at);
        else if (fn === o.restore) at = held.pop() ?? at;
        else if (fn === o.transform) at = Pdf.turn(at, a);
        else if (fn === o.paintFormXObjectBegin) held.push(at), at = a[0] ? Pdf.turn(at, a[0]) : at;
        else if (fn === o.paintFormXObjectEnd) at = held.pop() ?? at;
        else if (fn === o.paintImageXObject || fn === o.paintImageMaskXObject || fn === o.paintInlineImageXObject) {
          const width = fn === o.paintImageXObject ? a[1] : a[0].width, height = fn === o.paintImageXObject ? a[2] : a[0].height;
          if (width * height > best[0]) best = [width * height, width * 72 / Math.hypot(at[0], at[1])];
        }
      });
      if (best[0]) found.push(best[1]);
      page.cleanup();
    }));
    found.sort((a, b) => a - b);
    return clamped(found[found.length >> 1] ?? 300, area);
  }

  async page(i, ppi) {
    const page = await this.reader(i).getPage(i + 1), viewport = page.getViewport({ scale: ppi / 72 });
    const { canvas, pen } = canvas_for(Math.round(viewport.width), Math.round(viewport.height));
    await page.render({ canvas, canvasContext: pen, viewport }).promise;
    page.cleanup();
    return canvas;
  }

  // Those that this class made are not ended with the document.
  async close() {
    await Promise.allSettled(this.readers.map(r => r.loadingTask.destroy()));
    this.workers.forEach(w => w.destroy());
  }
}

// <list>: name and open() of each file.
async function pictures(list, lanes) {
  const workers = [], free = [];
  let reader;
  // A small PDF, drawn with a pixel for each of its own.
  const drawn = async ({ width, height, data }) => {
    reader ??= pdf_reader();
    const { pdf, read } = await reader, worker = free.pop() ?? workers[workers.push(new pdf.PDFWorker()) - 1];
    try {
      const file = await read(data, worker);
      try {
        const page = await file.getPage(1), { canvas, pen } = canvas_for(width, height), { fnArray } = await page.getOperatorList();
        if (!fnArray.some(fn => fn === pdf.OPS.paintImageXObject || fn === pdf.OPS.paintImageMaskXObject || fn === pdf.OPS.paintInlineImageXObject)) throw Error('is damaged');
        await page.render({ canvas, canvasContext: pen, viewport: page.getViewport({ scale: 1 }) }).promise;
        return canvas;
      } finally {
        await file.loadingTask.destroy();
      }
    } finally {
      free.push(worker);
    }
  };
  const load = async i => {
    const { name, open } = list[i], blob = await open(), kind = await kind_of(blob);
    try {
      if (kind !== 'jp2' && kind !== 'tiff') {
        const image = await createImageBitmap(blob).catch(() => { throw Error('cannot be opened by your browser'); });
        const own = resolution(new Uint8Array(await blob.slice(0, 1 << 20).arrayBuffer()), kind);
        return [{ width: image.width, height: image.height, own, draw: async () => image, drop: () => image.close() }];
      }
      const data = new Uint8Array(await blob.arrayBuffer());
      if (kind === 'jp2') { const page = pdf_of_jp2(data); return [{ ...page, own: resolution(data, kind), draw: () => drawn(page) }]; }
      return tiff_pages(data).map(t => { const page = pdf_of_tiff(data, t); return { ...page, own: tiff_resolution(t), draw: () => drawn(page) }; });
    } catch (error) {
      throw Error(`${name} ${/^(is|cannot) /.test(error.message) ? error.message : 'is damaged'}${/[.]$/.test(error.message) ? '' : '.'}`);
    }
  };
  // Only TIFF files have several pages, so only they are opened before their turn.
  const places = [];
  for (let i = 0; i < list.length; ++i) {
    const parts = list[i].kind === 'tiff' ? (await load(i)).length : 1;
    for (let part = 0; part < parts; ++part) places.push([i, part]);
  }
  if (!places.length) throw Error('This file holds no pages.');
  const close = () => workers.forEach(w => w.destroy()), first = (await load(0))[0];
  first.drop?.();
  // Pictures seldom say how large the page was. A page of a book is about 9 inches high.
  const guess = Math.max(50, Math.round(Math.max(first.width, first.height) / 9 / 50) * 50), own = first.own ?? [guess, guess];
  const inches = first.width / own[0] * first.height / own[1];
  return {
    count: places.length, guessed: !first.own,
    resolution: async () => clamped(Math.max(...own), inches),
    page: async (i, ppi) => {
      const [file, part] = places[i], page = (await load(file))[part], [x, y] = page.own ?? own, image = await page.draw();
      let width = page.width * ppi / x, height = page.height * ppi / y;
      if (Math.abs(ppi / x - 1) <= .01 && Math.abs(ppi / y - 1) <= .01) width = page.width, height = page.height;
      const scale = Math.min(1, Math.sqrt(MOST / (width * height))), { canvas, pen } = canvas_for(Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale)));
      pen.imageSmoothingQuality = 'high', pen.drawImage(image, 0, 0, canvas.width, canvas.height), page.drop?.();
      return canvas;
    },
    close,
  };
}
