// Pictures of pages: what they are, how they say their resolution, and how to take them out of a ZIP
// file. JPEG 2000 and TIFF, which browsers cannot open, are put into a PDF of one page for pdf.js.

const text = (d, at, size) => String.fromCharCode(...d.subarray(at, at + size));
const big = (d, at, bytes) => { let out = 0; for (let i = 0; i < bytes; ++i) out = out * 256 + (d[at + i] ?? 0); return out; };

// By the first bytes. Names are often wrong. '' is no picture. The list is that of tools/shannoff/pictures.h.
export function kind_by(d) {
  const is = (at, what) => text(d, at, what.length) === what;
  if (is(0, 'PK\x03\x04') || is(0, 'PK\x05\x06')) return 'zip';
  if (text(d, 0, 1024).includes('%PDF-')) return 'pdf';
  if (is(0, 'AT&TFORM')) return 'djvu';
  if (is(0, 'Rar!') || is(0, '7z\xBC\xAF') || is(257, 'ustar') || is(0, '\x1F\x8B') || is(0, 'BZh') || is(0, '\xFD7zXZ') || is(0, '\x28\xB5\x2F\xFD')) return 'archive';
  if (is(0, '\0\0\0\x0CjP  ') || is(0, '\xFF\x4F\xFF\x51')) return 'jp2';
  if (is(0, 'II*\0') || is(0, 'MM\0*') || is(0, 'II+\0') || is(0, 'MM\0+')) return 'tiff';
  if (is(0, '\xFF\xD8\xFF')) return 'jpeg';
  if (is(0, '\x89PNG')) return 'png';
  if (/^P[1-6]\s/.test(text(d, 0, 3))) return 'pnm';
  return is(0, 'GIF8') || is(0, 'BM') && is(6, '\0\0\0\0') || is(8, 'WEBP') || is(4, 'ftyp') || is(0, '\xFF\x0A') || is(0, '\0\0\0\x0CJXL ') ? 'other' : '';
}

export const kind_of = async file => kind_by(new Uint8Array(await file.slice(0, 1024).arrayBuffer())) || (file.type.startsWith('image/') ? 'other' : '');

// page2 before page10, in the same order as the command.
export function natural(a, b) {
  const [x, y] = [a, b].map(s => new TextEncoder().encode(s)), digit = c => c >= 48 && c <= 57, lower = c => c >= 65 && c <= 90 ? c + 32 : c;
  let i = 0, k = 0;
  while (i < x.length && k < y.length) {
    if (digit(x[i]) && digit(y[k])) {
      const number = (of, from) => { while (of[from] === 48) ++from; let to = from; while (digit(of[to])) ++to; return [String.fromCharCode(...of.subarray(from, to)), to]; };
      const [left, after] = number(x, i), [right, next] = number(y, k);
      if (left !== right) return left.length - right.length || (left < right ? -1 : 1);
      i = after, k = next;
    } else {
      const left = lower(x[i++]), right = lower(y[k++]);
      if (left !== right) return left - right;
    }
  }
  if (x.length - i !== y.length - k) return x.length - i - (y.length - k);
  const at = x.findIndex((c, n) => c !== y[n]);
  return at < 0 ? x.length - y.length : at < y.length ? x[at] - y[at] : 1;
}

export const by_name = (a, b) => natural(a.name, b.name);

// What systems leave behind, and nobody sees.
export const hidden = name => /(^|\/)\.[^/]*$|\/$|^__MACOSX\//.test(name);

// ---- ZIP: the list at its end is read, and each picture when its turn comes ----

const LARGEST = 1e9; // bytes of one picture

const TABLE = Uint32Array.from({ length: 256 }, (_, n) => { for (let i = 0; i < 8; ++i) n = n & 1 ? 0xEDB88320 ^ n >>> 1 : n >>> 1; return n; });
const crc32 = (d, crc) => { for (let i = 0; i < d.length; ++i) crc = TABLE[(crc ^ d[i]) & 255] ^ crc >>> 8; return crc; };

export async function unzip(file) {
  const bytes = async (from, to) => new Uint8Array(await file.slice(from, to).arrayBuffer());
  const small = (d, at, size) => { let out = 0; for (let i = size; i--;) out = out * 256 + (d[at + i] ?? 0); return out; };
  const from = Math.max(0, file.size - 66000), tail = await bytes(from, file.size), bad = () => Error('This ZIP file is damaged.');
  let end = tail.length - 22;
  while (end >= 0 && small(tail, end, 4) !== 0x06054B50) --end;
  if (end < 0) throw bad();
  let count = small(tail, end + 10, 2), size = small(tail, end + 12, 4), start = small(tail, end + 16, 4);
  if (end >= 20 && small(tail, end - 20, 4) === 0x07064B50) { // more than 4 GB, or many files
    const at = small(tail, end - 12, 8), more = await bytes(at, at + 56);
    if (small(more, 0, 4) !== 0x06064B50) throw bad();
    count = small(more, 32, 8), size = small(more, 40, 8), start = small(more, 48, 8);
  }
  if (start + size > file.size) throw bad();
  const list = await bytes(start, start + size), out = [];
  for (let at = 0, i = 0; i < count; ++i) {
    if (small(list, at, 4) !== 0x02014B50) throw bad();
    const flags = small(list, at + 8, 2), method = small(list, at + 10, 2), named = small(list, at + 28, 2), extra = small(list, at + 30, 2);
    let packed = small(list, at + 20, 4), full = small(list, at + 24, 4), place = small(list, at + 42, 4);
    const sum = small(list, at + 16, 4);
    const name = new TextDecoder().decode(list.subarray(at + 46, at + 46 + named));
    if (/^(META-INF\/(container|manifest)\.xml|\[Content_Types\]\.xml)$/.test(name)) throw Error('This is an e-book or an office file, not a scan.');
    for (let k = at + 46 + named, stop = k + extra; k + 4 <= stop; k += 4 + small(list, k + 2, 2))
      if (small(list, k, 2) === 1) {
        let v = k + 4;
        if (full === 0xFFFFFFFF) full = small(list, v, 8), v += 8;
        if (packed === 0xFFFFFFFF) packed = small(list, v, 8), v += 8;
        if (place === 0xFFFFFFFF) place = small(list, v, 8);
      }
    at += 46 + named + extra + small(list, at + 32, 2);
    if (hidden(name) || !full) continue;
    if (flags & 1) throw Error('This ZIP file is locked with a password.');
    if (method && method !== 8) throw Error('This ZIP file is packed in a way that the page cannot read.');
    if (full > LARGEST) throw Error(`${name} is too large for this page. The command can.`);
    // The file as it was before packing, or its first <most> bytes.
    const read = async (most = Infinity) => {
      const head = await bytes(place, place + 30), from = place + 30 + small(head, 26, 2) + small(head, 28, 2), part = file.slice(from, from + packed);
      const reader = (method ? part.stream().pipeThrough(new DecompressionStream('deflate-raw')) : part.stream()).getReader(), parts = [];
      let size = 0, crc = -1;
      try {
        for (let next; size < most && !(next = await reader.read()).done;) {
          if ((size += next.value.length) > full) throw bad();
          crc = crc32(next.value, crc), parts.push(next.value);
        }
      } catch { throw bad(); }
      if (size < most ? size !== full || ~crc >>> 0 !== sum : (reader.cancel().catch(() => {}), false)) throw bad();
      return new Blob(parts);
    };
    out.push({ name, open: read, head: async () => new Uint8Array(await (await read(Math.min(1024, full))).slice(0, 1024).arrayBuffer()) });
  }
  return out.sort(by_name);
}

// ---- how many pixels to the inch ----

const SCREEN = 100; // up to here a file states a default and not the resolution of a scan
const said = (across, down) => across > SCREEN && down > SCREEN && across < 10000 && down < 10000 ? [across, down] : null;

export function resolution(d, kind) {
  let out = null;
  if (kind === 'png') {
    for (let at = 8; at + 12 <= d.length && text(d, at + 4, 4) !== 'IDAT'; at += 12 + big(d, at, 4))
      if (text(d, at + 4, 4) === 'pHYs' && d[at + 16] === 1) out = said(big(d, at + 8, 4) * .0254, big(d, at + 12, 4) * .0254);
  } else if (kind === 'jpeg') {
    for (let at = 2; at + 9 < d.length && d[at] === 0xFF && d[at + 1] !== 0xDA; at += 2 + big(d, at + 2, 2)) {
      if (d[at + 1] === 0xE0 && text(d, at + 4, 4) === 'JFIF' && d[at + 11]) { const unit = d[at + 11] === 2 ? 2.54 : 1; out = said(big(d, at + 12, 2) * unit, big(d, at + 14, 2) * unit) ?? out; }
      if (d[at + 1] === 0xE1 && text(d, at + 4, 4) === 'Exif') try { const [first] = directories(d.slice(at + 10, at + 2 + big(d, at + 2, 2))); out = density(first) ?? out; } catch {}
    }
  } else if (kind === 'jp2') {
    const boxes = (at, end, depth) => {
      while (at + 8 <= end) {
        let size = big(d, at, 4);
        const type = text(d, at + 4, 4), value = (n, e) => big(d, at + n, 2) / big(d, at + n + 2, 2) * 10 ** (d[at + e] << 24 >> 24) * .0254;
        if (size === 1 || type === 'jp2c') return;
        if (size < 8 || at + size > end) size = end - at;
        if (depth < 2 && (type === 'jp2h' || type === 'res ')) boxes(at + 8, at + size, depth + 1);
        if (size >= 18 && (type === 'resc' || type === 'resd' && !out)) out = said(value(12, 17), value(8, 16)) ?? out; // down comes first in the file
        at += size;
      }
    };
    boxes(0, d.length, 0);
  }
  return out;
}

// ---- TIFF ----

const SIZES = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8 };

// The tags of each page of a file.
function directories(d) {
  const view = new DataView(d.buffer, d.byteOffset, d.byteLength), little = d[0] === 0x49, large = view.getUint16(2, little) === 43;
  const long = at => Number(view.getBigUint64(at, little)), whole = (at, size) => size === 1 ? d[at] : size === 2 ? view.getUint16(at, little) : size === 4 ? view.getUint32(at, little) : long(at);
  const out = [], seen = new Set();
  for (let at = large ? long(8) : view.getUint32(4, little); at && !seen.has(at) && at < d.length;) {
    seen.add(at);
    const tags = { little }, count = large ? long(at) : view.getUint16(at, little), step = large ? 20 : 12;
    at += large ? 8 : 2;
    for (let i = 0; i < count; ++i, at += step) {
      const type = view.getUint16(at + 2, little), n = large ? long(at + 4) : view.getUint32(at + 4, little), size = SIZES[type] ?? 1, room = large ? 8 : 4;
      const place = n * size <= room ? at + (large ? 12 : 8) : large ? long(at + 12) : view.getUint32(at + 8, little);
      if (place + n * size > d.length) continue;
      tags[view.getUint16(at, little)] = type === 7 || type === 1 ? d.subarray(place, place + n) : Array.from({ length: n }, (_, k) => type === 5 ? view.getUint32(place + 8 * k, little) / view.getUint32(place + 8 * k + 4, little) : whole(place + size * k, size));
    }
    out.push(tags);
    at = large ? long(at) : view.getUint32(at, little);
  }
  return out;
}

const density = t => { const unit = t[296]?.[0] ?? 2; return unit === 1 ? null : said((t[282]?.[0] ?? 0) * (unit === 3 ? 2.54 : 1), (t[283]?.[0] ?? 0) * (unit === 3 ? 2.54 : 1)); };

export const tiff_pages = d => directories(d).filter(t => t[256] && t[257] && !((t[254]?.[0] ?? 0) & 5)); // a preview is no page

const REVERSED = Uint8Array.from({ length: 256 }, (_, v) => { let out = 0; for (let i = 0; i < 8; ++i) out |= (v >> i & 1) << 7 - i; return out; });

// ---- a PDF of one page for one picture, a unit to the pixel ----

function pdf_of(width, height, turn, images, mix, mirrored = false) {
  const parts = [], places = [0], pen = new TextEncoder(), ascii = s => Uint8Array.from(s, c => c.charCodeAt(0));
  let at = 0;
  const put = x => { const bytes = typeof x === 'string' ? ascii(x) : x; parts.push(bytes), at += bytes.length; };
  const object = (head, data) => { places.push(at), put(`${places.length - 1} 0 obj\n`), data ? (put(`<<${head}/Length ${data.length}>>stream\n`), put(data), put('\nendstream')) : put(head), put('\nendobj\n'); };
  put('%PDF-1.7\n');
  object('<</Type/Catalog/Pages 2 0 R>>'), object('<</Type/Pages/Count 1/Kids[3 0 R]>>');
  object(`<</Type/Page/Parent 2 0 R/MediaBox[0 0 ${width} ${height}]/Rotate ${turn}/Contents 4 0 R/Resources<</XObject<<${images.map((_, i) => `/I${i} ${i + 5} 0 R`).join('')}>>>>>>`);
  object('', pen.encode((mirrored ? `-1 0 0 1 ${width} 0 cm\n` : '') + images.map((m, i) => `q ${m.width} 0 0 ${m.height} ${m.left} ${height - m.top - m.height} cm /I${i} Do Q\n`).join('')));
  for (const m of images) object(`/Type/XObject/Subtype/Image/Width ${m.width}/Height ${m.height}${m.head}`, m.data);
  if (mix) object(mix.head, mix.data);
  const start = at;
  put(`xref\n0 ${places.length}\n0000000000 65535 f \n${places.slice(1).map(p => `${String(p).padStart(10, '0')} 00000 n \n`).join('')}trailer<</Size ${places.length}/Root 1 0 R>>\nstartxref\n${start}\n%%EOF\n`);
  const out = new Uint8Array(at);
  parts.reduce((n, p) => (out.set(p, n), n + p.length), 0);
  return out;
}

export function pdf_of_jp2(d) {
  let width = 0, height = 0;
  for (let i = 0; i + 60 < d.length; ++i) // the header of the picture itself
    if (d[i] === 0xFF && d[i + 1] === 0x4F && d[i + 2] === 0xFF && d[i + 3] === 0x51) { width = big(d, i + 8, 4) - big(d, i + 16, 4), height = big(d, i + 12, 4) - big(d, i + 20, 4); break; }
  if (!(width > 0 && height > 0)) throw Error('is damaged');
  return { width, height, data: pdf_of(width, height, 0, [{ width, height, left: 0, top: 0, head: '/Filter/JPXDecode', data: d }]) };
}

export function pdf_of_tiff(d, t) {
  const one = (tag, usual) => t[tag]?.[0] ?? usual, width = one(256), height = one(257), bits = one(258, 1), kind = one(259, 1), shade = one(262, 1), colours = one(277, 1);
  const cannot = what => { throw Error(`is a TIFF file with ${what}, which this page cannot read. The command can.`); };
  if (one(339, 1) > 1) cannot('numbers that are not whole');
  if (colours > 1 && one(284, 1) === 2) cannot('its colours apart');
  if (![1, 2, 4, 8, 16].includes(bits) || bits === 16 && t.little && kind !== 1) cannot(`${bits} bits`);
  if (![0, 1, 2, 3, 5, 6].includes(shade) || shade === 6 && kind !== 7) cannot('unusual colours');
  const tiled = !!t[322], w = tiled ? one(322) : width, h = tiled ? one(323) : Math.min(one(278, height), height), places = t[324] ?? t[273], sizes = t[325] ?? t[279] ?? [d.length - places[0]], across = Math.ceil(width / w);
  let space = { 1: '/DeviceGray', 3: '/DeviceRGB', 4: '/DeviceCMYK' }[colours] ?? (t[338] ? '' : cannot('unusual colours')), invert = shade === 0;
  let mix = '';
  if (t[338] && kind !== 7) { // on white where it is transparent: a small program for each pixel, with that value last
    const n = colours - 1, how = t[338][0], one = how === 1 ? '1 index sub 1 add' : '1 sub 1 index mul 1 add', last = how === 1 ? 'sub 1 add' : 'exch 1 sub mul 1 add';
    if (t[338].length > 1 || ![1, 3].includes(n) || shade > 2 || how > 2) cannot('unusual colours');
    mix = `{${how === 0 ? 'pop' : n === 1 ? last : `4 -1 roll ${one} 4 1 roll 3 -1 roll ${one} 3 1 roll ${last}`}}`;
    space = `[/DeviceN[${Array.from({ length: colours }, (_, i) => `/C${i}`).join('')}]/${n === 1 ? 'DeviceGray' : 'DeviceRGB'} ${places.length + 5} 0 R]`;
    mix = { head: `/FunctionType 4/Domain[${'0 1 '.repeat(colours)}]/Range[${'0 1 '.repeat(n)}]`, data: new TextEncoder().encode(mix) };
  }
  if (shade === 3) {
    const n = 1 << bits, map = t[320];
    space = `[/Indexed/DeviceRGB ${n - 1}<${Array.from({ length: 3 * n }, (_, i) => (map[Math.floor(i / 3) + n * (i % 3)] >> 8).toString(16).padStart(2, '0')).join('')}>]`;
  }
  const predicted = one(317, 1) === 2 ? `/DecodeParms<</Predictor 2/Colors ${colours}/BitsPerComponent ${bits}/Columns ${w}>>` : one(317, 1) === 1 ? '' : cannot('unusual packing');
  const options = one(292, 0), fax = (k, rows, more = '') => `/Filter/CCITTFaxDecode/DecodeParms<</K ${k}/Columns ${w}/Rows ${rows}${more}>>`;
  const images = places.map((place, i) => {
    const top = Math.floor(i / across) * h, rows = tiled ? h : Math.min(h, height - top);
    let data = d.subarray(place, place + sizes[i]), filter = '';
    if (one(266, 1) === 2) data = data.map(v => REVERSED[v]);
    if (kind === 1) { if (bits === 16 && t.little) data = data.map((_, k) => data[k ^ 1]); }
    else if (kind === 2) filter = fax(0, rows, '/EncodedByteAlign true/EndOfBlock false');
    else if (kind === 3) filter = fax(options & 1 ? 1 : 0, rows, options & 1 ? '/EndOfLine true' : '');
    else if (kind === 4) filter = fax(-1, rows);
    else if (kind === 5) filter = `/Filter/LZWDecode${predicted}`;
    else if (kind === 8 || kind === 32946) filter = `/Filter/FlateDecode${predicted}`;
    else if (kind === 32773) filter = '/Filter/RunLengthDecode';
    else if (kind === 7) {
      filter = `/Filter/DCTDecode/DecodeParms<</ColorTransform ${shade === 6 ? 1 : 0}>>`;
      if (t[347]) { const tables = t[347].subarray(2, t[347].length - 2), all = new Uint8Array(data.length + tables.length); all.set(data.subarray(0, 2)), all.set(tables, 2), all.set(data.subarray(2), 2 + tables.length), data = all; }
    } else cannot('unusual packing');
    // A fax decoder gives 0 for black whatever the file means by it.
    const flip = kind >= 2 && kind <= 4 ? shade === 1 : invert;
    return { width: w, height: rows, left: (i % across) * w, top, data, head: `/ColorSpace${space}/BitsPerComponent ${bits}${flip ? `/Decode[${'1 0 '.repeat(colours - (mix ? 1 : 0))}${mix ? '0 1' : ''}]` : ''}${filter}` };
  });
  const turned = one(274, 1), turn = { 3: 180, 4: 180, 5: 270, 6: 90, 7: 90, 8: 270 }[turned] ?? 0; // left and right change places first in 2, 4, 5 and 7
  return { width: turn % 180 ? height : width, height: turn % 180 ? width : height, data: pdf_of(width, height, turn, images, mix, [2, 4, 5, 7].includes(turned)) };
}

export const tiff_resolution = t => { const out = density(t); return out && t[274]?.[0] >= 5 ? [out[1], out[0]] : out; };
