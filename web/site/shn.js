// The files: .shnf, the pages and the alphabet that the tools write, and PDF.

const table = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; ++k) n = n & 1 ? 0xEDB88320 ^ (n >>> 1) : n >>> 1;
  return n;
});

function crc(...parts) {
  let sum = ~0;
  for (const part of parts) for (const byte of part) sum = table[(sum ^ byte) & 255] ^ (sum >>> 8);
  return ~sum >>> 0;
}

export function join(parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) out.set(part, at), at += part.length;
  return out;
}

// See the comment on the .shnf file in tools/shannoff/shannoff.cpp.
export function wrap(mask, ppi) {
  const head = Uint8Array.of(83, 72, 78, 52, 0, ppi & 255, ppi >> 8), sum = new Uint8Array(4);
  new DataView(sum.buffer).setUint32(0, crc(head, mask), true);
  return join([head, sum, mask]);
}

export function unwrap(file) {
  if (file.length < 11 || String.fromCharCode(...file.subarray(0, 4)) !== 'SHN4') throw Error('This is not a .shnf file.');
  const mask = file.subarray(11), view = new DataView(file.buffer, file.byteOffset);
  if (crc(file.subarray(0, 7), mask) !== view.getUint32(7, true)) throw Error('This .shnf file is damaged.');
  const ppi = view.getUint16(5, true);
  if (!file[4]) return { mask, ppi };
  // In colour the ink is the first part, behind the sizes of the pages. See encode_press in tools/shannoff/press.h.
  const from = mask.length < 8 ? Infinity : 11 + 8 + 4 * view.getUint16(11 + 4, true) + 20, size = from > file.length ? Infinity : view.getUint32(from - 20, true);
  if (file[4] > 1 || String.fromCharCode(...mask.subarray(0, 4)) !== 'PRS1' || from + size > file.length) throw Error('This .shnf file is damaged.');
  return { mask: file.subarray(from, from + size), ppi, colour: true };
}

// Whether a file is one of ours, whatever it is called.
export const is_ours = async file => await file.slice(0, 4).text() === 'SHN4';

// How many pages a mask says it has: behind its name and one flag, seven bits to a byte.
export function page_count(mask) {
  let count = 0, at = 5, shift = 0, byte;
  do byte = mask[at++], count |= (byte & 127) << shift, shift += 7; while (byte > 127);
  return count;
}

export function read_pbm(file) {
  let at = 3, end = file.indexOf(10, at);
  const [width, height] = String.fromCharCode(...file.subarray(at, end)).split(' ').map(Number);
  return { width, height, bits: file.subarray(end + 1) };
}

// Black ink on nothing.
export function picture_of({ width, height, bits }) {
  const image = new ImageData(width, height), out = new Uint32Array(image.data.buffer), stride = (width + 7) >> 3;
  for (let y = 0; y < height; ++y)
    for (let i = 0; i < stride; ++i) {
      const byte = bits[y * stride + i];
      if (byte) for (let k = 0; k < 8 && i * 8 + k < width; ++k) if (byte & (128 >> k)) out[y * width + i * 8 + k] = 0xFF000000;
    }
  return image;
}

// Shapes, the letters they are variants of, and where each is used.
export function read_alphabet(file) {
  let at = 4;
  const number = () => {
    let value = 0, shift = 0, byte;
    do byte = file[at++], value |= (byte & 127) << shift, shift += 7; while (byte > 127);
    return value;
  };
  const shapes = Array(number()), marks = Array(number());
  for (let i = 0; i < shapes.length; ++i) shapes[i] = { width: number(), height: number(), letter: number(), used: 0 };
  for (let i = 0; i < marks.length; ++i) marks[i] = { page: number(), shape: number(), left: number(), top: number() }, ++shapes[marks[i].shape].used;
  const letters = [];
  for (const s of shapes) {
    s.pixels = file.subarray(at, at += s.width * s.height);
    const letter = letters[s.letter] ??= { used: 0, best: s };
    letter.used += s.used;
    if (s.used > letter.best.used) letter.best = s;
  }
  letters.forEach((letter, i) => letter.number = i);
  return { shapes, marks, letters };
}

// A PDF with one fax-coded picture for each page.
export function make_pdf(pages, ppi) {
  const parts = [], places = [], text = new TextEncoder();
  let size = 0;
  const add = part => { part = typeof part === 'string' ? text.encode(part) : part; parts.push(part), size += part.length; };
  const object = (id, body, data) => {
    places[id] = size;
    add(`${id} 0 obj\n${body}\n`);
    if (data) add('stream\n'), add(data), add('\nendstream\n');
    add('endobj\n');
  };
  add('%PDF-1.4\n%\u00e2\u00e3\n');
  object(1, '<</Type/Catalog/Pages 2 0 R>>');
  object(2, `<</Type/Pages/Count ${pages.length}/Kids[${pages.map((_, i) => `${3 + 3 * i} 0 R`).join(' ')}]>>`);
  pages.forEach(({ width, height, fax }, i) => {
    const id = 3 + 3 * i, w = (width * 72 / ppi).toFixed(3), h = (height * 72 / ppi).toFixed(3), draw = `${w} 0 0 ${h} 0 0 cm /I Do`;
    object(id, `<</Type/Page/Parent 2 0 R/MediaBox[0 0 ${w} ${h}]/Contents ${id + 1} 0 R/Resources<</XObject<</I ${id + 2} 0 R>>>>>>`);
    object(id + 1, `<</Length ${draw.length}>>`, text.encode(draw));
    object(id + 2, `<</Type/XObject/Subtype/Image/Width ${width}/Height ${height}/ColorSpace/DeviceGray/BitsPerComponent 1/Filter/CCITTFaxDecode/DecodeParms<</K -1/Columns ${width}/Rows ${height}>>/Length ${fax.length}>>`, fax);
  });
  const start = size;
  add(`xref\n0 ${places.length}\n0000000000 65535 f \n${places.slice(1).map(p => String(p).padStart(10, '0') + ' 00000 n \n').join('')}trailer\n<</Size ${places.length}/Root 1 0 R>>\nstartxref\n${start}\n%%EOF\n`);
  return join(parts);
}
