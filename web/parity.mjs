// parity.mjs <dist> <directory of keep.sh> <ppi>: from the same grey pages the browser's code finds the same ink as the command.
import { readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
const [,, dist, kept, ppi] = process.argv, m = await (await import(resolve(dist, 'codec/page.mjs'))).default();

// A .scan holds rows of blocks of 32 pixels: a count of bits, then so many planes of the differences to the left.
function grey(file) {
  const width = file.readInt32LE(4), height = file.readInt32LE(8), row = new Uint8Array((width + 31) & ~31), out = new Uint8Array(width * height);
  for (let y = 0, at = 12; y < height; y++) {
    for (let x = 0; x < row.length; x += 32) {
      const bits = file[at++];
      for (let i = 0; i < 32; i++) {
        let v = 0;
        for (let k = bits - 1; k >= 0; k--) v = v * 2 | (file[at + k * 4 + (i >> 3)] >> (i & 7) & 1);
        row[x + i] += (v >> 1) ^ -(v & 1);
      }
      at += 4 * bits;
    }
    out.set(row.subarray(0, width), y * width);
  }
  return { width, height, out };
}
let pages = 0, same = 0;
for (const name of readdirSync(kept).filter(n => n.endsWith('.scan')).sort()) {
  const scan = readFileSync(join(kept, name)), { width, height, out } = grey(scan), at = m._malloc(4 * width * height);
  out.forEach((v, i) => m.HEAPU8.fill(v, at + 4 * i, at + 4 * i + 3));
  m._page(at, width, height, +ppi), m._free(at), pages++;
  same += readFileSync(join(kept, name.replace('scan', 'ink').replace('.scan', '.pbm'))).equals(Buffer.from(m.FS.readFile('/ink.pbm'))) && scan.equals(Buffer.from(m.FS.readFile('/page.scan')));
}
console.log(`${same} of ${pages} pages the same`);
process.exit(pages && same === pages ? 0 : 1);
