// Finds the ink of one page after the other.
import load from './codec/page.mjs';

const ready = load();

onmessage = async ({ data: { id, pixels, width, height, ppi, fax } }) => {
  try {
    const m = await ready, bytes = new Uint8Array(pixels), at = m._malloc(bytes.length);
    if (!at) throw Error('Out of memory.');
    m.HEAPU8.set(bytes, at);
    const take = name => m.FS.readFile(name);
    if (fax) {
      m._fax_of(at, width, height), m._free(at);
      postMessage({ id, fax: take('/page.g4') });
      return;
    }
    const opened = m._page(at, width, height, ppi);
    m._free(at);
    const ink = take('/ink.pbm'), scan = take('/page.scan');
    const zip = (await new Response(new Blob([ink]).stream().pipeThrough(new CompressionStream('deflate-raw'))).arrayBuffer()).byteLength;
    postMessage({ id, ink, scan, raw: (width + 7 >> 3) * height, zip, opened, smoothed: !!m._was_smoothed(), fax: take('/page.g4').length, jbig2: take('/page.jb2').length }, [ink.buffer, scan.buffer]);
  } catch (error) {
    postMessage({ id, error: String(error?.message ?? error) });
  }
};
