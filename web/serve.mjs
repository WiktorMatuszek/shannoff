// serve.mjs <directory> [<port>]: the site with the headers of _headers, for a look before it goes out.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';

const [,, root = 'dist', port = 8099] = process.argv;
const kinds = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json', '.svg': 'image/svg+xml', '.jpg': 'image/jpeg', '.pdf': 'application/pdf', '.woff2': 'font/woff2', '.txt': 'text/plain' };
const headers = Object.fromEntries((await readFile(join(root, '_headers'), 'utf8')).split('\n').filter(l => l.startsWith('  ')).map(l => [l.slice(2, l.indexOf(':')), l.slice(l.indexOf(':') + 1).trim()]));

createServer(async (request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url, 'http://x').pathname)), name = path.endsWith('/') ? path + 'index.html' : path;
  try {
    const body = await readFile(join(root, name));
    response.writeHead(200, { ...headers, 'Content-Type': kinds[extname(name)] ?? 'application/octet-stream' }).end(body);
  } catch {
    response.writeHead(404).end();
  }
}).listen(+port, '127.0.0.1');
