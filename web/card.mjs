// card.mjs <address> <pdf>: the file is the same with the graphics card, without it, and with a card that stops answering.
// The computer needs one. CHROMIUM names the browser.
import { chromium } from 'playwright-core';
import { readFileSync } from 'node:fs';
const [,, address, pdf] = process.argv, exe = process.env.CHROMIUM;
const card = ['--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'];
const browser = await chromium.launch({ ...(exe && { executablePath: exe }), args: ['--no-sandbox', '--enable-unsafe-webgpu', ...card] });
const pack = async (query, silent) => {
  const context = await browser.newContext(), page = await context.newPage();
  // It says that it is there, and then takes every job without a word.
  if (silent) await context.route('**/engine.js', async route => {
    const response = await route.fetch(), text = await response.text(), worker = "URL.createObjectURL(new Blob([\"onmessage = () => {}; postMessage({ name: 'silent' });\"], { type: 'text/javascript' }))";
    if (!text.includes("new URL('./gpu-worker.js', import.meta.url)")) throw Error('engine.js starts the card in another way now');
    await route.fulfill({ response, body: text.replace("new URL('./gpu-worker.js', import.meta.url)", worker) });
  });
  await page.goto(address + query);
  await page.waitForSelector('#case button');
  const start = Date.now();
  await page.setInputFiles('#file', { name: 'a.pdf', mimeType: 'application/pdf', buffer: readFileSync(pdf) });
  await page.waitForFunction(() => document.querySelector('#work').hidden, null, { timeout: 100000 });
  const seconds = (Date.now() - start) / 1000, said = await page.textContent('#fine') + await page.textContent('#error');
  const [file] = await Promise.all([page.waitForEvent('download'), page.click('#save-shn')]), bytes = readFileSync(await file.path());
  await context.close();
  console.log(silent ? 'silent card' : query, bytes.length, 'bytes', seconds, 's', said.match(/Packed in.*/)?.[0] ?? said);
  return { bytes, card: /graphics card/.test(said) };
};
const [on, off, silent] = await Promise.all([pack('?gpu&threads=2'), pack('?nogpu&threads=2'), pack('?gpu&threads=2', true)]);
const good = on.card && !off.card && !silent.card && on.bytes.equals(off.bytes) && silent.bytes.equals(off.bytes);
console.log(good ? 'SAME' : 'DIFFERENT, or the card was not used');
await browser.close();
process.exit(good ? 0 : 1);
