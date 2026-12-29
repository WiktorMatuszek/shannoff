// formats.mjs <address> <directory>: drops each file of tests/web_formats.py on the page and saves what comes out. CHROMIUM names the browser.
import { chromium } from 'playwright-core'; import { mkdirSync, readdirSync, readFileSync } from 'fs';
const [,, address, dir] = process.argv, exe = process.env.CHROMIUM;
const browser = await chromium.launch({ ...(exe && { executablePath: exe }), args: ['--no-sandbox'] });
mkdirSync(`${dir}/out`, { recursive: true });
let bad = 0;
const files = readdirSync(dir, { withFileTypes: true }).filter(e => e.isFile()).map(e => e.name), refused = readdirSync(`${dir}/refused`).map(n => `refused/${n}`), left = [...files, ...refused];
const lane = async () => {
  const page = await browser.newPage();
  page.on('pageerror', e => { bad++, console.log('PAGE ERROR', e.message); });
  await page.goto(address), await page.waitForSelector('#case button');
  for (let name; (name = left.shift());) {
    await page.setInputFiles('#file', { name: name.split('/').pop(), mimeType: '', buffer: readFileSync(`${dir}/${name}`) }); // no type, as from many systems
    await page.waitForTimeout(100), await page.waitForFunction(() => document.querySelector('#work').hidden, null, { timeout: 120000 });
    const error = await page.isHidden('#error') ? '' : await page.textContent('#error');
    if (name.startsWith('refused/')) { if (!error) bad++; console.log(error ? 'ok  ' : 'FAIL', name, error); continue; }
    if (error) { bad++, console.log('FAIL', name, error); continue; }
    const [got] = await Promise.all([page.waitForEvent('download'), page.click('#save-shn')]);
    await got.saveAs(`${dir}/out/${name}.shnf`), console.log('ok  ', name, await page.textContent('#what'));
  }
  await page.close();
};
await Promise.all([lane(), lane(), lane()]);
await browser.close(), console.log(bad ? `BAD ${bad}` : 'ALL GOOD');
