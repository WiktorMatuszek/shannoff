// check.mjs <address>: what a visitor does, and what goes wrong. CHROMIUM names the browser, SHOTS a directory for pictures.
import { chromium } from 'playwright-core'; import { readFileSync } from 'fs'; import { crc32 } from 'zlib';
const [,, U, S = new URL('./site/', import.meta.url).pathname] = process.argv, exe = process.env.CHROMIUM, T = process.env.SHOTS;
let bad = 0;
const b = await chromium.launch({ ...(exe && { executablePath: exe }), args: ['--no-sandbox'] }), p = await b.newPage({ viewport: { width: 1440, height: 900 } }), outside = [];
p.on('pageerror', e => { bad++; console.log('PAGE ERROR', e.message); }); p.on('request', r => { if (!r.url().startsWith(new URL(U).origin + '/') && !/^(blob:|data:)/.test(r.url())) outside.push(r.url()); });
const ok = (n, v) => { if (!v) bad++; console.log(v ? 'ok  ' : 'FAIL', n); }, text = s => p.textContent(s), idle = () => p.waitForFunction(() => document.querySelector('#work').hidden, null, { timeout: 60000 });
await p.goto(U); await p.waitForSelector('#case button');
const sample = await text('#bars');
const drop = (files) => p.evaluate(files => { const d = new DataTransfer(); for (const [n, t, a] of files) d.items.add(new File([Uint8Array.from(atob(a), c => c.charCodeAt(0))], n, { type: t })); document.body.dispatchEvent(new DragEvent('dragenter', { dataTransfer: d, bubbles: true, cancelable: true })); const over = document.body.classList.contains('over'); document.body.dispatchEvent(new DragEvent('drop', { dataTransfer: d, bubbles: true, cancelable: true })); return over && !document.body.classList.contains('over'); }, files);
// A colour file as encode_press writes it, with nothing but the ink in it.
const colour_file = shn => { const mask = shn.subarray(11), n = 10, head = Buffer.alloc(8 + 4 * n + 20); head.write('PRS1'), head.writeUInt16LE(n, 4), head.writeUInt16LE(500, 6), head.writeUInt32LE(mask.length, 8 + 4 * n); const start = Buffer.from(shn.subarray(0, 7)), rest = Buffer.concat([head, mask]), sum = Buffer.alloc(4); start[4] = 1, sum.writeUInt32LE(crc32(Buffer.concat([start, rest]))); return Buffer.concat([start, sum, rest]); };
const f = (n, t, x) => [n, t, Buffer.from(x).toString('base64')];
await p.mouse.click(400, 260); await p.waitForTimeout(300); ok('a click zooms in', await p.getAttribute('#zoom', 'aria-pressed') == 'true'); if (T) await p.screenshot({ path: `${T}/near.png` });
await p.mouse.move(400, 300); await p.mouse.down(); await p.mouse.move(400, 200, { steps: 3 }); await p.mouse.up(); ok('a drag does not zoom out', await p.getAttribute('#zoom', 'aria-pressed') == 'true'); await p.click('#zoom');
await p.mouse.move(600, 300); await p.mouse.down(); await p.mouse.move(700, 300, { steps: 4 }); await p.mouse.up(); await p.waitForTimeout(100); ok('a drag moves the divider', +await p.getAttribute('#view', 'aria-valuenow') > 80);
await p.focus('#view'); await p.keyboard.press('ArrowLeft'); await p.waitForTimeout(100); await p.click('#next'); await p.click('#next'); ok('pages turn', await p.inputValue('#page') == '3' && await text('#pages') == '10');
const shn = readFileSync(S + 'sample.shnf');
ok('the page says let go', await drop([f('mine.shnf', '', shn)])); await idle(); await p.waitForTimeout(300); ok('.shnf opens', (await text('#what')).startsWith('mine.shnf, 10 pages at 500')); ok('no scan, no tag', await p.isHidden('#tag-left'));
await drop([f('old.shn', '', shn)]); await idle(); ok('the old name .shn opens too', (await text('#what')).startsWith('old.shn, 10 pages'));
await drop([f('book.bin', 'application/octet-stream', shn)]); await idle(); ok('.shnf opens under any name, from page 1', (await text('#what')).startsWith('book.bin, 10 pages') && await p.inputValue('#page') == '1'); ok('it need not be saved again', await p.isHidden('#save-shn'));
{ await p.evaluate(() => { window.told = []; new MutationObserver(() => told.push(document.querySelector('#doing').textContent)).observe(document.querySelector('#doing'), { childList: true, characterData: true, subtree: true }); });
  await drop([f('book.bin', '', shn)]); await idle(); const told = (await p.evaluate(() => told)).map(t => t.match(/^Opening page (\d+) of 10$/)?.[1]).filter(Boolean).map(Number); ok('opening tells each page once', told.join() === '1,2,3,4,5,6,7,8,9,10'); }
await p.fill('#page', '7'); await p.press('#page', 'Enter'); ok('a page is gone to', await p.inputValue('#page') == '7' && await p.isEnabled('#next')); await p.fill('#page', '99'); await p.press('#page', 'Enter'); ok('and not beyond the last', await p.inputValue('#page') == '10' && await p.isDisabled('#next'));
const colour = colour_file(shn); await drop([f('colour.shnf', '', colour)]); await idle(); ok('the ink of a colour file opens', (await text('#what')).startsWith('colour.shnf, 10 pages at 500') && /in colour/.test(await text('#fine')));
{ const [d] = await Promise.all([p.waitForEvent('download'), p.click('#save-pdf')]); ok('and is saved as PDF', d.suggestedFilename() === 'colour-packed.pdf' && readFileSync(await d.path()).subarray(0, 5).toString() === '%PDF-'); }
{ const start = Buffer.from(shn.subarray(0, 7)), rest = Buffer.from('PRS1\x0a\0'), sum = Buffer.alloc(4); start[4] = 1, sum.writeUInt32LE(crc32(Buffer.concat([start, rest]))); await drop([f('short.shnf', '', Buffer.concat([start, sum, rest]))]); await idle(); ok('a colour file with nothing in it is told', /damaged/.test(await text('#error'))); }
const cut = colour.subarray(0, 200); await drop([f('cut.shnf', '', cut)]); await idle(); ok('half a colour file is told', /damaged/.test(await text('#error')));
await drop([f('old.shn', '', shn)]); await idle();
const hurt = Buffer.from(shn); hurt[9000] ^= 1; await drop([f('hurt.shnf', '', hurt)]); await idle(); ok('damage is told: ' + await text('#error'), /damaged/.test(await text('#error'))); ok('the last book stays', (await text('#what')).startsWith('old.shn'));
await drop([f('a.txt', 'text/plain', 'hello')]); await idle(); ok('text is told: ' + await text('#error'), /neither/.test(await text('#error')));
await drop([f('a.pdf', 'application/pdf', 'hello')]); await idle(); ok('a broken PDF is told: ' + await text('#error'), (await text('#error')).length > 5);
const pdf = readFileSync(S + 'sample.pdf'); await drop([f('stop.pdf', 'application/pdf', pdf)]); await p.waitForSelector('#work:not([hidden])'); await p.waitForTimeout(700); await p.click('#stop'); await idle(); ok('stop goes back', (await text('#what')).startsWith('old.shn') && await p.isHidden('#error'));
await drop([f('p2.jpg', 'image/jpeg', readFileSync(S + 'sample/2.jpg')), f('p10.jpg', 'image/jpeg', readFileSync(S + 'sample/10.jpg'))]); await idle(); ok('pictures: ' + await text('#what') + ' ' + await text('#big'), /2 pages/.test(await text('#what'))); await p.waitForTimeout(500); if (T) await p.screenshot({ path: `${T}/pics.png` });
// Another file during a run, and that one fails: back to the last finished book, not to a half of one.
const before = await text('#what'); await drop([f('half.pdf', 'application/pdf', pdf)]); await p.waitForTimeout(900); await drop([f('b.txt', 'text/plain', 'no')]); await idle();
ok('a failure during a run goes back to the finished book', await text('#what') === before && /neither/.test(await text('#error')) && +(await text('#big')).split(' ')[0] > 1);
await drop([f('whole.pdf', 'application/pdf', pdf)]); await idle(); await p.waitForFunction(() => !document.querySelector('#bars .wait'), null, { timeout: 60000 }); await p.waitForTimeout(500);
ok('a PDF is packed: ' + await text('#big'), (await text('#what')).startsWith('whole.pdf, 10 pages at 500')); ok('the sizes told for the sample are those of a run', await text('#bars') === sample); ok(`no worker is left, ${p.workers().length}`, !p.workers().length);
const [q] = await Promise.all([p.waitForEvent('download'), p.click('#save-pdf')]); ok('a PDF is saved', readFileSync(await q.path()).subarray(0, 5).toString() === '%PDF-');

await p.setInputFiles('#file', { name: 'busy.pdf', mimeType: 'application/pdf', buffer: pdf }); await p.waitForTimeout(150); await p.click('#stop'); await idle(); await p.waitForTimeout(3000); ok(`stopped while opening, no worker is left, ${p.workers().length}`, !p.workers().length);
await p.setInputFiles('#file', { name: 'busy.pdf', mimeType: 'application/pdf', buffer: pdf }); await p.waitForTimeout(2500); if (T) await p.screenshot({ path: `${T}/busy.png` }); await p.click('#stop'); await idle();

// A finger drags the divider sideways and scrolls the page up and down.
const phone = await b.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }), q2 = await phone.newPage(), hand = await phone.newCDPSession(q2);
await q2.goto(U); await q2.waitForSelector('#case button');
const swipe = async (x, y, dx, dy) => { const at = (type, k) => hand.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x: x + dx * k, y: y + dy * k }] }); await at('touchStart', 0); for (let k = 1; k <= 10; k++) await at('touchMove', k / 10), await q2.waitForTimeout(16); await at('touchEnd'); await q2.waitForTimeout(400); };
const value = () => q2.getAttribute('#view', 'aria-valuenow'), down = () => q2.evaluate(() => scrollY);
await swipe(195, 520, 90, 0); ok(`a finger moves the divider, ${await value()}`, +await value() > 60 && await down() === 0);
await swipe(100, 600, 0, -250); ok(`a finger scrolls over the page, ${await down()}`, await down() > 100);
await phone.close();

// Without the headers there is no shared memory: say so.
const bare = await b.newPage(); await bare.route(U, async route => { const r = await route.fetch(), h = r.headers(); delete h['cross-origin-opener-policy'], delete h['cross-origin-embedder-policy']; await route.fulfill({ response: r, headers: h }); });
await bare.goto(U); await bare.waitForTimeout(1000); ok('no shared memory is told', /shared memory/.test(await bare.textContent('#error'))); await bare.close();
ok('nothing leaves the computer', !outside.length); console.log(bad ? 'BAD ' + bad : 'ALL GOOD'); await b.close();
