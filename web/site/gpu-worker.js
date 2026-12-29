// Places letters on marks on the graphics card, for web/codec/gpu_web.cpp.
//
// The kernels are those of tools/jb2merge/gpu.cu, with 128 bits as four words of 32. The card
// lists candidates, more than needed where they tie. The merger chooses, with or without a card,
// so the file is the same.

const COMMON = /* wgsl */`
const MOST = 0x7fffffffi;
struct Part { base: u32, threads: u32, low: i32, high: i32, room: u32 }
@group(0) @binding(0) var<uniform> part: Part;
@group(0) @binding(1) var<storage, read> data: array<u32>;

struct Letter { width: i32, height: i32, first: u32, ink: vec3i }
struct Mark { width: i32, height: i32, words: i32, core_words: i32, body: u32, core: u32, sums: u32, before: i32, views: i32 }
fn number(at: u32) -> i32 { return bitcast<i32>(data[at]); }
fn letter_of(k: u32) -> Letter {
  let a = data[3] + 6 * k;
  return Letter(number(a), number(a + 1), data[a + 2], vec3i(number(a + 3), number(a + 4), number(a + 5)));
}
fn mark_of(i: u32) -> Mark {
  let a = data[5] + 10 * i;
  return Mark(number(a), number(a + 1), number(a + 2), number(a + 3), data[a + 4], data[a + 5], data[a + 6], number(a + 7), number(a + 8));
}
fn four(at: u32) -> vec4u { return vec4u(data[at], data[at + 1], data[at + 2], data[at + 3]); }
fn letter_body(row: u32) -> vec4u { return four(data[4] + 8 * row); }
fn letter_core(row: u32) -> vec4u { return four(data[4] + 8 * row + 4); }

fn below(n: vec4i) -> vec4u { // the lowest n bits, for n from 0 to 32
  let c = clamp(n, vec4i(0), vec4i(32));
  return select((vec4u(1) << (vec4u(c) & vec4u(31))) - 1, vec4u(0xffffffff), c == vec4i(32));
}
fn columns_of(first: i32, count: i32) -> vec4u {
  let lanes = vec4i(0, 32, 64, 96);
  return below(vec4i(first + count) - lanes) & ~below(vec4i(first) - lanes);
}
fn ink_in(v: vec4u) -> i32 { let c = countOneBits(v); return i32(c.x + c.y + c.z + c.w); }

// 128 columns of a row from column x on.
fn window(bits: u32, words: i32, height: i32, y: i32, x: i32) -> vec4u {
  if (y < 0 || y >= height) { return vec4u(0); }
  let row = bits + u32(y * words) * 2;
  let first = x >> 5;
  let shift = u32(x & 31);
  var w: array<u32, 5>;
  for (var i = 0; i < 5; i++) {
    let k = first + i;
    w[i] = 0;
    if (k >= 0 && k < 2 * words) { w[i] = data[row + u32(k)]; }
  }
  let low = vec4u(w[0], w[1], w[2], w[3]);
  if (shift == 0) { return low; }
  return (low >> vec4u(shift)) | (vec4u(w[1], w[2], w[3], w[4]) << vec4u(32 - shift));
}
fn weigh(sum: i32, differing: i32) -> i32 { return 5 * sum + differing; }
`;

const HITS = /* wgsl */`
struct Hits { count: atomic<u32>, at: array<i32> }
fn put(place: u32, mark: u32, differing: i32, letter: u32, x: i32, dx: i32, dy: i32, sum: i32) {
  if (place >= part.room) { return; }
  let a = 7 * place;
  hits.at[a] = i32(mark); hits.at[a + 1] = differing; hits.at[a + 2] = i32(letter); hits.at[a + 3] = x;
  hits.at[a + 4] = dx; hits.at[a + 5] = dy; hits.at[a + 6] = sum;
}
`;

const SINGLES = COMMON + HITS + /* wgsl */`
@group(0) @binding(2) var<storage, read_write> weights: array<i32>;
@group(0) @binding(3) var<storage, read_write> third: array<i32>;
@group(0) @binding(4) var<storage, read_write> hits: Hits;

struct Found { fits: bool, sum: i32, differing: i32 }
fn apart(l: Letter, m: Mark, dx: i32, dy: i32, bound: i32, most: i32, beside: i32) -> Found {
  let reach = number(2);
  let rows = l.height + 2 * reach;
  let start = max(dx, 0); // what the letter has left of the mark does not count
  let columns = columns_of(start - dx + reach, dx + l.width - start);
  var sum = beside;
  var differing = beside;
  for (var y = 0; y < min(dy - reach, m.height); y++) {
    let n = ink_in(window(m.body, m.words, m.height, y, dx - reach) & columns);
    sum += n; differing += n;
  }
  for (var y = max(0, dy + l.height + reach); y < m.height; y++) {
    let n = ink_in(window(m.body, m.words, m.height, y, dx - reach) & columns);
    sum += n; differing += n;
  }
  for (var step = 0; step < rows; step++) {
    if (sum > bound || weigh(sum, differing) > most) { return Found(false, sum, differing); }
    var k = step; // rows far apart first
    if (rows % 7 != 0) { k = (step * 7 + rows / 2) % rows; }
    let ink = window(m.body, m.words, m.height, k - reach + dy, dx - reach) & columns;
    let glyph = letter_body(l.first + u32(k));
    differing += ink_in((ink ^ glyph) & columns);
    sum += ink_in(ink & ~letter_core(l.first + u32(k))) + ink_in(glyph & ~window(m.core, m.core_words, m.height + 2 * reach, k + dy, dx));
  }
  return Found(sum <= bound && weigh(sum, differing) <= most, sum, differing);
}

fn before(m: Mark, x: i32) -> i32 { return number(m.sums + u32(x)); }

fn look(l: Letter, m: Mark, dx: i32, dy: i32, most: i32) -> Found {
  let reach = number(2);
  let left = clamp(dx - reach, 0, m.width);
  let right = clamp(dx + l.width + reach, 0, m.width);
  let beside = before(m, left) + before(m, m.width) - before(m, right);
  let facing = before(m, clamp(dx + l.width, 0, m.width)) - before(m, clamp(dx, 0, m.width));
  if (beside + max(facing - l.ink.x, select(l.ink.x - facing, 0, dx < 0)) + 5 * beside > most) { return Found(false, 0, 0); }
  return apart(l, m, dx, dy, m.width + m.height, most, beside);
}

@compute @workgroup_size(64) fn weigh_all(@builtin(global_invocation_id) id: vec3u) {
  let t = part.base + id.x;
  if (t >= part.threads) { return; }
  let i = t / data[0];
  let m = mark_of(i);
  let l = letter_of(t % data[0]);
  let off = max(abs(m.width - l.width), abs(m.height - l.height));
  if (off <= part.low || off > part.high) {
    if (part.low < 0) { weights[t] = MOST; }
    return;
  }
  var best = MOST;
  var most = third[i];
  let dw = m.width - l.width;
  let dh = m.height - l.height;
  let first = look(l, m, dw / 2, dh / 2, most); // most likely the best
  if (first.fits) { best = weigh(first.sum, first.differing); most = best; }
  for (var dy = min(dh, 0) - 1; dy <= max(dh, 0) + 1; dy++) {
    for (var dx = min(dw, 0) - 1; dx <= max(dw, 0) + 1; dx++) {
      if (dx == dw / 2 && dy == dh / 2) { continue; }
      let f = look(l, m, dx, dy, most);
      if (f.fits) { best = weigh(f.sum, f.differing); most = best; }
    }
  }
  weights[t] = best;
}

@compute @workgroup_size(64) fn third_of(@builtin(global_invocation_id) id: vec3u) {
  let t = part.base + id.x;
  if (t >= part.threads) { return; }
  var a = MOST; var b = MOST; var c = MOST;
  for (var k = 0u; k < data[0]; k++) {
    let w = weights[t * data[0] + k];
    if (w < a) { c = b; b = a; a = w; } else if (w < b) { c = b; b = w; } else if (w < c) { c = w; }
  }
  third[t] = c;
}

@compute @workgroup_size(64) fn take(@builtin(global_invocation_id) id: vec3u) {
  let t = part.base + id.x;
  if (t >= part.threads) { return; }
  let i = t / data[0];
  let k = t % data[0];
  let most = weights[t];
  if (most == MOST || most > third[i]) { return; }
  let m = mark_of(i);
  let l = letter_of(k);
  let dw = m.width - l.width;
  let dh = m.height - l.height;
  for (var dy = min(dh, 0) - 1; dy <= max(dh, 0) + 1; dy++) {
    for (var dx = min(dw, 0) - 1; dx <= max(dw, 0) + 1; dx++) {
      let f = look(l, m, dx, dy, most);
      if (f.fits) { put(atomicAdd(&hits.count, 1u), i, f.differing, k, 0, dx, dy, f.sum); }
    }
  }
}
`;

const STEPS = 119; // a step of a path spans fewer columns

const VIEWS = COMMON + /* wgsl */`
struct View { body: vec4u, core: vec4u }
@group(0) @binding(2) var<storage, read_write> views: array<View>;

// What a letter at column dx meets in a row of a mark, by dx from -2 on, then by row from -reach on.
@compute @workgroup_size(64) fn view(@builtin(global_invocation_id) id: vec3u) {
  let t = part.base + id.x;
  if (t >= part.threads) { return; }
  var low = 0u;
  var high = data[1];
  while (high - low > 1) {
    let middle = (low + high) / 2;
    if (mark_of(middle).views <= i32(t)) { low = middle; } else { high = middle; }
  }
  let m = mark_of(low);
  let reach = number(2);
  let rows = m.height + 2 * reach;
  let at = i32(t) - m.views;
  let dx = at / rows - 2;
  let row = at % rows;
  views[t] = View(window(m.body, m.words, m.height, row - reach, dx - reach), window(m.core, m.core_words, rows, row, dx));
}
`;

const SPLITS = COMMON + HITS + /* wgsl */`
struct View { body: vec4u, core: vec4u }
@group(0) @binding(2) var<storage, read> views: array<View>;
@group(0) @binding(3) var<storage, read_write> steps: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> hits: Hits;

@compute @workgroup_size(64) fn fill(@builtin(global_invocation_id) id: vec3u) {
  let t = part.base + id.x;
  if (t < part.threads) { atomicStore(&steps[t], MOST); }
}

fn above(m: Mark, y: i32, x: i32, to: i32) -> i32 { // ink of columns x to <to> in the rows before y
  let line = m.sums + u32(y * (m.width + 1));
  return number(line + u32(to)) - number(line + u32(x));
}

// Every letter at every column x of every mark. Finds the weight of the lightest step from x to
// each later column, and lists all steps that were the lightest so far.
@compute @workgroup_size(64) fn step(@builtin(global_invocation_id) id: vec3u) {
  let t = part.base + id.x;
  if (t >= part.threads) { return; }
  let column = t % data[7];
  let k = t / data[7];
  let low = data[data[6] + column];
  let m = mark_of(low);
  let l = letter_of(k);
  let reach = number(2);
  let x = i32(column) - m.before;
  if (l.height > m.height + 2 || x + l.width > m.width + 3 || l.width < 3) { return; }
  let bound = (l.width + l.height) * 2 / 5;
  let rows = l.height + 2 * reach;
  let tall = m.height + 2 * reach;
  let stride = select(1, 7 % rows, rows % 7 != 0);
  for (var dx = x - 2; dx <= x; dx++) {
    let end = dx + l.width;
    let to = min(end, m.width);
    let place = column * ${STEPS} + u32(to - x);
    let columns = columns_of(x - dx + reach, end - x);
    let view = u32(m.views + (dx + 2) * tall);
    let all = above(m, m.height, x, to);
    let own = l.ink[x - dx];
    if (abs(all - own) > atomicLoad(&steps[place])) { continue; } // so many pixels differ wherever it stands
    // The places that leave at most <bound> before and behind are neighbours. Finds the first.
    let past = m.height - l.height + 2;
    var start = -1;
    var stop = past;
    while (start < stop) {
      let dy = (start + stop) >> 1;
      if (all - above(m, clamp(dy + l.height + reach, 0, m.height), x, to) > bound) { start = dy + 1; } else { stop = dy; }
    }
    for (var dy = start; dy < past; dy++) {
      let first = clamp(dy - reach, 0, m.height);
      let last = clamp(dy + l.height + reach, 0, m.height);
      let over = above(m, first, x, to);
      if (over > bound) { break; }
      var sum = over + all - above(m, last, x, to);
      var differing = sum;
      let most = atomicLoad(&steps[place]);
      if (weigh(sum, sum + abs(all - sum - own)) > most) { continue; }
      var row = select(0, rows / 2, rows % 7 != 0); // rows far apart first
      for (var n = 0; n < rows && sum <= bound && weigh(sum, differing) <= most; n++) {
        let glyph = letter_body(l.first + u32(row));
        if (row + dy >= 0 && row + dy < tall) {
          let v = views[view + u32(row + dy)];
          let ink = v.body & columns;
          differing += ink_in((ink ^ glyph) & columns);
          sum += ink_in(ink & ~letter_core(l.first + u32(row))) + ink_in(glyph & ~v.core);
        } else {
          differing += ink_in(glyph & columns);
          sum += ink_in(glyph);
        }
        row += stride;
        if (row >= rows) { row -= rows; }
      }
      let weight = weigh(sum, differing);
      if (sum > bound || weight > most || atomicMin(&steps[place], weight) < weight) { continue; }
      put(atomicAdd(&hits.count, 1u), low, differing, k, x, dx, dy, sum);
    }
  }
}
`;

const KEEP = COMMON + /* wgsl */`
struct Hits { count: u32, at: array<i32> }
struct Kept { count: atomic<u32>, at: array<i32> }
@group(0) @binding(2) var<storage, read> steps: array<i32>;
@group(0) @binding(3) var<storage, read> hits: Hits;
@group(0) @binding(4) var<storage, read_write> kept: Kept;

// Keeps the steps that are still the lightest.
@compute @workgroup_size(64) fn keep(@builtin(global_invocation_id) id: vec3u) {
  let t = part.base + id.x;
  if (t >= part.threads) { return; }
  let a = 7 * t;
  let m = mark_of(u32(hits.at[a]));
  let x = hits.at[a + 3];
  let to = min(hits.at[a + 4] + letter_of(u32(hits.at[a + 2])).width, m.width);
  if (weigh(hits.at[a + 6], hits.at[a + 1]) != steps[u32(m.before + x) * ${STEPS} + u32(to - x)]) { return; }
  let place = 7 * atomicAdd(&kept.count, 1u);
  for (var i = 0u; i < 7; i++) { kept.at[place + i] = hits.at[a + i]; }
}
`;

const GROUP = 64, AT_ONCE = 1 << 20; // threads of one dispatch, so that slow cards still draw the screen in between

let device, lost = '', kernels, result;
const buffers = {};

async function start() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter || adapter.info?.isFallbackAdapter) return '';
  device = await adapter.requestDevice();
  device.lost.then(({ message }) => { lost = message || 'lost'; });
  device.onuncapturederror = ({ error }) => { lost ||= error.message; };
  const kernel = async (code, entryPoint) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint } });
  const names = { weigh_all: SINGLES, third_of: SINGLES, take: SINGLES, view: VIEWS, fill: SPLITS, step: SPLITS, keep: KEEP };
  kernels = Object.fromEntries(await Promise.all(Object.entries(names).map(async ([name, code]) => [name, await kernel(code, name)])));
  const { vendor = '', architecture = '', description = '' } = adapter.info ?? {};
  return description || [vendor, architecture].filter(Boolean).join(' ') || 'graphics card';
}

function buffer(name, bytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) {
  bytes = Math.ceil(Math.max(bytes, 32) / 4) * 4;
  if (!(buffers[name]?.size >= bytes)) {
    if (bytes > device.limits.maxStorageBufferBindingSize) throw Error('too much for the card');
    buffers[name]?.destroy(), buffers[name] = device.createBuffer({ size: bytes, usage });
  }
  return buffers[name];
}

// The places of its bindings that a kernel uses. A layout made from the code has only those.
const USED = { weigh_all: [0, 1, 2, 3], third_of: [0, 1, 2, 3], take: [0, 1, 2, 3, 4], view: [0, 1, 2], fill: [0, 3], step: [0, 1, 2, 3, 4], keep: [0, 1, 2, 3, 4] };

function launch(name, threads, bound, { low = 0, high = 0, room = 0 } = {}) {
  for (let base = 0; base < threads; base += AT_ONCE) {
    const part = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
    new Int32Array(part.getMappedRange()).set([base, threads, low, high, room]), part.unmap();
    const all = [part, ...bound], entries = USED[name].map(binding => ({ binding, resource: { buffer: all[binding] } }));
    const commands = device.createCommandEncoder(), pass = commands.beginComputePass();
    pass.setPipeline(kernels[name]), pass.setBindGroup(0, device.createBindGroup({ layout: kernels[name].getBindGroupLayout(0), entries }));
    pass.dispatchWorkgroups(Math.ceil(Math.min(AT_ONCE, threads - base) / GROUP)), pass.end();
    device.queue.submit([commands.finish()]), part.destroy();
  }
}

async function fetch_from(from, bytes) {
  const to = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), commands = device.createCommandEncoder();
  commands.copyBufferToBuffer(from, 0, to, 0, bytes), device.queue.submit([commands.finish()]);
  await to.mapAsync(GPUMapMode.READ);
  const out = new Int32Array(to.getMappedRange().slice(0));
  to.destroy();
  return out;
}

const ZERO = new Uint32Array(1);

// Runs kernels that append hits, again if they did not fit.
async function append(run) {
  for (let room = Math.max(1 << 16, Math.floor(((buffers.hits?.size ?? 0) - 4) / 28)); ;) {
    const hits = buffer('hits', 4 + 28 * room);
    device.queue.writeBuffer(hits, 0, ZERO), run(hits, room);
    const [found] = await fetch_from(hits, 4);
    if (lost) throw Error(lost);
    if (found <= room) return [hits, found];
    room = found + (found >> 2);
  }
}

const jobs = {
  async singles(input, [letters, marks]) {
    const all = letters * marks, weights = buffer('weights', 4 * all), third = buffer('third', 4 * marks);
    device.queue.writeBuffer(third, 0, new Int32Array(marks).fill(0x7fffffff));
    // Letters of the size of the mark first: the third lightest so far bounds all that follow.
    let low = -1;
    for (const high of [0, 1, 3, 8]) launch('weigh_all', all, [input, weights, third], { low, high }), launch('third_of', marks, [input, weights, third]), low = high;
    return append((hits, room) => launch('take', all, [input, weights, third, hits], { room }));
  },
  async splits(input, [letters, , , , , , , columns, view_count]) {
    const views = buffer('views', 32 * view_count), steps = buffer('steps', 4 * columns * STEPS);
    launch('view', view_count, [input, views]);
    const [hits, listed] = await append((hits, room) => {
      launch('fill', columns * STEPS, [input, views, steps]);
      launch('step', columns * letters, [input, views, steps, hits], { room });
    });
    const kept = buffer('kept', 4 + 28 * listed);
    device.queue.writeBuffer(kept, 0, ZERO);
    launch('keep', listed, [input, steps, hits, kept]);
    return [kept, (await fetch_from(kept, 4))[0]];
  },
};

onmessage = async ({ data: { job, memory, data, size, signal } }) => {
  const answer = number => {
    const at = new Int32Array(memory.buffer, signal, 2);
    at[1] = number, Atomics.store(at, 0, 1), Atomics.notify(at, 0);
  };
  try {
    if (job === 'take') {
      new Int32Array(memory.buffer, data, size).set(result);
      return answer(0);
    }
    const words = new Uint32Array(memory.buffer, data, size).slice(), input = buffer('input', words.byteLength);
    device.queue.writeBuffer(input, 0, words);
    const [from, found] = await jobs[job](input, words);
    result = found ? (await fetch_from(from, 4 + 28 * found)).subarray(1) : [];
    if (lost) throw Error(lost);
    answer(found);
  } catch (error) {
    console.warn('Going on without the graphics card:', error.message);
    answer(-1);
  }
};

start().then(name => postMessage({ name }), error => { console.warn('No graphics card:', error.message), postMessage({ name: '' }); });
