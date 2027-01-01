// Движки: один и тот же UCI-протокол поверх Web Worker или локального сервера.

// Файлы движка приходят в воркер сообщением, поэтому ему не нужен доступ к сети.
const WORKER_PRELUDE = `
self.onmessage = (start) => {
  const { code, wasm } = start.data, early = [];
  self.onmessage = null;
  if (wasm) {
    self.Module = { wasmBinary: wasm };
    self.fetch = async () => new Response(wasm.slice(0), { headers: { 'content-type': 'application/wasm' } });
  }
  self.addEventListener('unhandledrejection', (e) => postMessage('fatal ' + (e.reason && e.reason.message || e.reason)));
  const url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }));
  try { importScripts(url); } catch (e) { postMessage('fatal ' + e.message); }
};`;

class WorkerTransport {
  constructor(code, wasm) {
    this.worker = new Worker(URL.createObjectURL(new Blob([WORKER_PRELUDE], { type: 'text/javascript' })));
    this.worker.onmessage = (e) => String(e.data).split('\n').forEach((l) => this.onLine(l.trim()));
    this.worker.onerror = (e) => { e.preventDefault(); this.onLine('fatal ' + (e.message || 'ошибка в файле движка')); };
    this.worker.postMessage({ code, wasm });
  }
  send(line) { this.worker.postMessage(line); }
  close() { this.worker.terminate(); }
}

class NativeTransport {
  static async open(engineId) {
    const t = new NativeTransport();
    t.session = (await api('start', { engine: engineId })).session;
    t.stream = new EventSource(`/api/stream?session=${t.session}&token=${api.token}`);
    t.stream.onmessage = (e) => t.onLine(e.data.trim());
    t.stream.onerror = () => { t.stream.close(); t.onLine('fatal процесс движка завершился'); };
    t.sending = Promise.resolve();
    return t;
  }
  send(line) { this.sending = this.sending.then(() => api('send', { session: this.session, line })).catch(() => {}); }
  close() { this.stream.close(); api('close', { session: this.session }).catch(() => {}); }
}

async function api(name, body) {
  const r = await fetch('/api/' + name, { method: 'POST', headers: { 'content-type': 'application/json', 'x-token': api.token }, body: JSON.stringify(body || {}) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || 'ошибка сервера');
  return data;
}

class Uci {
  constructor(transport) {
    this.t = transport;
    this.waiting = null;
    this.name = '';
    this.queue = Promise.resolve();
    transport.onLine = (l) => this.line(l);
  }
  line(l) {
    if (l.startsWith('id name ')) this.name = l.slice(8);
    if (l.startsWith('fatal ')) this.dead = l.slice(6) || 'движок остановился';
    const w = this.waiting;
    if (!w) return;
    if (this.dead) { this.waiting = null; w.fail(new Error(this.dead)); return; }
    if (w.onInfo && l.startsWith('info ')) w.onInfo(l);
    if (l === w.until || l.startsWith(w.until + ' ')) { this.waiting = null; w.done(l); }
  }
  // Отправляет команды и ждёт строку, которая начинается с until.
  ask(commands, until, ms, onInfo) {
    const run = () => new Promise((done, fail) => {
      if (this.dead) return fail(new Error(this.dead));
      const timer = setTimeout(() => { this.waiting = null; fail(new Error('движок не отвечает')); }, ms);
      const end = (f) => (v) => { clearTimeout(timer); f(v); };
      this.waiting = { until, onInfo, done: end(done), fail: end(fail) };
      commands.forEach((c) => this.t.send(c));
    });
    const p = this.queue.then(run, run);
    this.queue = p.catch(() => {});
    return p;
  }
  async init() {
    await this.ask(['uci'], 'uciok', 30000);
    await this.ask(['isready'], 'readyok', 30000);
    return this;
  }
  async newGame() { await this.ask(['ucinewgame', 'isready'], 'readyok', 30000); }

  // game: { start: FEN или null, moves: [uci] }; limit: { ms, nodes, multipv }
  async think(game, limit, onInfo) {
    const pos = (game.start ? 'position fen ' + game.start : 'position startpos') + (game.moves.length ? ' moves ' + game.moves.join(' ') : '');
    const lines = [], pv = limit.multipv || 1, setup = [];
    if (pv !== (this.pv || 1)) { setup.push('setoption name MultiPV value ' + pv); this.pv = pv; }
    let book = false;
    const last = await this.ask([...setup, pos, limit.nodes ? 'go nodes ' + limit.nodes : 'go movetime ' + limit.ms], 'bestmove', (limit.ms || 5000) + 20000, (l) => {
      if (l === 'info string book move') book = true;
      const i = parseInfo(l);
      if (!i) return;
      lines[i.multipv - 1] = i;
      if (onInfo && i.multipv === 1) onInfo(i);
    });
    return { best: last.split(/\s+/)[1], lines: lines.filter(Boolean), book };
  }
  get hasBook() { return /^(Crowply|FIBird)/i.test(this.name); }
  // Включает или выключает дебютную книгу; чужие движки не трогает.
  useBook(on) {
    if (!this.hasBook || this.bookOn === on) return;
    this.bookOn = on;
    this.queue = this.queue.then(() => this.t.send('setoption name OwnBook value ' + on));
  }
  close() { this.dead = 'движок закрыт'; if (this.waiting) this.line(''); this.t.close(); }
}

function parseInfo(l) {
  const score = / score (cp|mate) (-?\d+)( lowerbound| upperbound)?/.exec(l), pv = / pv (.+)$/.exec(l);
  if (!score || !pv) return null;
  const num = (k) => +(new RegExp(` ${k} (\\d+)`).exec(l) || [0, 0])[1];
  return { cp: score[1] === 'cp' ? +score[2] : null, mate: score[1] === 'mate' ? +score[2] : null, depth: num('depth'), nps: num('nps'), multipv: num('multipv') || 1, pv: pv[1].split(' ') };
}

const fetchFiles = async (js, wasm) => {
  const [a, b] = await Promise.all([fetch(js), fetch(wasm)]);
  if (!a.ok || !b.ok) throw new Error('не загрузились файлы движка');
  return { code: await a.text(), wasm: await b.arrayBuffer() };
};

// Примерный рейтинг (Elo по шкале CCRL Blitz, одно ядро). Первое совпадение по названию побеждает.
const RATINGS = [
  [/^FIBird 1/i, 3350], [/^FIBird 2/i, 3500], [/^(Crowply|FIBird)/i, 3600],
  [/stockfish.*(lite|wasm)/i, 3600], [/stockfish\D*19/i, 3793], [/stockfish\D*18/i, 3773], [/stockfish\D*17/i, 3775],
  [/stockfish\D*16/i, 3762], [/stockfish\D*15/i, 3742], [/^stockfish/i, 3700],
  [/torch/i, 3756], [/obsidian/i, 3749], [/caissa/i, 3751], [/viridithas/i, 3751], [/igel/i, 3748], [/clover/i, 3727],
  [/berserk/i, 3725], [/dragon|komodo/i, 3714], [/rubichess/i, 3693], [/ethereal/i, 3685], [/koivisto/i, 3633], [/^rice/i, 3531],
  [/stash\D*37/i, 3421], [/stash\D*30/i, 3153],
];
const ratingOf = (name) => (RATINGS.find(([re]) => re.test(name)) || [])[1] || null;
const withRating = (name) => { const r = ratingOf(name); return r ? `${name} ≈${r}` : name; };

// Список доступных движков. open() каждый раз запускает отдельный экземпляр.
const Engines = {
  list: [
    { id: 'crowply', name: 'Crowply', files: ['crowply.js', 'crowply.wasm'], book: 'crowply.bin' },
    { id: 'stockfish', name: 'Stockfish 19 Lite', files: ['stockfish.js', 'stockfish.wasm'] },
  ],
  get(id) { return this.list.find((e) => e.id === id) || this.list[0]; },
  async open(id) {
    const e = this.get(id);
    if (e.native) return new Uci(await NativeTransport.open(e.native)).init();
    e.data ||= fetchFiles(...e.files).catch((err) => { e.data = null; throw err; });
    const { code, wasm } = await e.data;
    const uci = new Uci(new WorkerTransport(code, wasm));
    try {
      await uci.init();
      if (e.book) this.sendBook(e, uci);
      return uci;
    } catch (err) { uci.close(); throw err; }
  },
  // Книга догружается после запуска, чтобы не задерживать первую партию.
  sendBook(e, uci) {
    e.bookData ||= fetch(e.book).then((r) => { if (!r.ok) throw new Error('нет книги'); return r.arrayBuffer(); }).catch(() => null);
    uci.bookReady = e.bookData.then((book) => { if (book && !uci.dead) uci.queue = uci.queue.then(() => uci.t.send({ book })); });
  },
  // Движки, которые лежат на компьютере рядом с локальным сервером.
  async connectLocal() {
    if (!/^(127\.0\.0\.1|localhost)$/.test(location.hostname)) return false;
    try {
      const hello = await (await fetch('/api/hello')).json();
      api.token = hello.token;
      hello.engines.forEach((e) => this.addNative(e));
      return true;
    } catch { return false; }
  },
  addNative(e) {
    const entry = { id: 'native:' + e.id, name: e.name, native: e.id };
    const old = this.list.findIndex((x) => x.id === entry.id);
    if (old >= 0) this.list[old] = entry; else this.list.push(entry);
    return entry;
  },
  // Добавляет движок из файлов, выбранных человеком, и проверяет, что он отвечает по UCI.
  async upload(files, local) {
    const js = files.find((f) => /\.js$/i.test(f.name)), wasm = files.find((f) => /\.wasm$/i.test(f.name));
    if (js) {
      const entry = { id: 'file:' + js.name + ':' + Date.now(), name: js.name.replace(/\.js$/i, ''), data: Promise.all([js.text(), wasm ? wasm.arrayBuffer() : null]).then(([code, w]) => ({ code, wasm: w })) };
      this.list.push(entry);
      try {
        const uci = await this.open(entry.id);
        if (uci.name) entry.name = uci.name;
        uci.close();
        return entry;
      } catch (err) {
        this.list.splice(this.list.indexOf(entry), 1);
        throw new Error(/SharedArrayBuffer/.test(err.message) ? 'нужна однопоточная сборка (single-threaded)' : wasm ? err.message : 'движок не запустился. Если к нему есть файл .wasm, выбери оба сразу');
      }
    }
    if (wasm) throw new Error('к файлу .wasm нужен его .js, выбери оба сразу');
    if (!local) throw new Error('.exe в браузере не запустить. Скачай Crowply на компьютер и открой сайт через start.bat');
    let last;
    const batch = Date.now().toString(36);
    // Сначала соседние файлы (сети, библиотеки), затем сам движок.
    const main = files.find((f) => /\.exe$/i.test(f.name)) || files.reduce((a, b) => (/\.(nnue|bin|dll|txt)$/i.test(a.name) ? b : a));
    for (const f of [...files.filter((x) => x !== main), main]) {
      const r = await fetch(`/api/upload?name=${encodeURIComponent(f.name)}&batch=${batch}&main=${f === main ? 1 : 0}`, { method: 'POST', headers: { 'x-token': api.token, 'content-type': 'application/octet-stream' }, body: f });
      last = await r.json();
      if (!r.ok) throw new Error(last.error);
    }
    return this.addNative(last.engine);
  },
};
