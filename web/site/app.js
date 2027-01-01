{
const $ = (id) => document.getElementById(id);
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const TIMES = [100, 250, 500, 1000, 2000, 5000, 10000];
// Ослабленные уровни считают мало узлов и выбирают среди нескольких ходов с погрешностью noise.
const LEVELS = [{ nodes: 150, multipv: 8, noise: 220 }, { nodes: 3000, multipv: 5, noise: 70 }, { nodes: 40000, multipv: 3, noise: 15 }, null];
const OPENINGS = ['e4 e5 Nf3 Nc6 Bb5 a6', 'e4 c5 Nf3 d6 d4 cxd4', 'e4 e6 d4 d5 Nc3 Nf6', 'e4 c6 d4 d5 e5 Bf5', 'd4 d5 c4 e6 Nc3 Nf6', 'd4 Nf6 c4 g6 Nc3 Bg7', 'd4 Nf6 c4 e6 Nc3 Bb4', 'c4 e5 Nc3 Nf6 Nf3 Nc6', 'e4 e5 Nf3 Nc6 Bc4 Bc5', 'd4 d5 c4 c6 Nf3 Nf6', 'e4 d6 d4 Nf6 Nc3 g6', 'e4 d5 exd5 Qxd5 Nc3 Qa5', 'd4 f5 g3 Nf6 Bg2 e6', 'Nf3 d5 g3 Nf6 Bg2 c6', 'e4 e5 Nf3 Nf6 Nxe5 d6', 'e4 c5 Nc3 Nc6 g3 g6'];
// Рейтинг уровней измерен матчами с Crowply против Stockfish с ограниченной силой.
const LEVEL_ELO = [1150, 1650, 2800, null];
const JUDGES = ['crowply', 'stockfish'];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

let local = false, mode = 'play', flipped = false, view = 0, picked = null, result = '', reason = '';
let start = null, moves = [], fens = [START], chess = new Chess(), evals = [{}];
let players = { w: 'Ты', b: 'Crowply' }, info = { w: '', b: '' }, human = 'w', thinking = false;
let round = 0;                 // растёт с каждой партией: устаревшие ответы движков отбрасываются
let opponent = null, match = null;

/* ---------- партия ---------- */
function reset(fen) {
  round++;
  start = fen || null;
  chess = new Chess(fen || START);
  moves = []; fens = [chess.fen()]; evals = [{}];
  view = 0; picked = null; result = reason = ''; info = { w: '', b: '' }; thinking = false;
}
const asUci = (m) => m.from + m.to + (m.promotion || '');
function push(uci) {
  const m = chess.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
  if (!m) return false;
  if (view === moves.length) view++;
  moves.push({ uci, san: m.san });
  fens.push(chess.fen()); evals.push({});
  picked = null;
  if (chess.in_checkmate()) finish(m.color === 'w' ? '1-0' : '0-1', 'мат');
  else if (chess.in_stalemate()) finish('1/2-1/2', 'пат');
  else if (chess.insufficient_material()) finish('1/2-1/2', 'мало фигур для мата');
  else if (chess.in_threefold_repetition()) finish('1/2-1/2', 'троекратное повторение');
  else if (chess.in_draw()) finish('1/2-1/2', 'правило 50 ходов');
  else if (mode === 'match' && moves.length >= 500) finish('1/2-1/2', 'слишком длинная партия');
  return true;
}
function finish(r, why) { result = r; reason = why; thinking = false; }
const gameNow = () => ({ start, moves: moves.map((m) => m.uci) });

/* ---------- доска ---------- */
const squares = () => { const s = []; for (let i = 0; i < 64; i++) { const k = flipped ? 63 - i : i; s.push('abcdefgh'[k % 8] + (8 - (k >> 3))); } return s; };
const legalFrom = (sq) => chess.moves({ square: sq, verbose: true });
const canMove = () => mode === 'play' && !result && !thinking && view === moves.length && chess.turn() === human;
function boardMap(fen) {
  const map = {};
  fen.split(' ')[0].split('/').forEach((row, r) => { let f = 0; for (const c of row) { if (c > '0' && c < '9') f += +c; else map['abcdefgh'[f++] + (8 - r)] = c; } });
  return map;
}
const NAMES = { p: 'пешка', n: 'конь', b: 'слон', r: 'ладья', q: 'ферзь', k: 'король' };
function drawBoard() {
  const map = boardMap(fens[view]), last = view ? moves[view - 1].uci : '', turn = fens[view].split(' ')[1];
  const targets = picked ? legalFrom(picked).map((m) => m.to) : [];
  const inCheck = view && /[+#]$/.test(moves[view - 1].san);
  const focus = document.activeElement?.dataset?.sq;
  $('board').innerHTML = squares().map((sq, i) => {
    const p = map[sq], dark = (sq.charCodeAt(0) + +sq[1]) % 2 === 0, cls = [];
    if (dark) cls.push('d');
    if (last && (sq === last.slice(0, 2) || sq === last.slice(2, 4))) cls.push('last');
    if (sq === picked) cls.push('pick');
    if (targets.includes(sq)) cls.push('to', p ? 'cap' : '');
    if (inCheck && p === (turn === 'w' ? 'K' : 'k')) cls.push('check');
    return `<button type="button" data-sq="${sq}" class="${cls.join(' ')}" aria-label="${sq}${p ? ', ' + (p < 'a' ? 'белые' : 'чёрные') + ', ' + NAMES[p.toLowerCase()] : ''}">${p ? pieceSvg(p.toLowerCase(), p < 'a') : ''}${i > 55 ? `<small class="f">${sq[0]}</small>` : ''}${i % 8 === 0 ? `<small class="r">${sq[1]}</small>` : ''}</button>`;
  }).join('');
  if (focus) document.querySelector(`[data-sq="${focus}"]`)?.focus({ preventScroll: true });
}
function tap(sq) {
  if (!canMove()) return;
  const own = chess.get(sq)?.color === human;
  if (picked && legalFrom(picked).some((m) => m.to === sq)) return tryMove(picked, sq);
  picked = own && sq !== picked ? sq : null;
  drawBoard();
}
function tryMove(from, to) {
  const options = legalFrom(from).filter((m) => m.to === to);
  if (!options.length) { picked = null; drawBoard(); return; }
  if (!options[0].promotion) return played(from + to);
  const box = document.createElement('div');
  box.id = 'promo';
  box.innerHTML = ['q', 'r', 'b', 'n'].map((p) => `<button type="button" data-p="${p}" aria-label="${NAMES[p]}">${pieceSvg(p, human === 'w')}</button>`).join('');
  box.onpointerdown = (e) => e.stopPropagation();
  box.onclick = (e) => { e.stopPropagation(); const p = e.target.closest('button')?.dataset.p; box.remove(); if (p) played(from + to + p); else { picked = null; drawBoard(); } };
  $('board').append(box);
  box.firstChild.focus();
}
function played(uci) { if (push(uci)) { refresh(); reply(); } }

let drag = null;
$('board').addEventListener('pointerdown', (e) => {
  const sq = e.target.closest('[data-sq]')?.dataset.sq;
  if (!sq || !canMove() || e.button) return;
  e.preventDefault();
  if (chess.get(sq)?.color !== human) return tap(sq);
  const again = picked === sq, size = e.target.closest('[data-sq]').offsetWidth;
  picked = sq; drawBoard();
  drag = { sq, again, size, x: e.clientX, y: e.clientY, ghost: null };
});
addEventListener('pointermove', (e) => {
  if (!drag) return;
  if (!drag.ghost) {
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 6) return;
    const from = document.querySelector(`[data-sq="${drag.sq}"] svg`);
    if (!from) { drag = null; return; }
    drag.ghost = document.createElement('div');
    drag.ghost.id = 'ghost';
    drag.ghost.style.width = drag.ghost.style.height = drag.size + 'px';
    drag.ghost.append(from.cloneNode(true));
    from.style.opacity = .25;
    document.body.append(drag.ghost);
  }
  drag.ghost.style.left = e.clientX + 'px'; drag.ghost.style.top = e.clientY + 'px';
});
addEventListener('pointerup', (e) => {
  if (!drag) return;
  const d = drag; drag = null;
  if (!d.ghost) { if (d.again) { picked = null; drawBoard(); } return; }
  d.ghost.remove();
  const sq = document.elementFromPoint(e.clientX, e.clientY)?.closest('[data-sq]')?.dataset.sq;
  if (sq && sq !== d.sq && canMove()) tryMove(d.sq, sq); else drawBoard();
});
addEventListener('pointercancel', () => { drag?.ghost?.remove(); drag = null; drawBoard(); });
$('board').addEventListener('click', (e) => { if (e.detail === 0) { const sq = e.target.closest('[data-sq]')?.dataset.sq; if (sq) tap(sq); } });

/* ---------- оценка ---------- */
const white = (i, fen) => { const s = fen.split(' ')[1] === 'w' ? 1 : -1; return { cp: i.cp === null ? null : i.cp * s, mate: i.mate === null ? null : i.mate * s, depth: i.depth, pv: i.pv }; };
const share = (v) => v.mate !== null ? (v.mate > 0 ? 1 : 0) : 1 / (1 + Math.exp(-v.cp / 270));
const text = (v) => v.mate !== null ? (v.mate < 0 ? '−' : '') + 'M' + Math.abs(v.mate) : (v.cp > 0 ? '+' : v.cp < 0 ? '−' : '') + (Math.abs(v.cp) / 100).toFixed(2);
const terminal = (fen) => { const c = new Chess(fen); if (c.in_checkmate()) return { cp: null, mate: c.turn() === 'w' ? -0.001 : 0.001, depth: 0, pv: [], end: 'мат' }; if (c.in_stalemate() || c.insufficient_material()) return { cp: 0, mate: null, depth: 0, pv: [], end: 'ничья' }; return null; };
function firstSan(fen, uci) { if (!uci) return ''; const m = new Chess(fen).move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] }); return m ? m.san : ''; }
function drawEvals() {
  $('play').classList.toggle('flip', flipped);
  for (const j of JUDGES) {
    const v = evals[view][j], box = $('ev-' + j);
    if (!v) continue;
    const label = v.end === 'мат' ? (v.mate > 0 ? '1–0' : '0–1') : text(v);
    $('bar-' + j).firstElementChild.style.height = share(v) * 100 + '%';
    $('bar-' + j).setAttribute('aria-label', `Оценка ${j === 'crowply' ? 'Crowply' : 'Stockfish'}: ${label}`);
    box.children[0].textContent = label;
    box.children[2].textContent = v.end || `глубина ${v.depth}, ход ${firstSan(fens[view], v.pv[0])}`;
  }
  drawChart();
}
function drawChart() {
  const svg = $('chart'), w = svg.clientWidth || 300, h = 96, n = Math.max(fens.length - 1, 20);
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  const line = (j) => evals.map((e, i) => e[j] && `${(i / n * (w - 8) + 4).toFixed(1)},${(h - 5 - share(e[j]) * (h - 10)).toFixed(1)}`).filter(Boolean).join(' ');
  const x = view / n * (w - 8) + 4;
  svg.innerHTML = `<path d="M0 ${h / 2}H${w}" stroke="var(--bd)"/><path d="M${x} 0V${h}" stroke="var(--mut)" stroke-dasharray="3 3"/><polyline points="${line('stockfish')}" fill="none" stroke="var(--sf)" stroke-width="2.5" stroke-linejoin="round"/><polyline points="${line('crowply')}" fill="none" stroke="var(--fg)" stroke-width="2.5" stroke-linejoin="round"/>`;
}
$('chart').onclick = (e) => { const r = $('chart').getBoundingClientRect(), n = Math.max(fens.length - 1, 20); go(Math.round((e.clientX - r.left - 4) / (r.width - 8) * n)); };

// Каждый судья считает позицию на экране: сначала быстро, затем глубже, пока она не сменилась.
const judges = {};
async function judge(id) {
  const self = judges[id] = { wake: null };
  let engine;
  const open = async () => { const e = await Engines.open(id); e.useBook(false); return e; };
  try { engine = await open(); } catch (e) { $('ev-' + id).children[2].textContent = 'не запустился: ' + e.message; return; }
  while (true) {
    const r = round, at = view, fen = fens[at], store = evals[at], v = store[id];
    const level = !v ? 0 : store[id + '-pass'] || 0;
    const passes = mode === 'match' && !result ? [250] : [300, 700, 1500];
    const end = !v && terminal(fen);
    if (end) { store[id] = end; store[id + '-pass'] = 9; drawEvals(); continue; }
    if (level >= passes.length) { await new Promise((ok) => { self.wake = ok; }); continue; }
    try {
      const keep = (i) => { const n = white(i, fen); if (!store[id] || n.depth >= store[id].depth) { store[id] = n; if (r === round && at === view) drawEvals(); else drawChart(); } };
      const out = await engine.think({ start, moves: moves.slice(0, at).map((m) => m.uci) }, { ms: passes[level] }, (i) => { if (i.depth > 5) keep(i); });
      if (out.lines[0]) keep(out.lines[0]);
      store[id] ||= { cp: 0, mate: null, depth: 0, pv: [] };
      store[id + '-pass'] = level + 1;
    } catch (e) {
      engine.close();
      try { engine = await open(); } catch { return; }
    }
  }
}
const wakeJudges = () => JUDGES.forEach((j) => { const w = judges[j]?.wake; if (w) { judges[j].wake = null; w(); } });

/* ---------- панель ---------- */
function go(n) { view = Math.max(0, Math.min(moves.length, n)); picked = null; refresh(); }
function status() {
  const el = $('status');
  el.className = '';
  if (result) {
    const who = result === '1-0' ? players.w : result === '0-1' ? players.b : '';
    el.textContent = !who ? `Ничья: ${reason}` : who === 'Ты' ? `Ты выиграл: ${reason}` : `Победа ${who}: ${reason}`;
  } else if (mode === 'play') el.textContent = thinking ? `${players[human === 'w' ? 'b' : 'w']} думает…` : chess.turn() === human ? 'Твой ход' : '';
  else el.textContent = !match ? 'Выбери движки и начни матч' : match.paused ? 'Пауза' : `Партия ${match.game} из ${match.games}`;
}
function refresh() {
  drawBoard(); drawEvals(); status();
  const turn = fens[view].split(' ')[1];
  for (const [id, c] of [['top', flipped ? 'w' : 'b'], ['bottom', flipped ? 'b' : 'w']]) {
    const el = $(id);
    el.className = `who ${c}${!result && turn === c ? ' turn' : ''}`;
    el.children[1].textContent = players[c] === 'Ты' ? 'Ты' : `${players[c]} ${ratingText(players[c])}`.trim(); el.children[2].textContent = info[c];
  }
  const first = fens[0].split(' '), shift = first[1] === 'b' ? 1 : 0, num = +first[5] || 1;
  let html = moves.length ? '' : '<p>Ходов пока нет</p>';
  moves.forEach((m, i) => {
    const k = i + shift;
    if (k % 2 === 0 || i === 0) html += `<span>${num + (k >> 1)}.</span>` + (i === 0 && shift ? '<span>…</span>' : '');
    html += `<button type="button" data-n="${i + 1}" class="${i + 1 === view ? 'on' : ''}">${m.san}</button>`;
  });
  $('moves').innerHTML = html;
  const on = $('moves').querySelector('.on');
  $('moves').scrollTop = on ? on.offsetTop - $('moves').offsetTop - 80 : 0;
  $('b-prev').disabled = !view; $('b-next').disabled = view === moves.length;
  $('b-undo').disabled = mode !== 'play' || thinking || !moves.some((m, i) => colorAt(i) === human);
  $('b-resign').disabled = mode !== 'play' || !!result || !moves.length;
  $('b-pgn').disabled = !moves.length;
  wakeJudges(); save();
}
// Рейтинг в подписи игрока: у ослабленного Crowply он свой, у незнакомого движка его нет.
function ratingText(name) {
  const id = $('p-engine').value, level = LEVEL_ELO[$('p-level').value];
  if (mode === 'play' && level) return id === 'crowply' || /^native:crowply/.test(id) ? `≈${level}` : '';
  const elo = ratingOf(name);
  return elo ? `≈${elo}` : '';
}
const colorAt = (i) => (fens[i].split(' ')[1]);
$('moves').onclick = (e) => { const n = e.target.dataset.n; if (n) go(+n); };
$('b-prev').onclick = () => go(view - 1);
$('b-next').onclick = () => go(view + 1);
$('b-flip').onclick = () => { flipped = !flipped; refresh(); };
$('b-resign').onclick = () => { round++; finish(human === 'w' ? '0-1' : '1-0', 'соперник сдался'); refresh(); };
$('b-undo').onclick = () => {
  // Назад до последней позиции, где ходил человек.
  let n = moves.length - 1;
  while (n >= 0 && colorAt(n) !== human) n--;
  if (n < 0) return;
  round++;
  moves.length = n; fens.length = n + 1; evals.length = n + 1;
  chess = new Chess(fens[0]);
  moves.forEach((m) => chess.move(m.san));
  result = reason = ''; view = n; picked = null; refresh();
};
function pgn() {
  const tags = { Event: mode === 'match' ? 'Матч движков' : 'Партия с движком', Site: 'Crowply', Date: new Date().toLocaleDateString('sv').replaceAll('-', '.'), White: players.w, Black: players.b, Result: result || '*' };
  if (start) { tags.SetUp = '1'; tags.FEN = start; }
  const shift = colorAt(0) === 'b' ? 1 : 0, num = +fens[0].split(' ')[5] || 1;
  const body = moves.map((m, i) => { const k = i + shift; return (k % 2 === 0 ? `${num + (k >> 1)}. ` : i === 0 ? `${num}... ` : '') + m.san; }).join(' ');
  return Object.entries(tags).map(([k, v]) => `[${k} "${String(v).replace(/["\\]/g, '')}"]`).join('\n') + `\n\n${body} ${result || '*'}\n`;
}
$('b-pgn').onclick = async () => {
  const b = $('b-pgn');
  try { await navigator.clipboard.writeText(pgn()); b.textContent = 'Скопировано'; } catch { b.textContent = 'Не удалось скопировать'; }
  setTimeout(() => { b.textContent = 'Копировать PGN'; }, 1500);
};
addEventListener('keydown', (e) => { if (/INPUT|SELECT/.test(e.target.tagName)) return; if (e.key === 'ArrowLeft') go(view - 1); if (e.key === 'ArrowRight') go(view + 1); });

const timeText = (id) => { const t = TIMES[$(id).value]; return t < 1000 ? `${t} мс` : `${t / 1000} с`; };
function options() {
  for (const id of ['p-engine', 'm-a', 'm-b']) {
    const old = $(id).value;
    $(id).innerHTML = '';
    for (const e of Engines.list) $(id).add(new Option(withRating(e.name) + (e.native ? ', с компьютера' : ''), e.id));
    $(id).value = Engines.list.some((e) => e.id === old) ? old : id === 'm-b' ? 'stockfish' : 'crowply';
  }
}
function labels() {
  $('p-timeout').textContent = timeText('p-time'); $('m-timeout').textContent = timeText('m-time');
  $('p-timebox').hidden = $('p-bookbox').hidden = $('p-level').value !== '3';
}
addEventListener('input', () => { labels(); save(); });
$('p-level').addEventListener('change', () => refresh());

/* ---------- я против движка ---------- */
const problem = (msg) => { thinking = false; refresh(); $('status').className = 'bad'; $('status').textContent = msg; };
async function reply() {
  if (mode !== 'play' || result || chess.turn() === human) return;
  const r = round, side = chess.turn(), id = $('p-engine').value, level = LEVELS[$('p-level').value];
  thinking = true; refresh();
  try {
    if (opponent?.id !== id || opponent.engine.dead) { opponent?.engine.close(); opponent = null; const engine = await Engines.open(id); opponent = { id, engine }; }
    if (r !== round) return;
    const engine = opponent.engine, began = Date.now();
    engine.useBook($('p-book').checked);
    const out = await engine.think(gameNow(), level || { ms: TIMES[$('p-time').value] }, (i) => { if (r === round && !level) { info[side] = `глубина ${i.depth}`; $(side === (flipped ? 'b' : 'w') ? 'bottom' : 'top').children[2].textContent = info[side]; } });
    if (level) await wait(Math.max(0, 350 - (Date.now() - began)));
    if (r !== round) return;
    if (out.book) { info[side] = 'ход из книги'; await wait(250); if (r !== round) return; }
    thinking = false;
    let best = out.best;
    if (level && out.lines.length > 1) {
      const noise = () => (Math.random() + Math.random() + Math.random() - 1.5) * level.noise * 1.6;
      const rated = out.lines.map((l) => ({ m: l.pv[0], v: (l.mate !== null ? Math.sign(l.mate) * 3000 : l.cp) + noise() })).sort((a, b) => b.v - a.v);
      best = rated[0].m;
    }
    if (!best || !push(best)) { finish(human === 'w' ? '1-0' : '0-1', 'движок сделал невозможный ход'); }
    refresh();
  } catch (e) { if (r === round) problem(`${players[side]}: ${e.message}`); }
}
$('f-play').onsubmit = (e) => {
  e.preventDefault();
  const fen = $('fen').value.trim();
  if (fen && !new Chess().validate_fen(fen).valid) return problem('Не получилось разобрать FEN');
  if (fen) { const c = new Chess(fen); if (!c.moves().length) return problem('В этой позиции нет ходов'); }
  const color = $('p-color').value;
  human = color === 'r' ? (Math.random() < .5 ? 'w' : 'b') : color;
  reset(fen);
  const name = Engines.get($('p-engine').value).name;
  players = human === 'w' ? { w: 'Ты', b: name } : { w: name, b: 'Ты' };
  flipped = human === 'b';
  opponent?.engine.newGame().catch(() => {});
  refresh(); reply();
};

/* ---------- движок на движок ---------- */
function drawScore() {
  const el = $('score');
  el.hidden = !match;
  if (!match) return;
  const [a, b] = [match.win[0] + match.draw / 2, match.win[1] + match.draw / 2].map((v) => String(v).replace('.5', '½').replace(/^0½/, '½'));
  el.innerHTML = '<span></span><b></b><span></span><small></small>';
  el.children[0].textContent = match.names[0]; el.children[2].textContent = match.names[1];
  el.children[1].textContent = `${a} : ${b}`;
  el.children[3].textContent = `побед ${match.win[0]} и ${match.win[1]}, ничьих ${match.draw}` + matchRating();
}
// Рейтинг по итогам матча: считается от известного соперника после 4 партий.
function matchRating() {
  const n = match.win[0] + match.win[1] + match.draw, elo = match.names.map(ratingOf);
  if (n < 4) return '';
  const part = Math.min(Math.max((match.win[0] + match.draw / 2) / n, .5 / n), 1 - .5 / n), diff = Math.round(-400 * Math.log10(1 / part - 1));
  const known = elo[1] ? 1 : elo[0] ? 0 : -1, who = known === 1 ? 0 : 1;
  if (known < 0) return `. Разница ≈${Math.abs(diff)} Elo`;
  return `. По этому матчу ${match.names[who]} ≈${elo[known] + (who === 0 ? diff : -diff)}`;
}
async function runMatch(m) {
  try {
    for (const i of [0, 1]) { m.engines[i] = await Engines.open(m.ids[i]); if (m.stop) return; m.engines[i].useBook(m.book); await m.engines[i].bookReady; }
    for (m.game = 1; m.game <= m.games && !m.stop; m.game++) {
      // Каждый дебют играется дважды со сменой цвета.
      const swap = m.game % 2 === 0;
      if (!swap || !m.opening) m.opening = OPENINGS[(m.base + (m.game >> 1)) % OPENINGS.length];
      const side = swap ? { w: 1, b: 0 } : { w: 0, b: 1 };
      reset(null);
      players = { w: m.names[side.w], b: m.names[side.b] };
      const c = new Chess();
      m.opening.split(' ').forEach((san) => push(asUci(c.move(san))));
      for (const e of m.engines) await e.newGame();
      refresh();
      while (!result && !m.stop) {
        while (m.paused && !m.stop) await wait(100);
        if (m.stop) break;
        const turn = chess.turn(), k = side[turn];
        try {
          const out = await m.engines[k].think(gameNow(), { ms: m.ms }, (i) => { info[turn] = `глубина ${i.depth}, ${text(white(i, fens[fens.length - 1]))}`; });
          if (m.stop) break;
          if (out.book) { info[turn] = 'ход из книги'; await wait(200); if (m.stop) break; }
          if (!push(out.best || '')) finish(turn === 'w' ? '0-1' : '1-0', 'невозможный ход соперника');
        } catch (e) {
          if (m.stop) break;
          finish(turn === 'w' ? '0-1' : '1-0', `${m.names[k]}: ${e.message}`);
          m.engines[k].close();
          m.engines[k] = await Engines.open(m.ids[k]);
          m.engines[k].useBook(m.book);
        }
        refresh();
      }
      if (m.stop) break;
      if (result === '1/2-1/2') m.draw++; else m.win[side[result === '1-0' ? 'w' : 'b']]++;
      drawScore();
      if (m.game < m.games) await wait(1500);
    }
  } catch (e) { if (!m.stop) problem(e.message); }
  finally {
    m.engines.forEach((e) => e?.close());
    if (match === m) {
      m.done = true; buttons();
      if (m.game > m.games) { m.game = m.games; $('status').textContent = m.win[0] === m.win[1] ? 'Матч завершён вничью' : `Матч выиграл ${m.names[m.win[0] > m.win[1] ? 0 : 1]}`; }
    }
  }
}
function buttons() {
  const live = match && !match.done;
  $('m-start').hidden = live; $('m-pause').hidden = $('m-stop').hidden = !live;
  $('m-pause').textContent = match?.paused ? 'Продолжить' : 'Пауза';
}
function stopMatch() { if (match && !match.done) { match.stop = true; match.done = true; match.engines.forEach((e) => e?.close()); buttons(); } }
$('f-match').onsubmit = (e) => {
  e.preventDefault();
  stopMatch();
  const ids = [$('m-a').value, $('m-b').value], names = ids.map((i) => Engines.get(i).name);
  if (names[0] === names[1]) { names[0] += ' (1)'; names[1] += ' (2)'; }
  match = { ids, names, book: $('m-book').checked, engines: [], games: Math.max(1, Math.min(1000, +$('m-games').value || 1)), ms: TIMES[$('m-time').value], win: [0, 0], draw: 0, game: 1, base: Math.floor(Math.random() * OPENINGS.length) };
  reset(null); players = { w: names[0], b: names[1] }; flipped = false;
  buttons(); drawScore(); refresh();
  $('status').textContent = 'Запускаю движки…';
  runMatch(match);
};
$('m-pause').onclick = () => { match.paused = !match.paused; buttons(); status(); };
$('m-stop').onclick = () => { stopMatch(); $('status').textContent = 'Матч остановлен'; };
function setMode(next) {
  if (mode === next) return;
  stopMatch(); match = null; mode = next; buttons(); drawScore();
  $('tab-play').setAttribute('aria-selected', mode === 'play'); $('tab-match').setAttribute('aria-selected', mode === 'match');
  $('f-play').hidden = mode !== 'play'; $('f-match').hidden = mode !== 'match';
  reset(null); flipped = false; human = 'w'; $('p-color').value = 'w';
  players = mode === 'play' ? { w: 'Ты', b: Engines.get($('p-engine').value).name } : { w: Engines.get($('m-a').value).name, b: Engines.get($('m-b').value).name };
  refresh();
}
$('tab-play').onclick = () => setMode('play');
$('tab-match').onclick = () => setMode('match');
// Кнопки на цветных экранах.
window.Game = {
  play(level) { setMode('play'); $('p-level').value = level; $('fen').value = ''; labels(); $('f-play').requestSubmit(); },
  match() { setMode('match'); if (!match || match.done) $('f-match').requestSubmit(); },
};
for (const id of ['p-engine', 'm-a', 'm-b']) $(id).onchange = () => {
  if (mode === 'play') players[human === 'w' ? 'b' : 'w'] = Engines.get($('p-engine').value).name;
  else if (!match || match.done) players = { w: Engines.get($('m-a').value).name, b: Engines.get($('m-b').value).name };
  refresh();
};

/* ---------- загрузка движка ---------- */
async function upload(files) {
  if (!files.length) return;
  const msg = $('up-msg');
  msg.className = ''; msg.textContent = 'Проверяю движок…';
  try {
    const e = await Engines.upload([...files], local);
    options();
    if (mode === 'match') $('m-b').value = e.id; else $('p-engine').value = e.id;
    $(mode === 'match' ? 'm-b' : 'p-engine').onchange();
    msg.textContent = `${e.name} добавлен и выбран`;
  } catch (err) { msg.className = 'bad'; msg.textContent = 'Не вышло: ' + err.message; }
}
$('b-upload').onclick = () => $('file').click();
$('file').onchange = () => { upload($('file').files).then(() => { $('file').value = ''; }); };
$('drop').ondragover = (e) => { e.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = (e) => { e.preventDefault(); $('drop').classList.remove('over'); upload(e.dataTransfer.files); };

/* ---------- память и запуск ---------- */
const FIELDS = ['p-engine', 'p-level', 'p-color', 'p-time', 'm-a', 'm-b', 'm-time', 'm-games'], CHECKS = ['p-book', 'm-book'];
function save() {
  try { localStorage.setItem('crowply', JSON.stringify({ fields: Object.fromEntries(FIELDS.map((f) => [f, $(f).value])), checks: Object.fromEntries(CHECKS.map((f) => [f, $(f).checked])), game: mode === 'play' ? { start, human, flipped, moves: moves.map((m) => m.uci), resigned: reason === 'соперник сдался' } : null })); } catch {}
}
function load() {
  try {
    const s = JSON.parse(localStorage.getItem('crowply') || localStorage.getItem('fibird')?.replaceAll('fibird', 'crowply') || '{}');
    for (const [k, v] of Object.entries(s.fields || {})) if (FIELDS.includes(k) && ($(k).tagName !== 'SELECT' || [...$(k).options].some((o) => o.value === v))) $(k).value = v;
    for (const f of CHECKS) if (typeof s.checks?.[f] === 'boolean') $(f).checked = s.checks[f];
    if (s.game?.moves.length && !s.game.resigned) { reset(s.game.start); human = s.game.human; flipped = s.game.flipped; s.game.moves.every((m) => push(m)); }
  } catch { reset(null); }
}
(async () => {
  local = await Engines.connectLocal();
  options(); load(); labels(); buttons();
  $('up-msg').textContent = local ? 'Любой UCI-движок: .exe вместе с его файлами .nnue или .dll, либо .js и .wasm.' : 'Здесь подойдут .js и .wasm. Движки .exe работают на сайте, запущенном с компьютера.';
  const name = Engines.get($('p-engine').value).name;
  players = human === 'w' ? { w: 'Ты', b: name } : { w: name, b: 'Ты' };
  if (moves.length && !result) $('go-game').textContent = 'Продолжить партию';
  refresh(); reply();
  JUDGES.forEach(judge);
  new ResizeObserver(drawChart).observe($('chart'));
})();
}
