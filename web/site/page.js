// Оформление страницы: живое название, темы, цветные экраны и переходы.
{
const root = document.documentElement, all = (s) => [...document.querySelectorAll(s)];
const calm = matchMedia('(prefers-reduced-motion: reduce)');

for (const el of all('.pic[data-piece]')) el.innerHTML = pieceSvg(el.dataset.piece, !!el.dataset.white);

/* ---------- тема ---------- */
const THEMES = { auto: 'как в системе', dark: 'тёмная', light: 'светлая', sunset: 'закат' };
const button = document.getElementById('theme');
const label = () => { button.title = 'Тема: ' + THEMES[root.dataset.theme]; button.setAttribute('aria-label', button.title); };
if (!THEMES[root.dataset.theme]) root.dataset.theme = 'auto';
button.onclick = () => {
  const names = Object.keys(THEMES);
  root.dataset.theme = names[(names.indexOf(root.dataset.theme) + 1) % names.length];
  try { localStorage.setItem('theme', root.dataset.theme); } catch {}
  label();
};
label();

/* ---------- название: чем ближе курсор, тем жирнее буква ---------- */
const word = document.querySelector('.word'), letters = [...word.children], weight = letters.map(() => 250);
let goal = [...weight], frame = 0, wave = false;
function fit() {
  word.style.fontSize = '100px';
  letters.forEach((s) => s.style.setProperty('--w', 900));
  const sum = letters.reduce((n, s) => n + s.getBoundingClientRect().width, 0);
  word.style.fontSize = Math.min(word.clientWidth / sum * 100, innerHeight * .6) + 'px';
  letters.forEach((s, i) => s.style.setProperty('--w', weight[i]));
}
function step() {
  let busy = wave;
  letters.forEach((s, i) => {
    const d = goal[i] - weight[i];
    if (Math.abs(d) > 1) { weight[i] += d * .12; busy = true; } else weight[i] = goal[i];
    s.style.setProperty('--w', weight[i].toFixed(0));
  });
  frame = busy ? requestAnimationFrame(step) : 0;
}
function near(x) {
  goal = letters.map((s) => { const r = s.getBoundingClientRect(), d = (x - r.left - r.width / 2) / (innerWidth * .2); return 150 + 750 * Math.exp(-d * d); });
  frame ||= requestAnimationFrame(step);
}
function intro() {
  if (calm.matches) { goal = letters.map((_, i) => 150 + i * 120); weight.splice(0, weight.length, ...goal); step(); return; }
  const began = performance.now();
  wave = true;
  requestAnimationFrame(function roll(now) {
    if (!wave) return;
    const k = Math.max(0, now - began) / 1700;
    if (k >= 1) { wave = false; near(innerWidth * .86); return; }
    near(innerWidth * (-.2 + k * 1.06));
    requestAnimationFrame(roll);
  });
}
document.querySelector('.hero').addEventListener('pointermove', (e) => { if (!calm.matches) { wave = false; near(e.clientX); } });

/* ---------- прокрутка ---------- */
const panels = all('.panel'), footer = document.querySelector('footer'), game = document.getElementById('game');
const marks = ['home', 'game', 'levels', 'versus'].map((id) => document.getElementById(id)), dock = all('.dock a');
let queued = false;
function track() {
  queued = false;
  const h = innerHeight, tops = panels.map((p) => p.getBoundingClientRect().top), end = footer.getBoundingClientRect().top;
  let ink = '';
  panels.forEach((p, i) => {
    const next = i + 1 < panels.length ? tops[i + 1] : end;
    p.style.setProperty('--p', tops[i] <= 1 ? Math.min(Math.max(1 - next / h, 0), 1).toFixed(3) : 0);
    if (tops[i] < 36) ink = getComputedStyle(p).getPropertyValue('--i');
  });
  if (end < 36) ink = '';
  root.style.setProperty('--ink', ink || 'var(--fg)');
  // Последний экран уезжает вверх, и его текст прошёл бы под шапкой.
  root.style.setProperty('--seen', tops.at(-1) < -40 && end > 64 ? 0 : 1);
  root.style.setProperty('--veil', !ink && game.getBoundingClientRect().top < 36 ? 1 : 0);
  const at = marks.findLastIndex((m) => m.getBoundingClientRect().top < h * .5);
  dock.forEach((a, i) => a.classList.toggle('on', i === Math.max(at, 0)));
}
const later = () => { if (!queued) { queued = true; requestAnimationFrame(track); } };
addEventListener('scroll', later, { passive: true });
addEventListener('resize', () => { fit(); later(); });

// Прилипшие экраны сбивают обычные якоря, поэтому место считается по меткам перед ними.
function jump(id, smooth) {
  const el = document.getElementById(id);
  if (!el) return false;
  const y = id === 'home' ? 0 : el.getBoundingClientRect().top + scrollY;
  scrollTo({ top: y, behavior: smooth && !calm.matches && Math.abs(y - scrollY) < innerHeight * 2.5 ? 'smooth' : 'instant' });
  return true;
}
document.addEventListener('click', (e) => {
  const link = e.target.closest('a[href^="#"]'), start = e.target.closest('[data-level],[data-match]');
  if (link && jump(link.hash.slice(1), true)) { e.preventDefault(); try { history.replaceState(null, '', link.hash); } catch {} }
  if (start) { jump('game'); if ('match' in start.dataset) Game.match(); else Game.play(start.dataset.level); }
});

(document.fonts?.load('400 100px Geologica') || Promise.resolve()).catch(() => {}).then(() => { fit(); intro(); });
track();
if (location.hash) requestAnimationFrame(() => jump(location.hash.slice(1)));
}
