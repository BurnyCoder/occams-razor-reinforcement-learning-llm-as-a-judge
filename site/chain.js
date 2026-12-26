/* Render paired questions from the published panel, keeping generated text inert. */
(() => {
  const get = id => document.getElementById('chain-' + id);
  const pct = x => (100*x).toFixed(1) + '%';
  let study;
  function showExample() {
    const arms = study.examples[get('split').value], i = Number(get('question').value);
    const grid = get('pair');
    grid.replaceChildren();
    for (const [arm, rows] of Object.entries(arms)) {
      const r = rows[i], card = node('article', '', grid);
      get('oracle').textContent = r.question + '   =   ' + r.target + '  (reference)';
      node('h3', study.names[arm], card);
      node('p', (r.proof ? 'Answer and steps correct' : r.correct ? 'Answer correct' : 'Failed strict check')
          + ' · ' + r.tokens + ' tokens · ' + r.stop, card);
      node('pre', r.trace, card);
    }
  }
  function showPanel() {
    const split = get('split').value, panel = study.panels[split], body = get('rows');
    const arms = Object.keys(panel), training = study.training;
    body.replaceChildren();
    get('learning').hidden = !Object.keys(training).length;
    get('summary').textContent = arms.length ? arms.length + ' evaluated policies · ' + panel[arms[0]].n +
        ' paired questions per policy' : 'No completed held-out panel yet.';
    for (const [key, name] of Object.entries(study.names)) {
      if (key === 'pilot') continue;
      const tr = node('tr', '', body), r = panel[key], d = study.comparisons[split][key];
      node('td', name, tr);
      if (!r) {node('td','Pending',tr).colSpan=6;continue;}
      const cell = node('td', r.correct + '/' + r.n + ' · ' + pct(r.correct/r.n), tr);
      const bar = node('meter', '', cell);
      bar.value = r.correct/r.n;
      bar.setAttribute('aria-label', name + ' accuracy');
      for (const text of [r.ci.map(pct).join(' – '), pct(r.proof/r.n), pct(r.submitted/r.n),
           r.tokens.toFixed(1), d ? (d.difference > 0 ? '+' : '') + (100*d.difference).toFixed(1) + ' pp' : '—']) {
        node('td',text,tr);
      }
    }
    get('inspect').hidden = !arms.length;
    get('question').replaceChildren();
    if (arms.length) {
      study.examples[split][arms[0]].forEach((r, i) => {node('option', r.question, get('question')).value=i;});
      showExample();
    }
  }
  async function monitor() {
    const state = await (await fetch('chain-live.json', {cache:'no-store'})).json();
    if (!state.name) return;
    get('live').hidden = false;
    get('count').textContent = [state.name, state.phase, state.latest, state.steps + ' updates',
        state.correct + '/' + state.n + ' verified', state.time].join(' · ');
    const same = state.prompt && state.role === 'policy' &&
      state.prompt.every(m => JSON.stringify(m) === JSON.stringify(state.prompt[0]));
    const prompts = same ? state.prompt.slice(0, 1) : state.prompt;
    const outputs = (state.outputs || []).map((s, i) => 'Output ' + (i+1) + '\n' + s);
    get('stream').textContent = (prompts ? JSON.stringify({role:state.role, prompts}, null, 2)
        : 'Loading the local model') + '\n\n' + (outputs.join('\n\n') || 'Waiting for generated text');
  }
  get('split').addEventListener('change', showPanel);
  get('question').addEventListener('change', showExample);
  fetch('chain.json', {cache:'no-store'}).then(r => r.json()).then(data => {study=data;showPanel();})
    .catch(() => {get('summary').textContent='Chain Sum records unavailable.';});
  if (new URLSearchParams(location.search).has('live')) {monitor();setInterval(monitor, 5000);}
})();
