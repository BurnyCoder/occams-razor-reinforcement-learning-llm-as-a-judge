/* Render paired questions from the published panel, keeping generated text inert. */
(() => {
  const get = id => document.getElementById('chain-' + id);
  const pct = x => (100*x).toFixed(1) + '%';
  let study;
  const focal = split => split==='long_test' ? 'long_occam' : 'occam';
  // The eight-term study compares equations. Every earlier panel compares strict answers.
  function showContrast() {
    const split=get('split').value, key=get('against').value;
    const d=study.comparisons[split][key], out=get('contrast');
    out.textContent='';
    if (!d) return;
    const ref=focal(split), ties=study.panels[split][ref].n-d.wins-d.losses;
    const interval=d.degenerate ? 'degenerate paired interval' :
      '95% paired interval ' + d.ci.map(x=>(100*x).toFixed(1)).join(' to ') + ' pp';
    const test=split==='long_test' ? 'Descriptive equation comparison.'+
      (d.p==null?'':' Exact p = '+Number(d.p.toPrecision(3))+'.') :
      split==='sampled' ? 'Descriptive paired batch standard error '+(d.se*100).toFixed(2)+
      ' pp across '+d.batches+' batches.' : split==='transfer' ? 'Descriptive length transfer.' :
      'Exact p = ' + Number(d.p.toPrecision(3)) +
      (d.adjusted == null ? ' (primary comparison).' : ', Holm p = ' + Number(d.adjusted.toPrecision(3)) + '.');
    const counts=[d.wins+' win'+(d.wins===1?'':'s'),d.losses+' loss'+(d.losses===1?'':'es'),
                  ties+' tie'+(ties===1?'':'s')].join(', ');
    out.textContent=study.names[ref]+' versus '+study.names[key]+' · '+counts+'. Difference '+
      (d.difference>0?'+':'')+(100*d.difference).toFixed(1)+' percentage points ('+interval+'). '+test;
    const e=d.discordant;
    if (e) out.textContent+=' On Occam wins, the comparator submitted a wrong integer on '+e.wins_wrong+
      ' and had no valid submission on '+e.wins_missing+'. On losses, Occam submitted a wrong integer on '+
      e.losses_wrong+' and had no valid submission on '+e.losses_missing+'.';
  }
  function filterQuestions() {
    const split=get('split').value, rows=study.examples[split], other=rows[get('against').value];
    const metric=split==='long_test'?'equations':'correct';
    const filter=get('outcome').value, question=get('question');
    question.replaceChildren();
    showContrast();
    // Keep task indices from the frozen panel even if an earlier row is hidden.
    let first=null;
    (rows[focal(split)] || []).forEach((r, i) => {
      const b=other?.[i];
      const loser=b && r.correct!==b.correct ? (r.correct?b:r) : null;
      if (b && !({all:true, win:r[metric]&&!b[metric], loss:!r[metric]&&b[metric],
                 both:r[metric]&&b[metric], neither:!r[metric]&&!b[metric],
                 final:r.correct!==b.correct,
                 wrong:loser?.submitted, missing:loser && !loser.submitted,
                 steps:r.proof!==b.proof})[filter]) return;
      node('option',r.question,question).value=String(i);
      if (first===null) first=String(i);
    });
    question.disabled=first===null;
    question.value=first ?? '';
    showExample();
  }
  function showExample() {
    const arms = study.examples[get('split').value], i = Number(get('question').value);
    const grid = get('pair');
    grid.replaceChildren();
    if (get('question').disabled) {
      get('oracle').textContent='No questions match this filter.';
      return;
    }
    const against=get('against').value, ref=focal(get('split').value);
    // Selected pair first. Keep other arms below for comparison without changing the item.
    for (const arm of new Set([ref,against,...Object.keys(arms)])) {
      const rows=arms[arm];
      if (!rows) continue;
      const r = rows[i], card = node('article', '', grid);
      card.className=arm===ref?'is-occam':arm===against?'is-comparator':'';
      get('oracle').textContent = r.question + '   =   ' + r.target + '  (reference)';
      node('h3', study.names[arm], card);
      const equations=r.equations==null ? '' : r.equations ? 'Equations correct · ' : 'Equation check failed · ';
      const verdict=r.correct ? (r.equations!=null?'Answer correct':r.proof?'Answer and steps correct':
          'Answer correct, step check failed') : r.stop!=='eos' ? 'Context exhausted' :
          r.submitted ? 'Wrong submitted integer' : 'No valid submission';
      node('p', equations+verdict+' · '+r.tokens+' tokens · '+r.stop, card)
        .className=(r.equations??r.correct)?'is-right':'is-wrong';
      node('pre', r.trace, card);
    }
  }
  function showPanel() {
    const split = get('split').value, panel = study.panels[split], body = get('rows');
    const sampled=split==='sampled', longer=split==='long_test', ref=focal(split);
    const primary=longer ? study.long_arms : sampled ? study.draw_arms : study.primary || Object.keys(study.names);
    const name=study.names[ref];
    get('metric').textContent=longer?'Ordered equations':'Strict accuracy';
    get('final').hidden=!longer;
    get('gap').textContent=name+' difference';
    get('focus').textContent='Compare '+name+' with';
    get('interval').textContent=sampled ? '95% batch' : '95% Wilson';
    get('note').textContent='Positive differences favor '+name+'. '+(longer
      ? 'This follow-up compares all seven equations in order, independently of answer tags. Labels with “8 terms” indicate eight-term training. Other trained policies learned on four terms.'
      : sampled
      ? 'One draw per new question under the training sampler. Intervals use batch means. The greedy panels use different questions.'
      : 'Greedy decoding. Intervals describe question variation at one training seed. Six terms measure length transfer.');
    const arms = Object.keys(panel).filter(key=>primary.includes(key)), training = study.training;
    body.replaceChildren();
    const run=training[ref]||(!longer && training.pilot);
    get('learning').hidden = !run;
    get('curve').src=longer?'figures/chain-long-training.png':'figures/chain-training.png';
    if(run) get('signal').textContent=(run.status.pilot?'Pilot':name)+' · '+run.variable+
      '/'+run.status.steps+' groups with different rewards · '+run.among_eligible+
      ' with different ratings among eligible answers · '+run.status.changed_parameter_tensors+
      ' trainable tensors changed. These measurements describe training only.';
    get('summary').textContent = arms.length ? arms.length + ' evaluated policies · ' + panel[arms[0]].n +
        ' paired questions per policy' : 'No completed held-out panel yet.';
    for (const key of primary) {
      if (key === 'pilot') continue;
      const name=study.names[key];
      const tr = node('tr', '', body), r = panel[key], d = study.comparisons[split][key];
      node('td', name, tr);
      if (!r) {node('td','Pending',tr).colSpan=longer?7:6;continue;}
      const count=longer?r.equations:r.correct, ci=longer?r.equation_ci:r.ci;
      const cell = node('td', count + '/' + r.n + ' · ' + pct(count/r.n), tr);
      const bar = node('meter', '', cell);
      bar.value = count/r.n;
      bar.setAttribute('aria-label', name + ' accuracy');
      for (const text of [r.degenerate ? 'No spread' : ci.map(pct).join(' – '),
           ...(longer?[pct(r.correct/r.n)]:[]), pct(r.proof/r.n), pct(r.submitted/r.n),
           r.tokens.toFixed(1), d ? (d.difference > 0 ? '+' : '') + (100*d.difference).toFixed(1) + ' pp' : '—']) {
        node('td',text,tr);
      }
    }
    const extra=Object.keys(panel).filter(key=>!primary.includes(key));
    get('extension').hidden=!extra.length;
    const seeds=get('seeds');
    seeds.replaceChildren();
    for (const key of extra) {
      const tr=node('tr','',seeds), score=panel[key], [method,seed='17']=key.split('_');
      const pairs=study.sensitivity?.[seed];
      const gap=pairs?.[method]?.[split];
      const base=pairs?.prompt_ordinary?.[split];
      const pp=x=>x==null?'—':(x*100).toFixed(1)+' pp';
      for (const cell of [study.names[key],seed,score.correct+'/'+score.n+' · '+pct(score.correct/score.n),
               pct(score.proof/score.n),pp(gap),method==='occam'?pp(base):'—']) node('td',cell,tr);
    }
    get('inspect').hidden = !arms.length;
    const keys=Object.keys(study.comparisons[split]), against=get('against'), prior=against.value;
    get('compare').hidden=!keys.length;
    against.replaceChildren();
    for (const key of keys) node('option',study.names[key],against).value=key;
    against.value=keys.includes(prior)?prior:keys[0]||'';
    const filter=get('outcome');
    filter.replaceChildren();
    const metric=longer?'equations':'answer';
    const options={all:'All outcomes',win:'Only '+name+' · correct '+metric,
      loss:'Only comparator · correct '+metric,both:'Both correct · '+metric,
      neither:'Both failed · '+metric,steps:'Different joint verdicts'};
    if (longer) options.final='Different final answer verdicts';
    else Object.assign(options,{wrong:'Different outcomes · wrong integer',missing:'Different outcomes · no valid submission'});
    for(const [key,text] of Object.entries(options)) node('option',text,filter).value=key;
    filter.value='all';
    filterQuestions();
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
  get('against').addEventListener('change', filterQuestions);
  get('outcome').addEventListener('change', filterQuestions);
  get('question').addEventListener('change', showExample);
  fetch('chain.json', {cache:'no-store'}).then(r => r.json()).then(data => {
    study=data;
    if(Object.keys(study.panels.sampled || {}).length)
      node('option','Four terms · one draw',get('split')).value='sampled';
    if(Object.keys(study.panels.long_test || {}).length)
      node('option','Eight terms · ordered equations',get('split')).value='long_test';
    showPanel();
  })
    .catch(() => {get('summary').textContent='Chain Sum records unavailable.';});
  if (new URLSearchParams(location.search).has('live')) {monitor();setInterval(monitor, 5000);}
})();
