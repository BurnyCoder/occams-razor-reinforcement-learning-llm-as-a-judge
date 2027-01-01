/* Render paired questions from the published panel, keeping generated text inert. */
(() => {
  const get = id => document.getElementById('chain-' + id);
  const pct = x => (100*x).toFixed(1) + '%';
  // These filters never assign credit. Context exhaustion is a recorded stop reason.
  const patterns={context:'Context exhausted',continued:'Extra operation after correct total',arithmetic:'Wrong arithmetic on original operations',
                  omitted:'Omitted one term',flipped:'Reversed one sign'};
  const matchesPattern=(r,key)=>key==='context'?r.stop==='context':key==='continued'?r.continued:r.failure===key;
  let study;
  const primaryRef = split => split==='long_test' ? 'long_occam' : 'occam';
  const focal = split => get('reference').value || primaryRef(split);
  // Only the original reference has registered tests. Other seeds have counts only.
  const contrasts = split => ({
    ...(focal(split)===primaryRef(split) ? study.comparisons[split] : {}),
    ...study.extra_pairs?.[split]?.[focal(split)]
  });
  // The eight-term study compares equations. Every earlier panel compares strict answers.
  function showContrast() {
    const split=get('split').value, key=get('against').value;
    const d=contrasts(split)[key], out=get('contrast');
    out.textContent='';
    if (!d) return;
    const ref=focal(split), ties=study.panels[split][ref].n-d.wins-d.losses;
    const interval=!d.ci ? '' : d.degenerate ? ' (degenerate paired interval)' :
      ' (95% paired interval ' + d.ci.map(x=>(100*x).toFixed(1)).join(' to ') + ' pp)';
    const test=!d.ci ? 'Descriptive comparison within this seed.' :
      split==='long_test' ? 'Descriptive equation comparison.'+
      (d.p==null?'':' Exact p = '+Number(d.p.toPrecision(3))+'.') :
      split==='sampled' ? 'Descriptive paired batch standard error '+(d.se*100).toFixed(2)+
      ' pp across '+d.batches+' batches.' : split==='transfer' ? 'Descriptive length transfer.' :
      'Two-sided exact McNemar p = ' + Number(d.p.toPrecision(3)) +
      (d.adjusted == null ? ' (primary comparison).' : ', Holm p = ' + Number(d.adjusted.toPrecision(3)) + '.');
    const counts=[d.wins+' win'+(d.wins===1?'':'s'),d.losses+' loss'+(d.losses===1?'':'es'),
                  ties+' tie'+(ties===1?'':'s')].join(', ');
    out.textContent=study.names[ref]+' versus '+study.names[key]+' · '+counts+'. Difference '+
      (d.difference>0?'+':'')+(100*d.difference).toFixed(1)+' percentage points'+interval+'. '+test;
    for (const [result, description] of [
      [study.post_hoc_sampled_equations, 'counting complete ordered equations regardless of the final answer'],
      [study.post_hoc_displayed_total, 'keeping strict successes and also accepting exact equation lines followed by a separate correct total, all dollar-delimited,']
    ]) {
      if (split!=='sampled' || !result?.paired[key]) continue;
      const pair=result.paired[key], n=study.panels[split][ref].n;
      const range=pair.degenerate ? 'no observed spread' :
        '95% paired batch interval '+pair.ci.map(v=>(v*100).toFixed(2)).join(' to ')+' pp';
      out.textContent+=' Post hoc, '+description+' gives '+result.counts[ref]+'/'+n+
        ' versus '+result.counts[key]+'/'+n+' ('+(100*pair.difference).toFixed(2)+' pp, '+range+').';
    }
    if (split==='sampled') {
      const a=study.panels[split][ref], b=study.panels[split][key];
      const valid=a.submitted-b.submitted, correct=a.correct-b.correct;
      if (Number.isFinite(valid) && Number.isFinite(correct) && a.n===b.n)
        out.textContent+=' Across all '+a.n+' questions, differences in counts (first minus second) are '+
          valid+' valid submissions, '+(valid-correct)+' wrong submitted integers and '+correct+
          ' correct answers. These counts cannot separate arithmetic skill from formatting.';
      out.textContent+=' The filters still use the original scores.';
    }
    // Resampling observed pairs cannot create discordance in the absent direction.
    if (split==='test' && d.ci && d.wins+d.losses>0 && (!d.wins || !d.losses))
      out.textContent+=' All disagreements favored one policy. The paired bootstrap cannot sample a reversal. Use the exact test for the decision.';
    const e=d.discordant;
    if (e) out.textContent+=' On Occam wins, the comparator submitted a wrong integer on '+e.wins_wrong+
      ' and had no valid submission on '+e.wins_missing+'. On losses, Occam submitted a wrong integer on '+
      e.losses_wrong+' and had no valid submission on '+e.losses_missing+'.';
    if(e && (e.wins_loose || e.losses_loose)) out.textContent+=' The last integer found in the losing response matched on '+
      e.wins_loose+' Occam wins and '+e.losses_loose+' losses. This does not change the score.';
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
      if (patterns[filter]) {
        if (!Object.values(rows).some(items=>matchesPattern(items[i],filter))) return;
      } else if (b && !({all:true, win:r[metric]&&!b[metric], loss:!r[metric]&&b[metric],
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
    // The exploratory filter can also match policies outside the primary pair.
    const filter=get('outcome').value;
    const matches=patterns[filter] ? Object.keys(arms).filter(key=>matchesPattern(arms[key][i],filter)) : [];
    for (const arm of new Set([...matches,ref,against,...Object.keys(arms)])) {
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
      const label=patterns[r.continued?'continued':r.failure];
      const extra=label?label+' · ':'';
      node('p', equations+extra+verdict+' · '+r.tokens+' tokens · '+r.stop, card)
        .className=(r.equations??r.correct)?'is-right':'is-wrong';
      node('pre', r.trace, card);
    }
  }
  function trainingCharts(kind, groups, updates) {
    // Keep loss readable on a milliscale without rounding the stored values.
    const root='chain-'+kind+'-';
    chart(root+'accuracy','Fraction correct per group',groups,'accuracy',1);
    chart(root+'reward','Average reward per group',groups,'reward',1.2);
    chart(root+'gradient','Gradient norm',updates,'grad_norm',null,'Completed updates');
    const loss=updates.map(p=>({step:p.step,loss:p.loss*1000}));
    chart(root+'loss','Training loss × 1,000',loss,'loss');
  }
  function showTraining() {
    const key=get('trained').value, run=study.training[key];
    if(!run) return;
    get('signal').textContent=study.names[key]+' · '+run.variable+
      '/'+run.status.steps+' groups with different rewards · '+run.among_eligible+
      ' with different payments among eligible answers · '+run.status.changed_parameter_tensors+
      ' trainable tensors changed. These measurements describe training only.';
    trainingCharts('history',run.groups,run.metrics);
  }
  function showLengths(split) {
    // Count only recorded completions, with transport padding removed. Nearest ranks follow
    // https://numpy.org/doc/stable/reference/generated/numpy.quantile.html (inverted_cdf).
    const body=get('lengths');
    body.replaceChildren();
    for (const [arm,rows] of Object.entries(study.examples[split])) {
      if (!rows.length) continue;
      const lengths=rows.map(r=>r.tokens).sort((a,b)=>a-b);
      const rank=q=>lengths[Math.ceil(q*lengths.length)-1];
      const eos=rows.filter(r=>r.stop==='eos'), exhausted=rows.filter(r=>r.stop==='context');
      const sum=items=>items.reduce((s,r)=>s+r.tokens,0);
      const longest=eos.length?Math.max(...eos.map(r=>r.tokens)):'—';
      const tr=node('tr','',body);
      for (const cell of [study.names[arm],eos.length+'/'+rows.length,exhausted.length+'/'+rows.length,
               rank(.50),rank(.95),longest,pct(sum(exhausted)/sum(rows))]) node('td',String(cell),tr);
    }
    get('stopping').hidden=!body.children.length;
  }
  function showPanel() {
    const split = get('split').value, panel = study.panels[split], body = get('rows');
    const sampled=split==='sampled', longer=split==='long_test', ref=primaryRef(split);
    const primary=longer ? study.long_arms : sampled ? study.draw_arms : study.primary || Object.keys(study.names);
    const name=study.names[ref];
    get('metric').textContent=longer?'Ordered equations':'Strict accuracy';
    get('final').hidden=!longer;
    get('gap').textContent=name+' difference';
    get('interval').textContent=sampled ? '95% batch' : '95% Wilson';
    get('note').textContent='Positive differences favor '+name+'. '+(longer
      ? 'This follow-up compares all seven equations in order, independently of answer tags. Labels with “8 terms” indicate eight-term training. Other trained policies learned on four terms.'
      : sampled
      ? 'One draw per new question under the training sampler. Intervals use batch means. The greedy panels use different questions.'
      : 'Greedy decoding. Wilson intervals describe individual rates. Paired bootstrap intervals describe differences across questions for fixed policies. Six terms measure length transfer.');
    const arms = Object.keys(panel).filter(key=>primary.includes(key)), training = study.training;
    showLengths(split);
    body.replaceChildren();
    get('learning').hidden = !Object.keys(training).length;
    if (!get('learning').hidden) {
      get('trained').value=training[ref]?ref:Object.keys(training)[0];
      showTraining();
    }
    get('summary').textContent = arms.length ? Object.keys(panel).length + ' evaluated policies · ' + panel[arms[0]].n +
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
    // Keep the main table fixed while changing which matched examples appear first.
    const picker=get('reference'), previous=picker.value;
    const refs=[...new Set([ref,...Object.keys(study.extra_pairs?.[split] || {})])];
    picker.replaceChildren();
    for (const key of refs) node('option',String(study.training[key]?.status.seed ?? key.split('_')[1] ?? 17),picker).value=key;
    picker.value=refs.includes(previous)?previous:ref;
    get('reference-label').hidden=refs.length<2;
    showComparators();
  }
  function showComparators() {
    const split=get('split').value, panel=study.panels[split], longer=split==='long_test';
    const name=study.names[focal(split)];
    get('focus').textContent='Compare '+name+' with';
    const keys=Object.keys(contrasts(split)), against=get('against'), prior=against.value;
    get('compare').hidden=!keys.length;
    against.replaceChildren();
    for (const key of keys) node('option',study.names[key],against).value=key;
    // Preserve the comparator method when moving to another trained seed.
    const method=key=>key.replace(/_\d+$/,'');
    against.value=keys.find(key=>method(key)===method(prior))||keys[0]||'';
    const filter=get('outcome');
    filter.replaceChildren();
    const metric=longer?'equations':'answer';
    const options={all:'All outcomes',win:'Only '+name+' · correct '+metric,
      loss:'Only comparator · correct '+metric,both:'Both correct · '+metric,
      neither:'Both failed · '+metric,steps:'Different joint verdicts'};
    if (longer) options.final='Different final answer verdicts';
    else Object.assign(options,{wrong:'Different outcomes · wrong integer',missing:'Different outcomes · no valid submission'});
    const flags=Object.entries(panel).filter(([,r])=>r.continued);
    const rowsForFilter=study.examples[split];
    for (const [key,label] of Object.entries(patterns)) {
      if (Object.values(rowsForFilter).some(items=>items.some(r=>matchesPattern(r,key))))
        options[key]=label+' · any policy';
    }
    const note=get('continued');
    note.hidden=!flags.length;
    note.textContent=flags.length?'Post hoc check across all policies. Correct equations followed by at least one extra operation and a wrong tagged integer appeared in '+
      flags.map(([key,r])=>study.names[key]+' ('+r.continued+' of '+(r.n-r.correct)+' errors)').join(', ')+
      '. The filter matches the first extra line without verifying its arithmetic or any later lines.':'';
    for(const [key,text] of Object.entries(options)) node('option',text,filter).value=key;
    filter.value='all';
    filterQuestions();
  }
  async function monitor() {
    const response=await fetch('chain-live.json', {cache:'no-store'});
    if(!response.ok) throw Error('Run stream unavailable');
    const state=await response.json();
    if (!state.name) return;
    get('live').hidden = false;
    const train=state.phase==='events', count=[state.name,state.split||state.phase,state.latest];
    if(train) count.push(state.steps+' updates',state.variable+' groups with varying reward');
    if(state.n) count.push(state.correct+'/'+state.n+' correct ('+pct(state.correct/state.n)+')',
        state.proof+' with steps', state.exhausted+' exhausted context');
    if(state.equations!=null) count.push(state.equations+' complete equation sequences');
    get('count').textContent=[...count,state.time].join(' · ');
    get('milestones').textContent=(state.markers||[]).map(e=>e.time+'   '+e.event).join('\n');
    get('provisional').textContent=train ?
      'Live training samples. The test data are shown separately below.' :
      'Provisional running accuracy for the current split. A repeated question replaces its previous result until collection.';
    for (const id of ['reward','gradient','loss']) get('now-'+id).hidden=!train;
    if(train) trainingCharts('now',state.curve||[],state.updates||[]);
    else chart('chain-now-accuracy','Cumulative strict accuracy',state.curve||[],'accuracy',1,'Questions');
    const same = state.prompt && state.role === 'policy' &&
      state.prompt.every(m => JSON.stringify(m) === JSON.stringify(state.prompt[0]));
    const prompts = same ? state.prompt.slice(0, 1) : state.prompt;
    const outputs = (state.outputs || []).map((s, i) => 'Output ' + (i+1) + '\n' + s);
    get('stream').textContent = (prompts ? JSON.stringify({role:state.role, prompts}, null, 2)
        : 'Loading the local model') + '\n\n' + (outputs.join('\n\n') || 'Waiting for generated text');
  }
  get('split').addEventListener('change', showPanel);
  get('reference').addEventListener('change', showComparators);
  get('against').addEventListener('change', filterQuestions);
  get('outcome').addEventListener('change', filterQuestions);
  get('question').addEventListener('change', showExample);
  get('trained').addEventListener('change', showTraining);
  fetch('chain.json', {cache:'no-store'}).then(r => r.json()).then(data => {
    study=data;
    if (study.progress) {
      get('progress').textContent=study.progress.status;
      get('schedule').textContent=[study.progress.stages,study.progress.last,study.progress.next].filter(Boolean).join(' ');
      get('compute').textContent=study.progress.compute;
    }
    for(const key of Object.keys(study.training))
      node('option',study.names[key],get('trained')).value=key;
    if(Object.keys(study.panels.sampled || {}).length)
      node('option','Four terms · one draw',get('split')).value='sampled';
    if(Object.keys(study.panels.long_test || {}).length)
      node('option','Eight terms · ordered equations',get('split')).value='long_test';
    showPanel();
  })
    .catch(() => {get('summary').textContent='Chain Sum records unavailable.';});
  if (new URLSearchParams(location.search).has('live')) {
    const poll=()=>monitor().catch(()=>{
      get('live').hidden=false;
      get('count').textContent='Live updates unavailable. Displayed readings may be stale.';
    });
    poll();setInterval(poll, 5000);
  }
})();
