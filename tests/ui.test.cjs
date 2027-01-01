/* Exercise the shipped rendering code with synthetic records, never model outputs.
 * Node's test runner: https://nodejs.org/api/test.html
 * A small DOM double tests labels/events; browser inspection checks actual layout.
 */
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const vm = require('node:vm');

class Element {
  constructor(tag='div'){this.tag=tag;this.children=[];this.textContent='';this.value='';this.events={};this.attributes={};}
  append(child){this.children.push(child);if(this.tag==='select'&&this.children.length===1)this.value=child.value;}
  replaceChildren(){this.children=[];this.textContent='';}
  setAttribute(k,v){this.attributes[k]=String(v);}
  addEventListener(k,fn){this.events[k]=fn;}
  get text(){return this.textContent+this.children.map(c=>c.text).join(' ');}
}

async function page(payload, live=false){
  const elements=new Map();
  const get=id=>{if(!elements.has(id))elements.set(id,new Element(['domain','run','example'].includes(id)?'select':'div'));return elements.get(id);};
  get('domain').value='all';
  const urls=[];
  const context=vm.createContext({document:{getElementById:get,createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t)},
    location:{search:live?'?live=1':''},URLSearchParams,setInterval:()=>{},
    fetch:async url=>{urls.push(url);return {ok:true,json:async()=>payload};}});
  vm.runInContext(readFileSync('site/app.js','utf8'),context);
  await new Promise(resolve=>setImmediate(resolve));
  return {get,context,urls};
}

test('empty and partial domains remain explicit; candidates are plain text',async()=>{
  const payload={runs:[],evaluations:[],examples:[]};
  const p=await page(payload);
  assert.match(p.get('scores').text,/No evaluation/);
  assert.match(p.get('cards').text,/Pending/);
  payload.evaluations.push({domain:'math',run:'fixture',split:'test',n:1,correct:1,adequate:1,quality:1,tokens:2,complete:false,exploratory:true,evidence_issues:['missing tasks']});
  payload.examples.push({arm:'fixture',domain:'math',task_id:'a',trace:'<img src=x onerror=alert(1)>',correct:1,adequate:1,quality:1});
  vm.runInContext('renderScores()',p.context);
  assert.match(p.get('scores').text,/overall score requires every domain/);
  p.get('domain').value='math';p.get('domain').events.change();
  assert.match(p.get('scores').text,/Partial \/ unverified; exploratory/);
  p.get('example').value='0';p.get('example').events.change();
  assert.equal(p.get('trace').textContent,payload.examples[0].trace);
  assert.equal(p.get('trace').children.length,0);
});

test('live completed pilot and chart indices do not imply learning',async()=>{
  const run={name:'pilot',status:{complete:true,pilot:true,changed_parameter_tensors:0},rollouts:4,unique_tasks:1,training_accuracy:0,
    curve:[{step:0,accuracy:0,reward:0}],metrics:[{step:1,loss:0}]};
  const p=await page({runs:[run],evaluations:[],examples:[]},true);
  p.get('run').value='pilot';p.get('run').events.change();
  assert.deepEqual(p.urls,['live.json']);
  assert.match(p.get('cards').text,/Completed pilot; no tensor changes/);
  assert.match(p.get('cards').text,/4 \/ 1/);
  assert.match(p.get('accuracy-chart').text,/Updates before rollout/);
  assert.match(p.get('loss-chart').text,/Completed updates/);
  assert.equal(p.get('loss-chart').children[1].children[1].textContent,'0.01');
  assert.equal(p.get('accuracy-chart').children[1].children.filter(c=>c.tag==='circle').length,1);
});

test('Chain Sum filters compare paired outcomes and retain failures and ties',async()=>{
  const row = (task, correct) => ({task_id:task,question:task,target:'-5',trace:'<answer>-5</answer>',
    correct,proof:correct,submitted:correct || task==='A',tokens:8,stop:'eos'});
  const scores = {correct:2,n:3,ci:[.21,.94],tokens:8,proof:2,submitted:3};
  const examples = {occam:[row('A',1),row('B',0),row('C',1)],
                    prompt_ordinary:[row('A',0),row('B',1),row('C',1)]};
  Object.assign(examples.occam[1],{stop:'context',tokens:84,trace:'unfinished'});
  examples.prompt_ordinary[0].continued=true;
  const payload = {training:{},names:{pilot:'Pilot',occam:'Occam',prompt_ordinary:'Unchanged'},
    panels:{test:{occam:scores,prompt_ordinary:scores},transfer:{}},
    comparisons:{test:{prompt_ordinary:{wins:1,losses:1,difference:0,ci:[-.67,.67],p:1,
      discordant:{wins_wrong:1,wins_missing:0,losses_wrong:0,losses_missing:1}}},transfer:{}},
    examples:{test:examples,transfer:{}}};
  const pageState=await page({runs:[],evaluations:[],examples:[]});
  const get=id=>pageState.get('chain-'+id);
  for(const id of ['question','against','outcome','split']) get(id).tag='select';
  get('split').value='test';
  get('outcome').value='all';
  pageState.context.fetch=async()=>({ok:true,json:async()=>payload});
  vm.runInContext(readFileSync('site/chain.js','utf8'),pageState.context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.match(get('contrast').text,/1 win.*1 loss.*1 tie/);
  assert.match(get('contrast').text,/exact McNemar/i);
  assert.match(get('note').text,/bootstrap/i);
  assert.match(get('contrast').text,/wrong integer on 1.*no valid submission on 0/);
  assert.equal(get('question').children.length,3);
  assert.equal(get('pair').children[0].children.at(-1).textContent,examples.occam[0].trace);
  assert.match(get('outcome').text,/Context exhausted/);
  const lengths=get('lengths').children;
  assert.deepEqual(lengths[0].children.map(c=>c.text),['Occam','2/3','1/3','8','84','8','84.0%']);
  assert.deepEqual(lengths[1].children.map(c=>c.text),['Unchanged','3/3','0/3','8','8','8','0.0%']);
  for(const [filter,target] of [['loss','B'],['win','A'],['both','C'],['wrong','A'],['missing','B'],['context','B'],['continued','A']]){
    get('outcome').value=filter;get('outcome').events.change();
    assert.equal(get('question').children.length,1);
    assert.ok(get('oracle').textContent.startsWith(target));
  }
  assert.match(get('pair').children[0].text,/Unchanged.*Extra operation after correct total/);
  get('outcome').value='neither';get('outcome').events.change();
  assert.equal(get('pair').children.length,0);
  assert.match(get('oracle').textContent,/No questions/);
  get('split').value='transfer';get('split').events.change();
  assert.equal(get('inspect').hidden,true);
  assert.equal(get('compare').hidden,true);
  assert.equal(get('stopping').hidden,true);
  assert.equal(get('lengths').children.length,0);
  assert.equal(get('contrast').textContent,'');
});

test('descriptive seed rows stay out of the primary table',async()=>{
  const score={correct:1,n:1,ci:[.21,1],tokens:8,proof:1,submitted:1};
  const row={question:'A',target:'1',trace:'<answer>1</answer>',correct:1,proof:1,tokens:8,stop:'eos'};
  const data={primary:['pilot','occam'], training:{}, names:{pilot:'Pilot',occam:'Occam',occam_29:'Occam 29'},
    panels:{test:{occam:score,occam_29:score}},comparisons:{test:{}},
    examples:{test:{occam:[row],occam_29:[row]}},sensitivity:{'29':{}}};
  const state=await page({runs:[],evaluations:[],examples:[]});
  const get=id=>state.get('chain-'+id);
  get('split').value='test';
  state.context.fetch=async()=>({ok:true,json:async()=>data});
  vm.runInContext(readFileSync('site/chain.js','utf8'),state.context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(get('rows').children.length,1);
  assert.match(get('seeds').text,/Occam 29/);
  assert.equal(get('extension').hidden,false);
});

test('seed selection changes the paired filters without changing the registered table',async()=>{
  const score={correct:1,n:2,ci:[.09,.91],tokens:8,proof:1,submitted:2};
  const row=(question,correct)=>({question,target:'1',trace:question,correct,proof:correct,submitted:true,tokens:8,stop:'eos'});
  const left=[row('A',1),row('B',0)], right=[row('A',0),row('B',1)];
  const omitted={...right[0],failure:'omitted'};
  const descriptive={wins:1,losses:1,difference:0,
    discordant:{wins_wrong:1,wins_missing:0,losses_wrong:1,losses_missing:0,wins_loose:0,losses_loose:0}};
  const data={primary:['occam','prompt_ordinary'], training:{},
    progress:{status:'2/3 model phases complete',compute:'1.00 wall hours',next:'Next evaluation'},
    names:{occam:'Occam',prompt_ordinary:'Unchanged',steps:'Step bonus',occam_29:'Occam 29',accuracy_29:'Correctness 29'},
    panels:{test:{occam:score,prompt_ordinary:score,steps:score,
      occam_29:{...score,failures:{omitted:1}},accuracy_29:score},transfer:{}},
    examples:{test:{occam:left,prompt_ordinary:right,steps:right,occam_29:[omitted,right[1]],accuracy_29:left},transfer:{}},
    comparisons:{test:{prompt_ordinary:{...descriptive,p:1,ci:[-1,1]}},transfer:{}},
    extra_pairs:{test:{occam:{steps:descriptive},occam_29:{accuracy_29:descriptive}}}};
  const state=await page({runs:[],evaluations:[],examples:[]});
  const get=id=>state.get('chain-'+id);
  for(const id of ['question','against','outcome','split','reference']) get(id).tag='select';
  get('split').value='test';
  state.context.fetch=async()=>({ok:true,json:async()=>data});
  vm.runInContext(readFileSync('site/chain.js','utf8'),state.context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.match(get('summary').text,/5 evaluated policies/);
  assert.match(get('progress').text,/2\/3 model phases complete/);
  assert.match(get('schedule').text,/Next evaluation/);
  assert.match(get('compute').text,/1.00 wall hours/);
  assert.match(get('contrast').text,/primary comparison/);
  assert.match(get('against').text,/Step bonus/);
  assert.match(get('outcome').text,/Omitted one term/);
  get('outcome').value='omitted';get('outcome').events.change();
  assert.equal(get('question').children.length,1);
  assert.match(get('pair').children[0].text,/Occam 29.*Omitted one term/);
  get('reference').value='occam_29';get('reference').events.change();
  assert.equal(get('against').value,'accuracy_29');
  assert.equal(get('against').children.length,1);
  assert.match(get('contrast').text,/Occam 29 versus Correctness 29.*1 win.*1 loss.*[Dd]escriptive/);
  assert.doesNotMatch(get('contrast').text,/p =|interval|undefined|NaN/);
  get('outcome').value='win';get('outcome').events.change();
  assert.match(get('oracle').text,/^B/);
  assert.match(get('pair').children[0].text,/Occam 29/);
  assert.match(get('pair').children[1].text,/Correctness 29/);
  assert.equal(get('rows').children.length,2);
  get('split').value='transfer';get('split').events.change();
  assert.equal(get('reference-label').hidden,true);
  assert.equal(get('contrast').text,'');
});

test('one-draw comparisons use the separate panel and paired batch uncertainty',async()=>{
  const score={correct:1,n:1,ci:[.21,1],tokens:8,proof:1,submitted:1};
  const row={question:'A',target:'1',trace:'<answer>1</answer>',correct:1,proof:1,tokens:8,stop:'eos'};
  const data={primary:['pilot','occam'], draw_arms:['occam','steps'], training:{},
    names:{pilot:'Pilot',occam:'Occam',steps:'Step bonus'},panels:{sampled:{occam:score,steps:score}},
    comparisons:{sampled:{steps:{wins:0,losses:0,difference:0,ci:[0,0],se:0,batches:2,degenerate:true}}},
    post_hoc_displayed_total:{counts:{occam:1,steps:1},paired:{steps:{difference:0,ci:[0,0],degenerate:true}}},
    examples:{sampled:{occam:[row],steps:[row]}}};
  const state=await page({runs:[],evaluations:[],examples:[]});
  const get=id=>state.get('chain-'+id);
  get('split').value='sampled';
  state.context.fetch=async()=>({ok:true,json:async()=>data});
  vm.runInContext(readFileSync('site/chain.js','utf8'),state.context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(get('rows').children.length,2);
  assert.match(get('contrast').text,/batch standard error/);
  assert.match(get('contrast').text,/0 valid submissions.*0 wrong.*0 correct/);
  assert.match(get('contrast').text,/dollar-delimited.*1\/1 versus 1\/1.*no observed spread/);
  assert.doesNotMatch(get('contrast').text,/Exact p/);
  assert.match(get('interval').text,/batch/);
  assert.equal(get('extension').hidden,true);
});

test('eight terms use equations for pairing even when only the other answer is tagged',async()=>{
  const score={correct:0,n:1,ci:[0,.8],tokens:8,proof:0,submitted:0,equations:1,equation_ci:[.2,1]};
  const row={question:'A',target:'1',trace:'$-2 + 3 = 1$',correct:0,equations:1,proof:0,tokens:8,stop:'eos'};
  const data={long_arms:['long_occam','occam'], training:{},
    names:{occam:'Occam',long_occam:'Occam (8 terms)'},
    panels:{long_test:{long_occam:score,occam:{...score,correct:1,equations:0,submitted:1}}},
    comparisons:{long_test:{occam:{wins:1,losses:0,difference:1,ci:[1,1],degenerate:true}}},
    examples:{long_test:{long_occam:[row],occam:[{...row,equations:0,correct:1,submitted:1}]}}};
  const state=await page({runs:[],evaluations:[],examples:[]});
  const get=id=>state.get('chain-'+id);
  get('split').value='long_test';
  state.context.fetch=async()=>({ok:true,json:async()=>data});
  vm.runInContext(readFileSync('site/chain.js','utf8'),state.context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(get('rows').children.length,2);
  assert.match(get('metric').text,/equations/i);
  assert.match(get('contrast').text,/1 win.*0 losses/);
  assert.doesNotMatch(get('contrast').text,/Exact p/);
  assert.match(get('rows').children[0].text,/Occam \(8 terms\).*1\/1/);
  get('outcome').value='win';get('outcome').events.change();
  assert.equal(get('pair').children[0].className,'is-occam');
  assert.match(get('pair').children[0].text,/Equations correct.*No valid submission/);
  get('outcome').value='loss';get('outcome').events.change();
  assert.equal(get('pair').children.length,0);
});

test('historical panels expose all measured training curves and aligned rewards',async()=>{
  const run = {status:{pilot:false,steps:1,changed_parameter_tensors:2}, variable:1, among_eligible:0,
    groups:[{step:0,reward:1.2,accuracy:1}], metrics:[{step:1,loss:.015,grad_norm:.03}]};
  const data = {primary:['occam','accuracy'], training:{occam:run,accuracy:{...run,variable:0}},
    names:{occam:'Occam',accuracy:'Correctness'},panels:{test:{}}, comparisons:{test:{}}, examples:{test:{}}};
  const state=await page({runs:[],evaluations:[],examples:[]});
  const get=id=>state.get('chain-'+id);
  get('split').value='test';
  state.context.fetch=async()=>({ok:true,json:async()=>data});
  vm.runInContext(readFileSync('site/chain.js','utf8'),state.context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(get('trained').children.length,2);
  assert.match(get('signal').text,/Occam.*1\/1/);
  get('trained').value='accuracy'; get('trained').events.change();
  assert.match(get('signal').text,/Correctness.*0\/1/);
  assert.match(get('history-reward').text,/Updates before rollout/);
  assert.match(get('history-loss').text,/Completed updates/);
});
