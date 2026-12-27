'use strict';
const $=id=>document.getElementById(id);
const hosted=!!$('preset');
const presetBatch=()=>Array.from($('preset').options).filter(option=>option.dataset.batch==='true').map(option=>option.value);
const names={naive_bayes:'Complement Naive Bayes',random_forest:'Random Forest',svm:'Linear SVM',logistic_regression:'Logistic Regression',xgb:'XGBoost'};
const pct=n=>(Number(n)*100).toFixed(1)+'%';
const sample='Mailbox access is restricted. Enter your password at https://review.invalid to regain access.';
let busy=false;
function status(el,msg,error=false){$(el).textContent=msg;$(el).classList.toggle('error',error);}
function chip(el,txt,cls){el.textContent=txt;el.className='verdict '+cls;}
function update(){
 const bytes=new TextEncoder().encode($('message').value).length;
 $('bytes').textContent=hosted?($('preset').value?'Built-in fictional message':'No example selected'):bytes.toLocaleString('en-US')+' / 8,000 bytes';
 $('analyze').disabled=busy||(hosted?!$('preset').value:(!$('message').value.trim()||bytes>8000));
 $('batchAnalyze').disabled=busy||(!hosted&&!$('batch').value.trim());
 $('csvExport').disabled=busy||(!hosted&&!$('file').files.length);
 for(const id of ['example','clear','message','batch','file','preset'])if($(id))$(id).disabled=busy;
}
function selectPreset(){
 $('message').value=$('preset').selectedOptions[0]?.dataset.text||'';
 resetResult();status('status',$('preset').value?'Fictional example loaded.':'Choose an example.');update();
}
async function json(path,body){const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw new Error(d.error||'Request failed');return d;}
function td(tr,value){const cell=document.createElement('td');cell.textContent=value;tr.append(cell);}
function display(d){
 chip($('verdict'),d.is_spam?'Spam vote':'Ham vote',d.is_spam?'spam':'ham');
 $('voteScore').textContent=pct(d.score);$('voteBar').value=d.score;
 $('scoreNote').textContent='Vote weight supporting spam; decision threshold 50%. Not a probability.';
 const container=$('votes');container.replaceChildren();
 d.votes.forEach(v=>{const row=document.createElement('div');row.className='vote';const name=document.createElement('span');name.className='name';name.textContent=names[v.classifier];const c=document.createElement('span');chip(c,v.vote?'Spam':'Ham',v.vote?'spam':'ham');const w=document.createElement('span');w.className='weight';w.textContent=pct(v.weight)+' weight';row.append(name,c,w);container.append(row);});
 chip($('review'),d.review_recommended?'Manual review':'No high-priority cue',d.review_recommended?'review':'neutral');
 const list=$('indicators');list.replaceChildren();if(!d.indicators.length){const li=document.createElement('li');li.className='muted';li.textContent='No configured cues found. This does not establish safety.';list.append(li);}
 for(const i of d.indicators){const li=document.createElement('li'),title=document.createElement('strong'),desc=document.createElement('span');title.textContent=i.title;desc.textContent=i.description;li.append(title,desc);list.append(li);}
}
function resetResult(){chip($('verdict'),'Awaiting input','neutral');$('voteScore').textContent='—';$('voteBar').value=0;$('scoreNote').textContent='Analyze a message to see the five-model decision.';$('votes').replaceChildren();chip($('review'),'No review yet','neutral');$('indicators').replaceChildren();}
async function perform(id,fn){if(busy)return;busy=true;update();status(id,'Processing…');try{await fn();}catch(e){status(id,e.message,true);}finally{busy=false;update();}}
if(hosted)$('preset').addEventListener('change',selectPreset);else{$('message').addEventListener('input',update);$('batch').addEventListener('input',update);$('file').addEventListener('change',update);}
$('example').addEventListener('click',()=>{if(hosted){$('preset').value='challenge-09';selectPreset();}else{$('message').value=sample;update();status('status','Fictional sample loaded.');}});
$('clear').addEventListener('click',()=>{if(hosted)$('preset').value='';$('message').value='';resetResult();status('status','Workspace cleared.');update();});
$('analyze').addEventListener('click',()=>perform('status',async()=>{const d=await json('/predict',hosted?{sample:$('preset').value}:{text:$('message').value});display(d);status('status',hosted?'Server-side analysis complete. Fictional example only.':'Analysis complete. No message text stored by the application.');}));
$('batchAnalyze').addEventListener('click',()=>perform('batchStatus',async()=>{const body=hosted?{samples:presetBatch()}:{texts:$('batch').value.split('\n').map(t=>t.trim()).filter(Boolean)};const d=await json('/predict/batch',body);$('batchRows').replaceChildren();for(const r of d.results){const tr=document.createElement('tr');[r.row,r.decision,pct(r.score),r.review_recommended?'Review':'—'].forEach(x=>td(tr,x));$('batchRows').append(tr);}$('batchTable').hidden=false;status('batchStatus',d.results.length+' messages analyzed.');}));
$('csvExport').addEventListener('click',()=>perform('batchStatus',async()=>{let r;if(hosted){r=await fetch('/predict/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({samples:presetBatch()})});}else{const f=$('file').files[0];if(!f)throw new Error('Choose a CSV file.');if(f.size>240000)throw new Error('CSV must be under 240 KB.');const form=new FormData();form.append('file',f);r=await fetch('/predict/csv',{method:'POST',body:form});}if(!r.ok){const d=await r.json();throw new Error(d.error||'CSV failed');}const u=URL.createObjectURL(await r.blob());const a=document.createElement('a');a.href=u;a.download='spam-review-results.csv';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);if(!hosted)$('file').value='';status('batchStatus','Metadata-only prediction CSV exported.');}));
async function load(){try{
 const d=await json('/metrics');$('accuracy').textContent=pct(d.ensemble.accuracy);$('recall').textContent=pct(d.ensemble.recall);$('precision').textContent=pct(d.ensemble.precision);$('testRows').textContent=d.n;
 $('splitText').textContent=d.rows+' fictional messages · '+d.splits.train.rows+' train / '+d.splits.validation.rows+' validation / '+d.splits.test.rows+' test · '+d.splits.test.groups+' test families.';
 $('modelRows').replaceChildren();for(const [k,v] of Object.entries(d.models)){const tr=document.createElement('tr');[names[k],pct(v.accuracy),pct(v.f1),pct(v.weight)].forEach(x=>td(tr,x));$('modelRows').append(tr);}
 for(const id of ['tn','fp','fn','tp'])$(id).textContent=d.ensemble[id];
 if(d.challenge)$('challenge').textContent='Off-template fictional challenge: '+pct(d.challenge.accuracy)+' accuracy on '+d.challenge.n+' separate examples.';
 }catch(e){status('status','Metrics unavailable: '+e.message,true);}}
update();load();
