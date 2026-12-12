function replayTensors(){
 const row=records.parity.cases[by('fault').value].rows.find(r=>r.request==by('sequence').value && r.t==by('step').value);
 by('stepVal').value='t = '+row.t;
 const grid=by('stages'); grid.replaceChildren();
 for (const [name,value] of Object.entries(row.max_abs)) {
  const cell=document.createElement('div');
  cell.className=value>records.parity.atol?'bad':'ok';
  cell.textContent=name;
  let number=document.createElement('b');number.textContent=value.toExponential(1);
  cell.append(number);grid.append(cell)
 }
 by('diverge').textContent=row.first_stage?'首个偏离位置　'+row.first_stage:'所有阶段均在容差内';
 by('diff').textContent='参考首选词 '+row.reference_top1+'　缓存首选词 '+row.cached_top1+'　KL '+row.kl_nats.toExponential(3)+' nats'
}
['fault','step','sequence'].forEach(id=>by(id).oninput=replayTensors);replayTensors();
function rescore(){
 const ttft=Number(by('first').value),e2e=Number(by('last').value);
 by('firstVal').value=ttft+' ms'; by('lastVal').value=e2e+' ms';
 const plot=by('bands');plot.replaceChildren();
 const eligible=[];
 for(const k of ['unlimited','bounded']){
  const name=k==='unlimited'?'无界等待':'有界等待';
  const series=records.gateway.trials.filter(t=>t.policy===k);
  const all=series.flatMap(t=>t.rows);
  const ontime=r=>r.status===200 && r.ttft_ms<=ttft && r.e2e_ms<=e2e;
  const speeds=series.map(t=>t.rows.filter(ontime).length/t.seconds).sort((a,b)=>a-b);
  const speed=(speeds[1]+speeds[2])/2;
  const pass=all.filter(ontime).length, rejected=all.filter(r=>r.status===429).length;
  const weak=Math.min(...['fast','slow'].map(kind=>{let group=all.filter(r=>r.kind===kind);return group.filter(ontime).length/group.length}));
  if(weak>=.8 && rejected/all.length<=.05)eligible.push(name);
  const heading=document.createElement('strong');
  heading.textContent=name+'　'+speed.toFixed(2)+' 请求/s';
  const bar=document.createElement('div');bar.className='slices';
  [pass,all.length-pass-rejected,rejected].forEach(count=>{const piece=document.createElement('div');piece.style.width=100*count/all.length+'%';bar.append(piece)});
  plot.append(heading,bar,'达标 '+pass+'　超时 '+(all.length-pass-rejected)+'　拒绝 '+rejected+'　较弱类别达标 '+(100*weak).toFixed(1)+'%')
 }
 by('advice').textContent='约束为拒绝率 ≤ 5% 且快慢两类各自达标率 ≥ 80%。满足条件的策略为 '+(eligible.join('、')||'无')+'。'
}
by('first').oninput=by('last').oninput=rescore;
by('strict').onclick=()=>{by('first').value=75;by('last').value=145;rescore()};
by('loose').onclick=()=>{by('first').value=180;by('last').value=240;rescore()};
rescore();
function simulateBandwidth(){
 const b=Number(by('bandwidth').value),f=Number(by('overhead').value),c=Number(by('recompute').value);
 by('bandwidthShow').value=b+' Gbps';
 by('overheadShow').value=f+' ms'; by('recomputeShow').value=c+' ms';
 const hist=records.prefix[by('workload').value];
 const diff=c-64*1024*1024*8/(b*1e6);
 let n=0,wins=0,allDelta=0,selectedDelta=0;
 hist.forEach((count,k)=>{
  n+=count;
  if(!k)return;
  const saved=k*diff-f;
  if(saved>0){wins+=count;selectedDelta+=saved*count}
  allDelta+=saved*count
 });
 const min=diff>0?Math.floor(f/diff)+1:null;
 by('threshold').textContent=min?'至少 '+min+' 块才值得远取':'传一块已不比重算快';
 [wins,n-wins-hist[0],hist[0]].forEach((v,i)=>by('pulled').children[i].style.width=(v/n*100)+'%');
 by('hitInfo').textContent='远取 '+wins+' 条　命中后本地算 '+(n-wins-hist[0])+' 条　未命中 '+hist[0]+' 条';
 const fmt=x=>(x>=0?'省 ':'多花 ')+Math.abs(x/n).toFixed(4)+' ms';
 by('tradeoff').textContent='相对全部本地重算，按每个到达请求平均，命中全拉'+fmt(allDelta)+'，按门槛选择'+fmt(selectedDelta)+'。'
}
['bandwidth','overhead','recompute','workload'].forEach(id=>by(id).oninput=simulateBandwidth);
by('slowNetwork').onclick=()=>{by('bandwidth').value=24;simulateBandwidth()};
by('defaultNetwork').onclick=()=>{
 by('workload').value='conversation';by('bandwidth').value=100;by('overhead').value=5;by('recompute').value=6;simulateBandwidth()
};
simulateBandwidth();
const study=all('#viva details');
function markReview(){
 const sums={A:0,B:0},retry=[]; let marked=0;
 study.forEach(card=>{
  const key=card.dataset.code,v=card.querySelector('select').value;
  if(v!==''){sums[key[2]]+=Number(v);marked++}
  if(v===''||Number(v)<2) retry.push(card)
 });
 by('totalMark').textContent='已评 '+marked+' / 24　A '+sums.A+'　B '+sums.B+'　合计 '+(sums.A+sums.B)+' / 72';
 by('retryList').textContent=retry.length?'未评或低于 2 分的题　'+retry.map(x=>x.dataset.code).join('　'):'已全部完成。隔两天换一组数字，再检查一次。';
 by('nextWeak').disabled=!retry.length;
 by('nextWeak').onclick=()=>retry[0]?.scrollIntoView({block:'center'})
}
study.forEach(card=>{
 const code=card.querySelector('summary').textContent.trim().slice(0,3);
 card.dataset.code=code;
 const score=document.createElement('select'),bar=document.createElement('label');
 bar.className='selfgrade';bar.textContent=code+'　自评　';
 score.add(new Option('未评',''));[0,1,2,3].forEach(i=>score.add(new Option(i+' 分',String(i))));
 const key='aiinfra-v3-viva-'+code;
 try{score.value=localStorage.getItem(key)??''}catch{}
 score.onchange=()=>{try{localStorage.setItem(key,score.value)}catch{}markReview()};
 bar.append(score);card.append(bar)
});
by('fold').onclick=()=>study.forEach(el=>el.open=false);
markReview();
function showDistribution(){
 const a=Number(by('draftA').value),q=[a,30,70-a],target=[50,30,20];
 by('draftAVal').value=a+'%';
 const accepted=q.map((v,i)=>Math.min(v,target[i]));
 const remaining=target.map((v,i)=>v-accepted[i]);
 const reject=remaining.reduce((s,v)=>s+v,0);
 const wrong=accepted.map((v,i)=>v+reject*target[i]/100);
 const correct=accepted.map((v,i)=>v+remaining[i]);
 const gap=wrong.reduce((s,v,i)=>s+Math.abs(v-target[i]),0)/2;
 const out=by('distBars');out.replaceChildren();
 const names=['草稿','按正缺口补抽','直接从目标重抽'];
 [q,correct,wrong].forEach((dist,j)=>{
  const tag=document.createElement('p'),bar=document.createElement('div');
  tag.textContent=names[j]+'　'+dist.map((v,i)=>'ABC'[i]+' '+Number(v.toFixed(1))+'%').join('　');
  bar.className='slices';bar.setAttribute('aria-hidden','true');
  dist.forEach(x=>{const block=document.createElement('div');block.style.width=x+'%';bar.append(block)});
  out.append(tag,bar)
 });
 by('tv').textContent='拒绝率 '+reject+'%　错误重抽的总变差距离 '+(gap/100).toFixed(3);
 by('massNote').textContent=reject?'正确策略把所有拒绝事件补给 '+(a>50?'C':'A')+'。总变差距离等于三个词与目标概率的绝对差之和的一半。':'每个草稿都接受，没有概率需要补回。'
}
by('draftA').oninput=showDistribution;
by('sameDraft').onclick=()=>{by('draftA').value=50;showDistribution()};
by('omitC').onclick=()=>{by('draftA').value=70;showDistribution()};
showDistribution();

function initPictures(){
 const cards=all('#pictures .pic');
 const index=document.createElement('div');
 index.className='pic-index';
 cards[0].before(index);
 function add(parent,tag,text,cls=''){
  const item=document.createElement(tag);
  item.textContent=text;
  if(cls)item.className=cls;
  parent.append(item);
  return item;
 }
 const score=add(index,'strong','','pic-score');
 const links=add(index,'div','','pic-links');
 const reset=add(index,'button','重新答题');
 const actions=[];
 const count=()=>{
  const correct=cards.filter(section=>section.dataset.result==='yes').length;
  score.textContent='已答对 '+correct+' / '+cards.length;
 };
 cards.forEach((card,i)=>{
  const row=records.quizzes[i], key='aiinfra-pic-4-'+row.id;
  const link=add(links,'a',card.querySelector('h2').textContent);
  link.href='#pictures:'+card.id;
  const img=card.querySelector('img');
  const tools=add(card,'div','','pic-tools');
  card.querySelector('figure').after(tools);
  const file=img.src.startsWith('data:image/png')?'png':'svg';
  const save=add(tools,'a','保存原图 · '+file.toUpperCase());
  save.href=img.src;
  save.download='AIinfra-'+card.id+'.'+file;
  add(tools,'a','返回图解目录 ↑').href='#pictures';

  const quiz=add(card,'div','','quiz');
  const question=add(quiz,'p','看图自测　'+row.question);
  question.id='q-'+card.id;
  quiz.setAttribute('role','group');
  quiz.setAttribute('aria-labelledby',question.id);
  const choices=row.options.map((opt,j)=>'ABC'[j]+'　'+opt);
  const buttons=choices.map(text=>add(quiz,'button',text));
  const note=add(quiz,'div','','explanation');
  note.setAttribute('role','status');
  function mark(j){
   const selected=Number.isInteger(j)&&j>=0&&j<buttons.length;
   const correct=j===row.answer;
   card.dataset.result=selected?(correct?'yes':'no'):'';
   link.dataset.result=card.dataset.result;
   buttons.forEach((btn,k)=>btn.setAttribute('aria-pressed',String(j===k)));
   note.textContent=selected?((correct?'答对了。':'再想一想。')+row.why[j]):'';
  }
  buttons.forEach((btn,j)=>btn.onclick=()=>{
   mark(j);
   count();
   try{localStorage.setItem(key,String(j))}catch{}
  });
  actions.push(()=>{
   mark(null);
   try{localStorage.removeItem(key)}catch{}
  });
  let value=null;
  try{value=localStorage.getItem(key)}catch{}
  mark(value===null?null:Number(value));

  const printed=add(card,'div','','print-quiz');
  add(printed,'p',question.textContent);
  add(printed,'p',choices.join('　　 '));
  add(printed,'p','答案 '+ 'ABC'[row.answer]+'　'+row.why[row.answer]);
 });
 count();
 reset.onclick=()=>{actions.forEach(clear=>clear());count()};
 if(location.hash.startsWith('#pictures:')) window.addEventListener('load',route,{once:true});
}
initPictures();
