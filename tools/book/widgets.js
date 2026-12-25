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

function echoLoss(){
 const r=Number(by('letterShare').value)/100,p=Number(by('letterGuess').value)/100;
 const loss=x=>-(r*Math.log(x)+(1-r)*Math.log(1-x))/2;
 by('shareOut').textContent=r.toFixed(2);
 by('guessOut').textContent=p.toFixed(2);
 by('letterBar').firstElementChild.style.width=(100*p)+'%';
 by('echoValue').textContent='预测 A '+Math.round(100*p)+'%　·　预测 B '+Math.round(100*(1-p))+
  '%　｜　平均损失 '+loss(p).toFixed(6)+'　·　理论下界 '+loss(r).toFixed(6);
}
by('letterShare').oninput=by('letterGuess').oninput=echoLoss;
by('echoBest').onclick=()=>{by('letterGuess').value=by('letterShare').value;echoLoss()};
echoLoss();

function timeline(){
 const w=Number(by('windowMs').value),nic=Number(by('nicRate').value),n=Number(by('tpCalls').value);
 const rows=[['TP 同机',n*.01+96/200,.08+320/nic],['DP 同机',n*.08+192/nic,.01+160/200]];
 const values=rows.map(([label,tp,dp])=>[label,tp,Math.max(0,dp-w)]);
 const total=values.map(([,tp,tail])=>30+tp+tail);
 by('windowOut').textContent=w.toFixed(2)+' ms';
 by('timelines').replaceChildren();
 values.forEach(([label,tp,tail],i)=>{
  const text=document.createElement('div'),bar=document.createElement('div');
  text.textContent=label+'　30 + '+tp.toFixed(2)+' + '+tail.toFixed(2)+' = '+total[i].toFixed(2)+' ms';
  bar.className='timeline';bar.setAttribute('aria-hidden','true');
  for (const segment of [30,tp,tail]){
   const cell=document.createElement('span');
   cell.style.width=(100*segment/60)+'%';
   bar.append(cell);
  }
  by('timelines').append(text,bar);
 });
 const diff=total[0]-total[1];
 by('favored').textContent=Math.abs(diff)<1e-7?'两种布局打平。':
  rows[Number(diff>0)][0]+'每步快 '+Math.abs(diff).toFixed(2)+' ms。';
}
for(const id of ['windowMs','nicRate','tpCalls']) by(id).oninput=timeline;
by('atTie').onclick=()=>{by('windowMs').value='4.84';by('nicRate').value='25';by('tpCalls').value='12';timeline()};
timeline();

function lifetime(){
 const q=Number(by('demand').value);
 by('demandOut').textContent=q+'　·　'+(q*6)+' 亿个位置';
 const models=by('models');
 models.replaceChildren();
 let best,low=Infinity;
 for(const n of [2,4,8,16]){
  const d=64/n-q, label='n = '+n, el=document.createElement('div');
  el.className='model';
  if(d>0){
   const loss=2+.6/Math.sqrt(n)+.6/Math.sqrt(d);
   el.textContent=label+'　训练 '+n*d+'　服务 '+n*q+'　损失 '+loss.toFixed(6);
   if(loss<low){best=[n,el];low=loss}
  }else el.textContent=label+'　没有足够的训练预算';
  models.append(el);
 }
 if(best)best[1].classList.add('optimal');
 by('winner').textContent=best?'候选中最优的是 '+best[0]*1000+' 万参数的模型。':'没有可行候选。试着降低服务需求。';
}
by('demand').oninput=lifetime;
by('trainOnly').onclick=()=>{by('demand').value=0;lifetime()};
by('bothCosts').onclick=()=>{by('demand').value=4;lifetime()};
lifetime();

// Enumerate the 16 × 16 mask directly. check.py compares every case with context.py.
function drawContext(){
 const split=Number(by('cpLengths').value), layout=by('cpLayout').value;
 const owner=Array.from({length:16},(_,i)=>{
  if(layout==='contiguous')return Number(i>=8);
  const perDoc=layout==='document';
  const offset=perDoc && i>=split ? split : 0;
  const n=perDoc ? (i<split ? split : 16-split) : 16;
  return Number(i-offset>=n/4 && i-offset<3*n/4);
 });
 const grid=by('cpGrid'), counts=[[0,0],[0,0]];
 grid.replaceChildren();
 for(let q=0;q<16;q++){
  for(let k=0;k<16;k++){
   const active=k<=q && (q<split)===(k<split);
   const peer=Number(owner[q]!==owner[k]);
   if(active)counts[owner[q]][peer]++;
   const cell=document.createElement('i');
   cell.className=!active?'cpMask':peer?'cpPeer':'cpLocal';
   cell.title='Q'+q+' 在卡 '+owner[q]+'，K'+k+' 在卡 '+owner[k]+(active?'':'（屏蔽）');
   grid.append(cell);
  }
 }
 const result=by('cpCounts');
 result.replaceChildren();
 counts.forEach(([local,remote],rank)=>{
  const row=document.createElement('p');
  row.textContent='卡 '+rank+'　'+local+' + '+remote+' = '+(local+remote)+' 对';
  result.append(row);
 });
 const total=document.createElement('strong');
 total.textContent='逐轮同步工作量　'+(Math.max(counts[0][0],counts[1][0])+Math.max(counts[0][1],counts[1][1]));
 result.append(total);
}
['cpLengths','cpLayout'].forEach(id=>by(id).oninput=drawContext);
drawContext();
