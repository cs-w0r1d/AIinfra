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
