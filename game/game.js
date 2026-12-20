const $=id=>document.getElementById(id);
const words={left:'왼쪽',right:'오른쪽',duck:'몸 낮추기'};
const arrows={left:'←',right:'→',duck:'↓'};
const prompts={left:'←  왼쪽으로 피하기',right:'오른쪽으로 피하기  →',duck:'↓  몸 낮추기'};
const clips=motion.clips, video=$('video'), ctx=$('pose').getContext('2d');
const pad=n=>String(n).padStart(2,'0'), pct=n=>(n*100).toFixed(1)+'%';
const isAI=()=>$('ai').classList.contains('active');
let idx=0, results=[], manualMap=[], inputTime=0, elapsed=0, t=0, playing=false;
let target, guess, move, last, state, fallback=false, serial=0, choice=null;
function count(){return results.filter(v=>v===true).length}
function stage(s){
  state=s; $('status').textContent=s;
}
function cue(msg,cls=''){
  $('cue').textContent=msg; $('cue').className='cue '+cls;
}
function bars(){
  $('bars').replaceChildren();
  for(const label of ['left','right','duck']){
    const p=guess.probs[motion.labels.indexOf(label)];
    const item=document.createElement('div');
    item.className='bar'+(label===guess.action?' winner':'');
    item.innerHTML='<span>'+words[label]+'</span><i><u style="width:'+(p*100)+'%"></u></i><b>'+(pct(p))+'</b>';
    $('bars').append(item)
  }
  $('prediction').textContent='예측  '+arrows[guess.action]+' '+words[guess.action]+' · '+pct(guess.confidence);
}
function refresh(){
  $('score').textContent=String(100*count()).padStart(4,'0');
  $('no').textContent=pad(idx+1);
  $('prev').disabled=idx===0; $('next').disabled=idx===11;
  $('play').innerHTML=playing?'Ⅱ &nbsp; 일시정지':(state==='완료'?'↻ &nbsp; 다시 시작':state==='결과'?'↻ &nbsp; 다시 보기':(elapsed>0?'▶ &nbsp; 이어서':'▶ &nbsp; 시작'));
  for(const [i,btn] of [...$('rounds').children].entries()){
    btn.className=(i===idx?'current ':'')+(results[i]===undefined?'':results[i]?'pass':'miss');
    btn.setAttribute('aria-current',i===idx?'true':'false')
  }
}
// 관절 좌표는 원본 영상과 같은 세로 화면 기준이다. 좌우 반전을 적용하지 않는다.
function pose(){
  ctx.clearRect(0,0,540,960);
  if(!isAI() || (!$('skeleton').checked && !fallback))return;
  const clip=clips[idx], frames=clip.points;
  const seconds=fallback?elapsed:video.currentTime;
  const points=frames[Math.min(frames.length-1,Math.floor(seconds*clip.fps))];
  const xy=i=>[points[i][0]*.054,points[i][1]*.096];
  ctx.lineCap='round';ctx.shadowColor='#111831';ctx.shadowBlur=5;
  for(const chain of [[11,12,24,23,11],[15,13,11],[16,14,12],[23,25,27,31,29,27],[24,26,28,32,30,28]]){
    ctx.beginPath();ctx.lineWidth=5;ctx.strokeStyle='#60ffe0';
    chain.forEach((j,i)=>i?ctx.lineTo(...xy(j)):ctx.moveTo(...xy(j)));ctx.stroke()
  }
  for(const j of [0,11,12,13,14,15,16,23,24,25,26,27,28]){
    ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(...xy(j),7,0,Math.PI*2);ctx.fill()
  }
  if(fallback){ctx.beginPath();ctx.arc(...xy(0),28,0,Math.PI*2);ctx.stroke()}
}
function noVideo(){
  fallback=true;video.hidden=true;$('source').textContent='관절 재생';$('skeleton').disabled=true;pose()
}
function playVideo(){
  const ticket=serial;
  video.play().catch(e=>{if(ticket===serial && playing && e.name!=='AbortError')noVideo()})
}
function load(i,start=false){
  serial++;video.pause();idx=i;elapsed=0;choice=null;move=null;playing=false;
  $('end').hidden=true;$('progress').style.width='0%';stage('준비');
  if(isAI()){
    const clip=clips[i]; target=clip.target; inputTime=clip.points.length/clip.fps;
    guess=predict(clip.input,$('method').value);
    $('clipNo').textContent=(clip.points.length)+' 프레임';
    $('clipName').textContent=clip.id+'.mp4';$('source').textContent='영상 '+pad(i+1);
    fallback=false;video.hidden=false;$('skeleton').disabled=false;
    video.onerror=()=>{if(isAI())noVideo()};
    video.src='../../game-clips/'+clip.id+'.mp4';
    video.load();bars();
  }else{
    target=manualMap[i];inputTime=2.45-i*.085;
  }
  cue(prompts[target]);refresh();paint();if(start)toggle()
}
function startMode(ai){
  $('ai').classList.toggle('active',ai);$('hand').classList.toggle('active',!ai);
  for(const id of ['analysis','continuous','playlist','prev','next'])$(id).hidden=!ai;
  for(const id of ['manual','keys'])$(id).hidden=ai;
  $('guide').firstChild.textContent=ai?'녹화 영상 한 편의 전체 예측입니다. 촬영한 사람의 왼쪽이 게임의 왼쪽입니다. ':'직접 플레이 기록은 모델 평가에 포함되지 않습니다. ';
  manualMap=Array.from({length:12},()=>motion.labels[Math.floor(Math.random()*3)]);
  results=[];load(0)
}
function toggle(){
  if(playing){playing=false;video.pause();$('status').textContent='일시정지';refresh();return}
  if(state==='완료') startMode(isAI());
  if(state==='결과')load(idx);
  if(state==='준비'){
    stage(isAI()?'영상 입력':'방향 선택');
    results[idx]=undefined;
    // 사전 촬영한 한 편 전체를 분류했으므로 재생 중에도 예측을 표시한다.
  }
  $('status').textContent=state;
  playing=true;last=performance.now();
  if(isAI() && !fallback && !move && state==='영상 입력' && !video.ended)playVideo();
  refresh()
}
function choose(action){
  if(isAI()||!playing||state!=='방향 선택')return;
  choice=action;cue('선택  '+arrows[action]+' '+words[action])
}
// 3개 차선의 차단벽 또는 머리 높이의 막대와 충돌하는지 검사한다.
function dodged(course,lane,duck){
  if(course==='duck')return duck;
  const blocked=course==='left'?[0,1]:[-1,0];
  return !blocked.includes(lane);
}
function laneFor(action){return action==='left'?-1:action==='right'?1:0}
function step(dt){
  if(state==='영상 입력' && !fallback){
    elapsed=video.ended?inputTime:Math.min(video.currentTime,inputTime);
  }else elapsed+=dt;
  if(elapsed>=inputTime && (state==='영상 입력'||state==='방향 선택')){
    move=isAI()?guess.action:choice;
    if(isAI())video.pause()
    stage(isAI()?'모델 예측':'이동');
    cue(move?(isAI()?'예측  ':'선택  ')+arrows[move]+' '+words[move]:'입력 없음')
  }
  if(elapsed>=inputTime+1 && (state==='모델 예측'||state==='이동')){
    const pass=dodged(target,laneFor(move),move==='duck');
    results[idx]=pass;stage('판정');refresh();
    cue(pass?'회피 성공   +100':'충돌  ·  '+words[target]+' 필요',pass?'good':'bad')
  }
  if(elapsed>=inputTime+3.25){
    if(isAI() && !$('auto').checked){playing=false;stage('결과');refresh()}
    else if(idx<11) load(idx+1,true);
    else{
      playing=false;stage('완료');$('end').hidden=false;
      $('outcome').textContent=(count()*100)+' PTS';
      $('summary').textContent=(isAI()?$('method').selectedOptions[0].text:'직접 플레이')+' · '+results.filter(v=>v!==undefined).length+'회 시도 중 '+count()+'회 성공';
      refresh()
    }
  }
}
function paint(){
  if(isAI())pose();
  let after=elapsed-inputTime;
  const u=Math.min(1,Math.max(0,after/.72)),ease=u*u*(3-2*u);
  const failed=after>=1 && results[idx]===false;
  let depth=after<0?.49+.15*elapsed/inputTime:.64+.36*after;
  if(after>1)depth=failed?.94:1+Math.min(2,2.4*(after-1));
  const lane=laneFor(move);
  drawScene(t,target,depth,lane*ease,move==='duck'?ease:0,Math.sin(Math.PI*u)*lane,failed && after<1.6);
  $('progress').style.width=Math.min(100,elapsed/(inputTime+3.25)*100)+'%';
}
function tick(now){
  const dt=Math.min(.1,Math.max(0,(now-last)/1000));last=now;
  if(playing){t+=dt;step(dt);paint()}
  requestAnimationFrame(tick)
}
clips.forEach((clip,i)=>{
  const button=document.createElement('button');
  button.innerHTML='<small>'+pad(i+1)+'</small><b>'+arrows[clip.target]+'</b>';
  button.title=clip.id+' · '+words[clip.target];button.setAttribute('aria-label',button.title);
  button.onclick=()=>load(i,true);$('rounds').append(button)
});
$('play').onclick=toggle;$('again').onclick=toggle;
$('prev').onclick=()=>load(idx-1,playing);$('next').onclick=()=>load(idx+1,playing);
$('reset').onclick=()=>startMode(isAI());
$('ai').onclick=()=>startMode(true);$('hand').onclick=()=>startMode(false);
$('method').onchange=()=>{results=[];load(idx)};
$('skeleton').onchange=pose;
for(const btn of $('keys').children)btn.onclick=()=>choose(btn.dataset.key);
document.addEventListener('keydown',event=>{
  if(event.repeat || (event.target.matches('select,input') && isAI()))return;
  if(event.code==='Space'){event.preventDefault();toggle()}
  const action={ArrowLeft:'left',ArrowRight:'right',ArrowDown:'duck'}[event.code];
  if(action && !isAI()){event.preventDefault();choose(action)}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing)toggle()});
video.onloadeddata=pose;
const params=new URLSearchParams(location.search);
if(params.get('model')==='base')$('method').value='base';
startMode(true);
const number=Number(params.get('clip'));
if(Number.isInteger(number)&&number>=1&&number<=clips.length){
  $('auto').checked=false;
  load(number-1)
}
requestAnimationFrame(tick);

