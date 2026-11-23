'use strict';
const $ = id => document.getElementById(id);
let key = sessionStorage.getItem('handsOnGatewayKey') || '', state = null, connected = false, sending = false, syncing = false;
let voice = null, koreanVoices = [];
$('key').value = key;
const labels = {start:'시작',complete:'완료',repeat:'반복 안내',undo_complete:'직전 완료 취소',pause:'일시정지',resume:'재개',end:'작업 종료'};
const statuses = {ready:'시작 전',running:'진행 중',paused:'일시정지',held:'보류',completed:'완료',ended:'종료'};
function controls() {
  document.querySelectorAll('#workspace button').forEach(b => b.disabled = !connected || sending);
  const p = state?.pending;
  const validPending=p && !p.expired && Date.now()/1000 < p.expires_at;
  const canOfferResume=state?.status==='paused' && state?.recovery_action?.action==='resume' && !validPending;
  $('resumeRecovery').hidden=!canOfferResume;
  $('resumeRequest').disabled=!connected || sending || !canOfferResume;
  $('accept').disabled = $('reject').disabled = !connected || sending || !p || p.expired || Date.now()/1000 >= p.expires_at;
  $('ask').disabled = !connected || sending || state?.backend.mode === 'manual_only';
  if(voice) {
    const selected=selectedVoice();
    $('startMic').disabled=!connected || sending || !voice.sttAvailable || !$('speechConsent').checked || !!voice.rec || voice.speaking || !!voice.queued;
    $('finishMic').disabled=$('cancelMic').disabled=!voice.rec;
    $('ask').disabled=$('ask').disabled || !!voice.rec;
    $('speakCurrent').disabled=!connected || sending || !voice.ttsAvailable || !$('ttsEnabled').checked || !selected || (!selected.localService && !$('speechConsent').checked);
    $('stopTts').disabled=!voice.speaking && !voice.queued;
  }
}
function disconnect(message) {connected = false; if(voice)voice.cancel(); $('connection').textContent = message; controls();}
async function api(path, body) {
  const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), 15000);
  try {
    const res = await fetch(path, {method:body ? 'POST':'GET', headers:{Authorization:'Bearer '+key,...(body?{'Content-Type':'application/json'}:{})}, body:body?JSON.stringify(body):undefined, signal:controller.signal});
    const data = await res.json(); if(!res.ok) {const e = new Error(data.message || '요청 오류'); e.status = res.status; throw e;} return data;
  } finally {clearTimeout(timer);}
}
function render(s) {
  if(state && s.revision < state.revision) return;
  if(state && s.revision!==state.revision && voice) voice.cancel();
  state=s; connected=true; $('workspace').hidden=false;
  $('connection').textContent='서버와 연결됨 · 상태 버전 '+s.revision+' · 센서: 가짜';
  $('model').textContent=s.backend.mode==='v2'?'실제 Llama · v2 LoRA':'AI 꺼짐 · 수동 전용';
  showSource(s.last_interpretation);
  $('status').textContent=statuses[s.status]; $('procedure').textContent=s.procedure.title+' · '+s.procedure.version;
  $('step').textContent=s.current_step.order+' / '+s.total_steps+' · '+s.current_step.title;
  $('guide').textContent=s.current_step.guide;
  $('progress').textContent='완료 기록 '+s.completed.length+'개 · 작업자 확인과 센서 근거는 구분해서 저장합니다.';
  $('hold').textContent=s.hold_reason || '';
  $('resumeRecoveryMessage').textContent=s.recovery_action?.message || '';
  $('readings').replaceChildren();
  for(const [name,r] of Object.entries(s.readings)) {const el=document.createElement('div'); el.className='sensor'; el.textContent=(name==='voltage'?'전압':'온도')+': '+(r.value??'연결 끊김')+' '+r.unit+(Date.now()/1000-r.measured_at>5?' · 오래된 값':'')+' (가짜)'; $('readings').append(el);}
  $('pending').hidden=!s.pending;
  if(s.pending) $('proposal').textContent=s.pending.message+(s.pending.expired?' — 만료됨':'');
  $('sensorMode').value=s.sensor_mode; controls();
}
async function sync() {
  if(!key || syncing || sending) return;
  syncing=true;
  try {render(await api('/v1/state')); const log=await api('/v1/events'); $('history').textContent=JSON.stringify(log.events.slice(0,15),null,2);}
  catch(e) {disconnect('연결 확인 필요: '+e.message+' · 요청은 자동 재전송하지 않습니다.');}
  finally {syncing=false;}
}
async function post(path, payload) {
  if(!connected || sending) return;
  if(voice)voice.cancel();
  sending=true; controls();
  const body={...payload,request_id:crypto.randomUUID(),expected_revision:state.revision};
  try {
    const data=await api(path,body);render(data.state);$('response').textContent=data.message;showSource(data.interpretation);
    let spoken=data.message;
    if(data.kind==='confirmation_required') spoken+=' 실행하려면 화면의 내용 확인, 실행 버튼을 눌러 주세요.';
    if(data.kind==='executed' && data.state.status==='running') spoken+=' 현재 '+data.state.current_step.order+'단계. '+data.state.current_step.guide;
    speak(spoken);
  }
  catch(e) {
    $('response').textContent=e.message+' 상태를 다시 읽고 확인하세요.';
    if(!e.status || e.status===401 || e.status>=500) disconnect('요청 결과 확인 필요. 서버 기록을 다시 읽으세요.');
  } finally {sending=false;controls();await sync();}
}
for(const [action,label] of Object.entries(labels)) {const b=document.createElement('button');b.textContent=label;b.className='secondary';b.addEventListener('click',()=>post('/v1/manual',{action}));$('manual').append(b);}
$('connectButton').onclick=async()=>{key=$('key').value.trim();sessionStorage.setItem('handsOnGatewayKey',key);await sync();};
$('logout').onclick=()=>{key='';state=null;sessionStorage.removeItem('handsOnGatewayKey');$('key').value='';$('workspace').hidden=true;disconnect('연결 키를 지웠습니다. 서버의 작업 기록은 유지됩니다.');};
$('utterance').onsubmit=e=>{e.preventDefault();if(!$('ask').disabled)post('/v1/interpret',{text:$('text').value});};
$('accept').onclick=()=>post('/v1/confirm',{proposal_id:state.pending.id,accept:true});
$('reject').onclick=()=>post('/v1/confirm',{proposal_id:state.pending.id,accept:false});
$('changeSensor').onclick=()=>post('/v1/demo/sensors',{mode:$('sensorMode').value});
$('refresh').onclick=sync;
$('resumeRequest').onclick=()=>{if(!$('resumeRequest').disabled)post('/v1/manual',{action:'resume'});};
function selectedVoice() {return koreanVoices.find(v=>v.voiceURI===$('ttsVoice').value);}
function showSource(info) {
  const label={rule:'규칙 처리 · v2 미호출',v2:'v2 처리 · 로컬 모델 해석',manual:'수동 처리 · v2 미호출',system:'시스템 처리',unavailable:'모델 사용 불가'};
  $('processingSource').textContent='명령 해석 경로: '+(label[info?.source] || '요청 전')+(info?.rule_id?' · '+info.rule_id:'');
}
function voiceList() {
  const previous=$('ttsVoice').value;
  koreanVoices=voice.voices().sort((a,b)=>Number(b.localService)-Number(a.localService));
  $('ttsVoice').replaceChildren();
  for(const v of koreanVoices) {const option=document.createElement('option');option.value=v.voiceURI;option.textContent=v.name+' · '+(v.localService?'기기 음성':'원격 / 외부 처리 가능');$('ttsVoice').append(option);}
  if(koreanVoices.some(v=>v.voiceURI===previous))$('ttsVoice').value=previous;
  if(!koreanVoices.length) {const option=document.createElement('option');option.value='';option.textContent='한국어 음성 없음 / 로딩 중';$('ttsVoice').append(option);}
  voiceInfo();controls();
}
function voiceInfo() {
  const selected=selectedVoice();
  $('voiceInfo').textContent=!selected?'한국어 음성을 찾지 못했습니다. macOS 음성 목록과 브라우저를 확인하세요. 영어 음성으로 자동 대체하지 않습니다.':selected.localService?'브라우저가 기기 제공 음성으로 보고했습니다. 전체 STT·TTS 오프라인 동작을 보장하는 것은 아닙니다.':'원격 음성입니다. 읽을 문장이 외부 처리될 수 있어 위 동의가 필요합니다.';
}
function speak(text) {
  if(!$('ttsEnabled').checked || !voice)return;
  const selected=selectedVoice();
  if(!selected){$('speechStatus').textContent='한국어 TTS 음성을 찾지 못했습니다. 화면 안내를 확인하세요.';return;}
  if(!selected.localService && !$('speechConsent').checked){$('speechStatus').textContent='원격 TTS는 외부 처리 동의가 필요합니다. 기기 음성을 선택하거나 화면 안내를 사용하세요.';return;}
  voice.speak(text,selected);
}
voice=new HandsOnVoice(window, {
  canListen:()=>connected && !sending && $('speechConsent').checked && !document.hidden,
  canSpeak:v=>connected && !document.hidden && $('ttsEnabled').checked && (v.localService || $('speechConsent').checked),
  status:message=>{$('speechStatus').textContent=message;},
  preview:text=>{$('speechPreview').textContent=text || '말소리를 기다리고 있습니다…';},
  draft:text=>{$('text').value=text;$('speechPreview').textContent='확정: '+text;},
  change:controls
});
$('speechSupport').textContent='STT: '+(voice.sttAvailable?'브라우저 API 감지됨 (한국어 인식·권한·네트워크 실제 시험 필요)':'미지원 또는 안전한 연결 아님 — 텍스트 입력 사용')+' / TTS: '+(voice.ttsAvailable?'브라우저 API 감지됨':'미지원 — 화면 안내 사용');
$('speechConsent').onchange=()=>{if(!$('speechConsent').checked)voice.cancel();controls();};
$('ttsEnabled').onchange=()=>{if(!$('ttsEnabled').checked)voice.stopSpeech();else if(state)speak(state.current_step.guide);controls();};
$('ttsVoice').onchange=()=>{voice.stopSpeech();voiceInfo();controls();};
$('startMic').onclick=()=>{if(!$('startMic').disabled){$('speechPreview').textContent='말소리를 기다리고 있습니다…';voice.start();}};
$('finishMic').onclick=()=>voice.stop(false);
$('cancelMic').onclick=()=>{voice.stop(true);$('speechStatus').textContent='말하기를 취소했습니다. 인식 문장은 반영하지 않습니다.';};
$('text').addEventListener('input',()=>{if(voice.rec)voice.stop(true);});
$('speakCurrent').onclick=()=>{if(state)speak(state.current_step.order+'단계. '+state.current_step.guide);};
$('stopTts').onclick=()=>{voice.stopSpeech();$('speechStatus').textContent='음성 안내를 중지했습니다.';};
if(voice.ttsAvailable)voice.synth.addEventListener('voiceschanged',voiceList);
voiceList();
document.addEventListener('visibilitychange',()=>{if(document.hidden)voice.cancel();});
window.addEventListener('pagehide',()=>voice.cancel());
window.addEventListener('offline',()=>disconnect('연결 끊김 · 모든 실행 버튼 잠금'));
window.addEventListener('online',sync);
setInterval(()=>{controls();sync();},3000);sync();
