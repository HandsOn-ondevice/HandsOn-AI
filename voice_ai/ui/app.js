const $=id=>document.getElementById(id);
let cases=[], currentRecording=null, recorder=null, chunks=[], stream=null, busy=false;
const labels={ready:"준비",running:"진행",held:"보류",paused:"일시정지",completed:"완료",ended:"종료"};
function status(message){$("message").textContent=message}
async function api(url,body){
  const response=await fetch(url,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await response.json();
  if(!response.ok)throw new Error(data.message||data.error||"연결 실패");
  $("connection").textContent="로컬 서버 연결됨";
  return data;
}
function showState(s){
  $("state").textContent=labels[s.status]||s.status;
  $("step-number").textContent=String(s.current_step).padStart(2,"0");
  $("step-title").textContent=s.step.title;
  $("step-instruction").textContent=s.step.instruction;
  $("progress").style.width=(s.completed_steps.length/7*100)+"%";
  $("sensor-mode").value=s.sensor_mode;
  $("hold-reason").hidden=!s.hold_reason;
  $("hold-reason").textContent=s.hold_reason||"";
  const names={voltage:"전압",temperature:"온도",current:"전류"};
  $("sensor-readings").replaceChildren(...s.sensors.filter(r=>names[r.id]).map(r=>{
    const box=document.createElement("div");box.className="sensor";
    const name=document.createElement("span");name.textContent=names[r.id]+" · 모의";
    const value=document.createElement("b");value.textContent=r.value===null?"연결 끊김":r.value+" "+(r.unit==="degC"?"°C":r.unit);
    const quality=document.createElement("small");quality.textContent=r.age_s>2?"갱신 중단":r.quality==="ok"?"정상 연결":"미연결";
    box.append(name,value,document.createElement("br"),quality);return box;
  }));
  $("events").replaceChildren(...s.events.slice(-18).reverse().map(e=>{
    const li=document.createElement("li");li.textContent=new Date(e.at).toLocaleTimeString()+" · "+e.event+" · "+e.step+"단계";return li;
  }));
}
function showReply(data){
  $("output").textContent=JSON.stringify(data,null,2);
  $("reply").textContent=data.reply_text||data.prediction?.question||"명령 해석 결과를 확인해 주세요";
  if(data.session)showState(data.session);
  if($("browser-tts").checked&&"speechSynthesis"in window&&data.reply_text){
    speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(data.reply_text);u.lang="ko-KR";speechSynthesis.speak(u);
  }
}
async function send(text){
  if(busy)return;
  busy=true;$("send").disabled=true;
  try{
    const data=await api("/v1/session/commands",{text,request_id:crypto.randomUUID(),recording_id:currentRecording});
    showReply(data);status("텍스트 입력 처리 · 규칙 비교군 / 모의 응답");
  }catch(error){$("connection").textContent="연결 확인 필요";status(error.message+" · 완료 명령을 자동 재전송하지 않았습니다")}
  finally{busy=false;$("send").disabled=false}
}
$("send").onclick=()=>send($("text").value);
$("quick").onclick=e=>{if(e.target.dataset.text){$("text").value=e.target.dataset.text;send(e.target.dataset.text)}};
$("recheck").onclick=()=>send("현재 단계 기준을 다시 검사해줘");
$("sync").onclick=async()=>{try{showState(await api("/v1/session"));status("서버의 저장 상태로 동기화했습니다")}catch(e){status(e.message)}};
$("sensor-mode").onchange=async e=>{try{showState(await api("/v1/mock/sensors",{mode:e.target.value}));status("모의 센서 상황 변경")}catch(err){status(err.message)}};
function selectCase(){
  const c=cases[+$("case-list").value];
  $("case-text").textContent=c.text;
  $("expected").textContent=JSON.stringify(c.expected,null,2);
  $("actual").textContent="아직 실행하지 않았습니다";
}
$("case-list").onchange=selectCase;
$("interpret").onclick=async()=>{
  const c=cases[+$("case-list").value];if(!c)return;
  try{const result=await api("/v1/command/interpret",{text:c.text,context:c.context});$("actual").textContent=JSON.stringify(result.prediction,null,2);status("해석만 요청했습니다 · 작업 상태 유지")}catch(e){status(e.message)}
};
$("record").onclick=async()=>{
  if(recorder&&recorder.state==="recording"){recorder.stop();$("record").disabled=true;return}
  if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder){$("recording-status").textContent="이 브라우저에서 녹음을 지원하지 않습니다 텍스트 입력을 사용해 주세요";return}
  try{
    stream=await navigator.mediaDevices.getUserMedia({audio:true});
    recorder=new MediaRecorder(stream);chunks=[];
    recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
    recorder.onstop=async()=>{
      stream.getTracks().forEach(t=>t.stop());
      try{
        const blob=new Blob(chunks,{type:recorder.mimeType});
        const response=await fetch("/v1/audio/recordings",{method:"POST",headers:{"Content-Type":blob.type},body:blob});
        const data=await response.json();if(!response.ok)throw new Error(data.message||"저장 실패");
        currentRecording=data.recording_id;
        $("audio").src=data.audio_url;$("audio").hidden=false;
        $("recording-status").textContent="녹음 파일 저장 완료 · STT 미실행 · 직접 입력할 텍스트와 연결할 수 있어요";
      }catch(e){$("recording-status").textContent=e.message}
      $("record").textContent="녹음 시작";$("record").disabled=false;
    };
    recorder.start();$("record").textContent="녹음 종료";$("recording-status").textContent="녹음 중 · 버튼을 눌러 저장하세요";
  }catch(e){stream?.getTracks().forEach(t=>t.stop());$("recording-status").textContent="마이크를 사용할 수 없어요 "+e.name+" · 텍스트로 계속할 수 있습니다"}
};
window.addEventListener("pagehide",()=>stream?.getTracks().forEach(t=>t.stop()));
async function initialize(){
  try{
    const [state,evaluation]=await Promise.all([api("/v1/session"),api("/v1/evaluation/cases")]);showState(state);cases=evaluation.cases;
    $("case-list").replaceChildren(...cases.map((c,i)=>{const o=document.createElement("option");o.value=i;o.textContent=c.case_id+" · "+c.category;return o}));selectCase();
    status("준비 완료");
  }catch(e){$("connection").textContent="서버 연결 실패";status(e.message)}
}
initialize();
