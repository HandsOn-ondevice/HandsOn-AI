/* Offline speech-API doubles: no microphone, remote speech service, or model. */
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {HandsOnVoice}=require('./ui/voice.js');
function fixture(options={}) {
  const timers=new Map(), drafts=[], previews=[], messages=[], spoken=[], recognitions=[];
  let timerID=0, consent=true, connected=true;
  class Recognition {
    constructor(){recognitions.push(this);}
    start(){if(options.startFails)throw new Error('denied');this.onstart?.();}
    stop(){this.stopCalled=true;}
    abort(){this.abortCalled=true;}
    result(text,final=true){const result=[{transcript:text}];result.isFinal=final;this.onresult({results:[result]});}
    end(){this.onend();}
  }
  const local={name:'한국어',lang:'ko-KR',localService:true,voiceURI:'local-ko'};
  const remote={name:'원격 한국어',lang:'ko-KR',localService:false,voiceURI:'remote-ko'};
  const env={isSecureContext:true,SpeechRecognition:Recognition,
    SpeechSynthesisUtterance:class{constructor(text){this.text=text;}},
    speechSynthesis:{getVoices:()=>[local,remote,{lang:'en-US',voiceURI:'en'}],cancel(){},speak(u){spoken.push(u);}},
    setTimeout(fn,ms){const id=++timerID;timers.set(id,{fn,ms});return id;},clearTimeout(id){timers.delete(id);}};
  if(options.unsupported){delete env.SpeechRecognition;delete env.speechSynthesis;}
  if(options.insecure)env.isSecureContext=false;
  const voice=new HandsOnVoice(env,{canListen:()=>consent&&connected,canSpeak:v=>connected&&(v.localService||consent),
    status:m=>messages.push(m),change:()=>{},preview:t=>previews.push(t),draft:t=>drafts.push(t)});
  return {voice,env,local,remote,drafts,previews,messages,spoken,recognitions,timers,
    consent(v){consent=v;},connected(v){connected=v;},expire(ms){for(const [id,t] of [...timers])if(t.ms===ms){timers.delete(id);t.fn();}}};
}
test('STT unsupported and insecure contexts remain non-recording',()=>{
  for(const opts of [{unsupported:true},{insecure:true}]){const f=fixture(opts);assert.equal(f.voice.start(),false);assert.equal(f.recognitions.length,0);}
});
test('explicit consent required before microphone start',()=>{
  const f=fixture();f.consent(false);assert.equal(f.voice.start(),false);assert.equal(f.recognitions.length,0);
});
test('final transcript only fills draft after end; no execution callback exists',()=>{
  const f=fixture();f.voice.start();const r=f.recognitions[0];r.result('작업',false);assert.deepEqual(f.drafts,[]);
  r.result('작업 시작해');assert.deepEqual(f.drafts,[]);r.end();assert.deepEqual(f.drafts,['작업 시작해']);
  assert.equal(r.lang,'ko-KR');assert.equal(r.continuous,false);assert.equal(f.voice.rec,null);
});
test('abort discards delayed recognition results',()=>{
  const f=fixture();f.voice.start();const r=f.recognitions[0];r.result('완료');f.voice.stop(true);r.result('완료했어');r.end();assert.deepEqual(f.drafts,[]);
});
test('finish button keeps the final transcript',()=>{
  const f=fixture();f.voice.start();const r=f.recognitions[0];f.voice.stop(false);r.result('반복 안내');r.end();assert.deepEqual(f.drafts,['반복 안내']);
});
test('consent withdrawal or disconnected app cannot accept final speech',()=>{
  for(const action of ['consent','connected']){const f=fixture();f.voice.start();const r=f.recognitions[0];r.result('완료');f[action](false);r.end();assert.deepEqual(f.drafts,[]);}
});
test('permission and network errors produce Korean fallback messages',()=>{
  for(const error of ['not-allowed','network','audio-capture','no-speech','service-not-allowed']){
    const f=fixture();f.voice.start();const r=f.recognitions[0];r.result('잘못된 명령');r.onerror({error});r.end();
    assert.deepEqual(f.drafts,[]);assert.ok(f.messages.some(m=>/[가-힣]/.test(m)));assert.equal(f.voice.rec,null);
  }
});
test('start exceptions unlock recording controls',()=>{const f=fixture({startFails:true});assert.equal(f.voice.start(),false);assert.equal(f.voice.rec,null);});
test('TTS waits for actual recognition end, ignores its late transcript',()=>{
  const f=fixture();f.voice.start();const r=f.recognitions[0];f.voice.speak('완료할까요?',f.local);
  assert.ok(r.abortCalled);assert.equal(f.spoken.length,0);r.result('완료할까요');r.end();
  assert.deepEqual(f.drafts,[]);assert.equal(f.spoken.length,1);assert.equal(f.voice.start(),false);
  f.spoken[0].onend();assert.equal(f.voice.speaking,false);assert.equal(f.recognitions.length,1);
});
test('missing microphone end blocks queued TTS instead of self-recognition',()=>{
  const f=fixture();f.voice.start();f.voice.speak('안내',f.local);f.expire(3000);f.recognitions[0].end();assert.equal(f.spoken.length,0);
});
test('TTS stop cancels pending speech and ignores stale completion events',()=>{
  const f=fixture();f.voice.speak('첫 안내',f.local);const old=f.spoken[0];f.voice.speak('둘째 안내',f.local);
  old.onend();assert.equal(f.voice.speaking,true);f.voice.stopSpeech();assert.equal(f.voice.speaking,false);
});
test('Korean voice selection excludes English; remote voice requires consent',()=>{
  const f=fixture();assert.equal(f.voice.voices().length,2);f.consent(false);
  assert.equal(f.voice.speak('안내',f.remote),false);assert.equal(f.voice.speak('안내',f.local),true);
});
test('overlong recognition is rejected without truncation or draft overwrite',()=>{
  const f=fixture();f.voice.start();f.recognitions[0].result('가'.repeat(1001));f.recognitions[0].end();assert.deepEqual(f.drafts,[]);
});
test('manual recovery cancels both microphone and queued TTS',()=>{
  const f=fixture();f.voice.start();f.voice.speak('안내',f.local);f.voice.cancel();f.recognitions[0].end();assert.equal(f.spoken.length,0);assert.deepEqual(f.drafts,[]);
});
test('20-second one-shot limit stops listening; never auto-restarts',()=>{
  const f=fixture();f.voice.start();f.expire(20000);assert.ok(f.recognitions[0].stopCalled);f.recognitions[0].end();assert.equal(f.recognitions.length,1);
});
