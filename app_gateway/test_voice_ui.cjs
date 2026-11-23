/* Real app.js wiring with a minimal DOM/fetch double, NOT a real-browser/audio test. */
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const tick=()=>new Promise(resolve=>setImmediate(resolve));
async function app(support=true,initialStatus='ready') {
  const elements=new Map(), buttons=[], posts=[], recognitions=[], spoken=[];
  class Element {
    constructor(tag='div'){this.tag=tag;this.value='';this.checked=false;this.disabled=false;this.hidden=false;this.handlers={};this.children=[];this.textContent='';if(tag==='button')buttons.push(this);}
    append(el){this.children.push(el);if(this.tag==='select'&&!this.value)this.value=el.value;}
    replaceChildren(){this.children=[];if(this.tag==='select')this.value='';}
    addEventListener(name,fn){this.handlers[name]=fn;}
  }
  const html=fs.readFileSync(path.join(__dirname,'ui/index.html'),'utf8');
  for(const m of html.matchAll(/<([a-z]+)[^>]*\bid="([^"]+)"/g))elements.set(m[2],new Element(m[1]));
  const $=id=>{assert.ok(elements.has(id),'Missing HTML element '+id);return elements.get(id);};
  const state={revision:0,status:initialStatus,pending:null,completed:[],current_step:{order:1,title:'준비물',guide:'준비물을 확인하세요.'},procedure:{title:'테스트',version:'demo'},total_steps:7,readings:{},sensor_mode:'normal',backend:{mode:'v2'}};
  class Recognition {constructor(){recognitions.push(this);}start(){}abort(){this.aborted=true;}stop(){} }
  const context={console,AbortController,Date,setTimeout:()=>1,clearTimeout(){},setInterval(){},isSecureContext:true,
    crypto:{randomUUID:()=>require('node:crypto').randomUUID()},
    sessionStorage:{getItem:()=> 'unit-test-key',setItem(){},removeItem(){}},
    document:{hidden:false,getElementById:$,createElement:tag=>new Element(tag),querySelectorAll:()=>buttons.filter(b=>b!==$('connectButton')&&b!==$('logout')),addEventListener(){}},
    addEventListener(){},SpeechRecognition:support?Recognition:undefined,
    SpeechSynthesisUtterance:class{constructor(text){this.text=text;}},
    speechSynthesis:{getVoices:()=>[{name:'한국어',lang:'ko-KR',voiceURI:'ko-local',localService:true}],cancel(){},speak:u=>spoken.push(u),addEventListener(){}},
    async fetch(url,options){
      let response;
      if(options.method==='POST') {
        const body=JSON.parse(options.body);posts.push({url,body});state.revision++;
        if(url==='/v1/confirm'){state.status='running';state.pending=null;response={kind:'executed',message:'작업을 시작했습니다.'};}
        else if(state.status==='paused' && body.text==='현재 단계 완료했어') {state.pending=null;response={kind:'blocked',code:'RESUME_REQUIRED',message:'먼저 재개한 뒤 완료를 다시 요청해 주세요.'};}
        else {state.pending={id:'proposal-test',message:body.action==='resume'?'작업을 재개할까요?':'작업을 시작할까요?',expires_at:Date.now()/1000+60};response={kind:'confirmation_required',message:state.pending.message};}
        if(url!=='/v1/confirm')state.last_interpretation={source:url==='/v1/manual'?'manual':body.text==='작업 시작해'?'rule':'v2',rule_id:body.text==='작업 시작해'?'explicit-commands-v1/start':null};
        response.interpretation=state.last_interpretation;
        state.recovery_action=state.status==='paused'?{action:'resume',label:'재개 요청',message:'먼저 재개해 주세요.'}:null;
        response.state=JSON.parse(JSON.stringify(state));
      } else {
        state.recovery_action=state.status==='paused'?{action:'resume',label:'재개 요청',message:'먼저 재개해 주세요.'}:null;
        response=url==='/v1/state'?JSON.parse(JSON.stringify(state)):{events:[]};
      }
      return {ok:true,json:async()=>response};
    }};
  context.window=context;vm.createContext(context);
  for(const file of ['voice.js','app.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,'ui',file),'utf8'),context,{filename:file});
  await tick();return {$,posts,recognitions,spoken,state,buttons};
}
test('UI requires separate transcript submit and execution confirmation',async()=>{
  const f=await app();assert.equal(f.$('startMic').disabled,true);
  f.$('speechConsent').checked=true;f.$('speechConsent').onchange();assert.equal(f.$('startMic').disabled,false);
  f.$('startMic').onclick();const r=f.recognitions[0];
  const result=[{transcript:'작업 시작해'}];result.isFinal=true;r.onresult({results:[result]});r.onend();
  assert.equal(f.$('text').value,'작업 시작해');assert.equal(f.posts.length,0);
  f.$('utterance').onsubmit({preventDefault(){}});await tick();
  assert.equal(f.posts.length,1);assert.equal(f.posts[0].url,'/v1/interpret');assert.equal(f.state.status,'ready');
  assert.match(f.$('processingSource').textContent,/규칙 처리 · v2 미호출/);
  await f.$('accept').onclick();await tick();assert.equal(f.posts.length,2);assert.equal(f.posts[1].url,'/v1/confirm');
  assert.equal(f.state.status,'running');
  assert.match(f.$('processingSource').textContent,/규칙 처리/);
});
test('UI labels v2 fallback distinctly from a rule response',async()=>{
  const f=await app();f.$('text').value='그거 해줘';f.$('utterance').onsubmit({preventDefault(){}});await tick();
  assert.match(f.$('processingSource').textContent,/v2 처리 · 로컬 모델 해석/);
});
test('UI auto TTS is opt-in, does not enable microphone or submit commands',async()=>{
  const f=await app();assert.equal(f.spoken.length,0);
  f.$('ttsEnabled').checked=true;f.$('ttsEnabled').onchange();assert.equal(f.spoken.length,1);
  assert.equal(f.recognitions.length,0);assert.equal(f.posts.length,0);assert.equal(f.$('startMic').disabled,true);
});
test('unsupported STT leaves text submit and manual buttons usable',async()=>{
  const f=await app(false);assert.equal(f.$('startMic').disabled,true);assert.equal(f.$('ask').disabled,false);
  const start=f.$('manual').children.find(b=>b.textContent==='시작');assert.equal(start.disabled,false);
  start.handlers.click();await tick();assert.equal(f.posts[0].url,'/v1/manual');assert.equal(f.state.status,'ready');
});
test('paused completion offers resume request, never auto-confirms or auto-completes',async()=>{
  const f=await app(true,'paused');assert.equal(f.$('resumeRecovery').hidden,false);
  f.$('text').value='현재 단계 완료했어';f.$('utterance').onsubmit({preventDefault(){}});await tick();
  assert.match(f.$('response').textContent,/먼저 재개/);assert.equal(f.$('resumeRequest').disabled,false);
  f.$('resumeRequest').onclick();await tick();
  assert.equal(f.posts.length,2);assert.equal(f.posts[1].url,'/v1/manual');assert.equal(f.posts[1].body.action,'resume');
  assert.equal(f.state.status,'paused');assert.equal(f.$('resumeRecovery').hidden,true);
  assert.equal(f.posts.some(p=>p.url==='/v1/confirm'),false);
  await f.$('accept').onclick();await tick();
  assert.equal(f.state.status,'running');assert.equal(f.$('resumeRecovery').hidden,true);
  assert.equal(f.state.completed.length,0);assert.equal(f.posts.length,3);
});
test('resume shortcut hidden outside paused state and disabled when disconnected',async()=>{
  for(const status of ['running','held','ready','completed']){const f=await app(true,status);assert.equal(f.$('resumeRecovery').hidden,true);}
  const f=await app(true,'paused');f.$('logout').onclick();assert.equal(f.$('resumeRequest').disabled,true);
  f.$('resumeRequest').onclick();await tick();assert.equal(f.posts.length,0);
});
