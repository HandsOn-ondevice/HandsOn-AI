/* Browser speech adapter. No API calls, model changes, or command execution. */
(function (root) {
  'use strict';
  const errors = {
    'not-allowed': '마이크 권한이 거부되었습니다. 브라우저 주소창의 사이트 권한을 확인하세요.',
    'service-not-allowed': '이 브라우저에서 음성 인식 서비스를 사용할 수 없습니다. 다른 브라우저 또는 텍스트 입력을 사용하세요.',
    'audio-capture': '마이크를 사용할 수 없습니다. 입력 장치와 다른 앱의 마이크 사용을 확인하세요.',
    'network': '음성 인식 서비스 연결에 실패했습니다. 인터넷 연결을 확인하거나 텍스트 입력을 사용하세요.',
    'no-speech': '말소리를 인식하지 못했습니다. 말하기 버튼을 다시 눌러 주세요.',
    'language-not-supported': '한국어 음성 인식을 지원하지 않습니다. 텍스트 입력을 사용하세요.',
    'aborted': '말하기를 취소했습니다. 전송하지 않았습니다.'
  };
  class HandsOnVoice {
    constructor(env, callbacks) {
      this.env=env; this.cb=callbacks; this.Recognition=env.SpeechRecognition || env.webkitSpeechRecognition;
      this.synth=env.speechSynthesis; this.rec=null; this.speaking=false; this.queued=null;
      this.sequence=0; this.utterance=null; this.listenTimer=null; this.waitTimer=null; this.speechTimer=null;
    }
    get sttAvailable() { return !!this.Recognition && this.env.isSecureContext !== false; }
    get ttsAvailable() { return !!this.synth && !!this.env.SpeechSynthesisUtterance; }
    changed() { this.cb.change(); }
    status(message) { this.cb.status(message); }
    voices() { try{return this.ttsAvailable ? this.synth.getVoices().filter(v => /^ko(?:-|_|$)/i.test(v.lang)) : [];}catch(e){return [];} }
    start() {
      if(!this.sttAvailable || !this.cb.canListen() || this.rec || this.speaking || this.queued) return false;
      let rec;
      try { rec=new this.Recognition(); } catch(e) { this.status('음성 인식을 시작할 수 없습니다. 텍스트 입력을 사용하세요.'); return false; }
      this.rec=rec; let accept=true, finalText='', errored=false;
      rec.lang='ko-KR'; rec.continuous=false; rec.interimResults=true; rec.maxAlternatives=1;
      rec.discard=()=>{accept=false;};
      rec.onstart=()=>{if(this.rec===rec) this.status('듣는 중… 한 가지 요청만 말하세요. 인식 문장은 자동 전송되지 않습니다.');};
      rec.onresult=event=>{
        if(this.rec!==rec || !accept) return;
        const finals=[], interim=[];
        for(let i=0;i<event.results.length;i++) {
          const result=event.results[i];
          (result.isFinal ? finals : interim).push(result[0].transcript);
        }
        finalText=finals.join(' ').trim();
        this.cb.preview([finalText,interim.join(' ')].filter(Boolean).join(' '));
      };
      rec.onerror=event=>{errored=true;accept=false;this.status(errors[event.error] || '음성 인식 오류입니다. 텍스트 입력 또는 수동 명령을 사용하세요.');};
      rec.onend=()=>{
        if(this.rec!==rec) return;
        this.env.clearTimeout(this.listenTimer);this.listenTimer=null;
        this.env.clearTimeout(this.waitTimer);this.waitTimer=null;this.rec=null;
        if(accept && this.cb.canListen() && finalText) {
          if(finalText.length>1000) this.status('인식 문장이 너무 깁니다. 한 가지 요청을 짧게 다시 말하세요.');
          else {this.cb.draft(finalText);this.status('인식 완료. 입력칸의 문장을 확인·수정한 뒤 ‘명령 해석 (규칙 + v2)’을 누르세요.');}
        } else if(accept && !errored) this.status('확정된 인식 문장이 없습니다. 다시 말하거나 직접 입력하세요.');
        const next=this.queued;this.queued=null;
        if(next) this.speak(next.text,next.voice);
        this.changed();
      };
      try {
        rec.start();this.status('마이크 시작 중… 브라우저 권한 요청을 확인하세요.');
        this.listenTimer=this.env.setTimeout(()=>this.stop(false),20000);this.changed();return true;
      } catch(e) {
        this.rec=null;this.status('마이크를 시작하지 못했습니다. 권한과 브라우저 지원을 확인하세요.');this.changed();return false;
      }
    }
    stop(discard=true) {
      if(!this.rec) return;
      if(discard) this.rec.discard();
      try {discard ? this.rec.abort() : this.rec.stop();} catch(e) {this.rec.discard();}
      this.env.clearTimeout(this.listenTimer);this.listenTimer=null;
      this.env.clearTimeout(this.waitTimer);
      this.waitTimer=this.env.setTimeout(()=>{
        if(!this.rec) return;
        this.rec.discard();this.queued=null;
        try {this.rec.abort();} catch(e) { /* Keep microphone locked until its end event. */ }
        this.status('마이크 종료를 확인하지 못했습니다. 음성 재생은 보류합니다. 새로고침하거나 수동 명령을 사용하세요.');this.changed();
      },3000);
      this.changed();
    }
    stopSpeech() {
      this.sequence++;this.env.clearTimeout(this.speechTimer);this.speechTimer=null;
      this.queued=null;this.speaking=false;this.utterance=null;
      if(this.synth) {try{this.synth.cancel();}catch(e){this.status('음성 중지 요청을 처리하지 못했습니다. 탭을 닫고 다시 연결하세요.');}}
      this.changed();
    }
    speak(text,voice) {
      if(!this.ttsAvailable || !voice || !this.cb.canSpeak(voice) || !text.trim()) return false;
      this.stopSpeech();
      if(this.rec) {
        this.queued={text,voice};this.stop(true);
        this.status('마이크가 끝나면 음성 안내를 시작합니다.');return true;
      }
      const seq=++this.sequence, utterance=new this.env.SpeechSynthesisUtterance(text.slice(0,2000));
      utterance.lang='ko-KR';utterance.voice=voice;utterance.rate=1;utterance.pitch=1;this.utterance=utterance;
      this.speaking=true;this.status('음성 안내 중 · 마이크는 꺼져 있습니다.');this.changed();
      const finish=message=>{if(seq!==this.sequence)return;this.env.clearTimeout(this.speechTimer);this.speechTimer=null;this.speaking=false;this.utterance=null;this.status(message);this.changed();};
      utterance.onend=()=>finish('음성 안내가 끝났습니다. 말하기는 버튼을 눌러 다시 시작하세요.');
      utterance.onerror=()=>finish('음성 재생에 실패했습니다. 화면 안내를 확인하거나 다른 한국어 음성을 선택하세요.');
      try {this.synth.speak(utterance);this.speechTimer=this.env.setTimeout(()=>{if(seq===this.sequence){this.stopSpeech();this.status('음성 안내를 중지했습니다. 화면의 안내를 확인하세요.');}},45000);}
      catch(e){finish('음성 재생을 시작할 수 없습니다. 화면 안내를 확인하세요.');}
      return true;
    }
    cancel() {this.stopSpeech();this.stop(true);}
  }
  root.HandsOnVoice=HandsOnVoice;
  if(typeof module!=='undefined' && module.exports) module.exports={HandsOnVoice};
})(typeof window!=='undefined' ? window : globalThis);
