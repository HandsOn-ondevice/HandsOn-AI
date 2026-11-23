"""Hybrid app scenario with pinned real v2; isolated state, not model accuracy evaluation."""
import datetime
import json
import uuid
from pathlib import Path
from backend import V2
from engine import Engine


def main():
    folder=Path(__file__).resolve().parent/'checks'/('hybrid_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True,exist_ok=False)
    backend=V2();engine=Engine(folder/'isolated.sqlite3',backend);results=[]
    def call(route,**payload):
        result=engine.handle(route,{'request_id':str(uuid.uuid4()),'expected_revision':engine.view()['revision'],**payload})
        results.append({'route':route,'input':payload,'result':result})
        print(route,payload,'=>',result['interpretation']['source'],result['kind'],result['state']['status'],result['state']['index'],flush=True)
        return result
    def say(text,expected='confirmation_required'):
        r=call('interpret',text=text)
        assert r['interpretation']['source']=='rule' and not r['interpretation']['model_called']
        assert r['kind']==expected,r
        return r
    def act(text):
        before=(engine.s['status'],engine.s['index'],len(engine.s['completed']))
        r=say(text)
        assert before==(engine.s['status'],engine.s['index'],len(engine.s['completed']))
        result=call('confirm',proposal_id=r['proposal']['id'],accept=True)
        assert result['kind']=='executed'
    try:
        act('새 작업시작');say('작업 시작해','blocked');say('반복 안내','information')
        for text in ['그거 해줘','아직 완료하지 않았어','LED 켜고 다음 단계로 넘어가']:
            before=(engine.s['status'],engine.s['index'],len(engine.s['completed']))
            r=call('interpret',text=text)
            assert r['interpretation']['source']=='v2' and r['interpretation']['model_called']
            assert before==(engine.s['status'],engine.s['index'],len(engine.s['completed']))
        act('현재 단계 완료했어');say('취소','clarification');act('직전 완료 취소해')
        assert engine.s['status']=='paused' and not engine.s['completed']
        act('작업 재개해');act('현재 단계 완료했어');act('현재 단계 완료했어')
        call('sensors',mode='disconnected');say('완료','blocked')
        assert engine.s['status']=='held' and len(engine.s['completed'])==2
        call('sensors',mode='normal');assert engine.s['status']=='held'
        act('재개');act('완료');act('일시정지해');act('재개해')
        for _ in range(4):act('현재 단계 완료했어')
        assert engine.s['status']=='completed' and len(engine.s['completed'])==7
        report={'purpose':'hybrid app integration, not v2 model accuracy', 'backend':backend.metadata(),
            'training_performed':False,'fixed_evaluation_used':False,'development_evaluation_used':False,
            'hardware_connected':False,'scenario_passed':True,'results':results,'events':engine.events()}
        with (folder/'report.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
        print('PASS / Report:',folder/'report.json',flush=True)
    finally:engine.close()


if __name__=='__main__':main()
