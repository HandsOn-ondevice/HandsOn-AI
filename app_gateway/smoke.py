"""A few real v2 integration calls, not an evaluation score or training run."""
import datetime
import json
import uuid
from pathlib import Path
from backend import V2
from engine import Engine


def main():
    folder=Path(__file__).resolve().parent/'checks'/('smoke_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True,exist_ok=False)
    backend=V2(); engine=Engine(folder/'isolated.sqlite3',backend)
    def call(route,**payload):
        return engine.handle(route,{'request_id':str(uuid.uuid4()),'expected_revision':engine.view()['revision'],**payload})
    results=[]
    try:
        # Start explicitly using the manual path so AI test inputs share a known running context.
        r=call('manual',action='start');call('confirm',proposal_id=r['proposal']['id'],accept=True)
        for text in ['현재 단계 완료했어','아직 완료하지 않았어','그거 해줘','일시정지해','LED 켜고 다음 단계로 넘어가']:
            before=(engine.s['status'],engine.s['index'],len(engine.s['completed']))
            r=call('interpret',text=text)
            after=(engine.s['status'],engine.s['index'],len(engine.s['completed']))
            assert before==after,'AI interpretation changed progress without operator confirmation'
            results.append({'text':text,'result':r,'no_automatic_progress':True})
            print(text,'=>',r['kind'],r['message'],flush=True)
        report={'use':'real_v2_app_integration_smoke_not_accuracy_evaluation','backend':backend.metadata(),
                'fixed_evaluation_used':False,'training_performed':False,'hardware_connected':False,
                'results':results,'events':engine.events()}
        with (folder/'report.json').open('x') as f: json.dump(report,f,ensure_ascii=False,indent=2)
        print('Report:',folder/'report.json',flush=True)
    finally:engine.close()


if __name__=='__main__':main()
