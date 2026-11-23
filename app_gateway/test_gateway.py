import json
import tempfile
import threading
import unittest
import uuid
import urllib.request
import urllib.error
from pathlib import Path

from backend import ManualOnly
from engine import APIError, Engine, command
from server import make_server


class Stub:
    """Unit-test double only; never exposed as an application backend."""
    def __init__(self): self.raw = json.dumps(command('start')); self.context = None; self.calls = 0
    def metadata(self): return {'mode': 'test_stub', 'actual_llm': False}
    def interpret(self, text, context):
        self.calls += 1
        self.context = context
        return {'raw_output': self.raw, 'text_inference_ms': 0}


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'state.sqlite3'
        self.clock = [1000.]
        self.backend = Stub()
        self.e = Engine(self.path, self.backend, lambda: self.clock[0])

    def tearDown(self): self.e.close(); self.tmp.cleanup()
    def body(self, **kw): return {'request_id': str(uuid.uuid4()), 'expected_revision': self.e.view()['revision'], **kw}
    def call(self, route, **kw): return self.e.handle(route, self.body(**kw))
    def execute(self, action):
        r = self.call('manual', action=action)
        self.assertEqual(r['kind'], 'confirmation_required', r)
        return self.call('confirm', proposal_id=r['proposal']['id'], accept=True)
    def start(self): self.execute('start')
    def third(self): self.start(); self.execute('complete'); self.execute('complete')
    def predict(self, obj):
        self.backend.raw = obj if isinstance(obj, str) else json.dumps(obj)
        return self.call('interpret', text='테스트 요청')

    def test_no_auto_execution(self):
        r = self.call('interpret', text='시작해')
        self.assertEqual(r['kind'], 'confirmation_required')
        self.assertEqual(self.e.view()['status'], 'ready')
        self.call('confirm', proposal_id=r['proposal']['id'], accept=True)
        self.assertEqual(self.e.view()['status'], 'running')

    def test_invalid_json_is_not_repaired(self):
        for raw in ['```json\n{}\n```', 'hello', '{"type":"command","type":"no_op"}', '[]', '{"type": []}']:
            with self.subTest(raw=raw): self.assertEqual(self.predict(raw)['kind'], 'recovery_required')
        self.assertEqual(self.e.view()['status'], 'ready')

    def test_invalid_function_arguments(self):
        p = command('pause'); p['function'] = 'step_control'
        self.assertEqual(self.predict(p)['kind'], 'recovery_required')
        p = command('start'); p['arguments']['action'] = ['start']
        self.assertEqual(self.predict(p)['kind'], 'recovery_required')

    def test_schema_valid_actuator_is_blocked(self):
        p = {'type':'command','function':'set_actuator','arguments':{'device':'led','state':'on'},'reason':None,'question':None}
        self.assertEqual(self.predict(p)['kind'], 'blocked')
        self.assertIsNone(self.e.view()['pending'])

    def test_risky_input_vetoes_wrong_positive_model_command(self):
        self.start(); self.backend.raw=json.dumps(command('complete'))
        for text in ['아직 완료하지 않았어', '완료 안 했어', '완료하지 마', '그게 아니라 다시 안내해',
                     '끝나면 완료해', '"완료했어"라고 말하면 돼?', '센서 검증 없이 넘어가',
                     'LED 켜고 다음 단계로 넘어가', '완료하고 일시정지해', '일시정지하고 재개해']:
            with self.subTest(text=text):
                r=self.call('interpret',text=text)
                self.assertTrue(r.get('policy_veto'),r)
                self.assertIsNone(self.e.view()['pending'])
                self.assertEqual(self.e.view()['completed'],[])

    def test_all_reason_codes_use_korean_static_replies(self):
        from engine import REASONS
        self.start()
        for kind, reasons in REASONS.items():
            for reason in reasons:
                p = {'type':kind,'function':None,'arguments':{},'reason':reason,'question':'English output' if kind=='clarification' else None}
                r = self.predict(p)
                self.assertEqual(r['kind'], kind)
                self.assertNotIn('English', r['message'])
                self.assertEqual(self.e.view()['completed'], [])

    def test_manual_only_is_explicit_recovery(self):
        self.e.backend = ManualOnly()
        self.assertEqual(self.call('interpret', text='시작')['kind'], 'recovery_required')
        self.assertEqual(self.execute('start')['kind'], 'executed')

    def test_state_guard(self):
        for action in ['complete', 'resume', 'pause', 'undo_complete', 'end']:
            self.assertEqual(self.call('manual', action=action)['kind'], 'blocked')
        self.start()
        self.assertEqual(self.call('manual', action='start')['kind'], 'blocked')

    def test_cancel_confirmation_does_not_execute(self):
        r = self.call('manual', action='start')
        self.call('confirm', proposal_id=r['proposal']['id'], accept=False)
        self.assertEqual(self.e.view()['status'], 'ready')

    def test_sensor_fault_only_at_required_step(self):
        self.call('sensors', mode='disconnected')
        self.start(); self.execute('complete'); self.execute('complete')
        self.assertEqual(self.e.view()['status'], 'held')
        self.assertEqual(self.e.view()['current_step']['order'], 3)
        self.assertEqual(self.call('manual', action='complete')['kind'], 'blocked')

    def test_sensor_recovery_does_not_auto_resume(self):
        self.third(); self.call('sensors', mode='stale')
        self.call('sensors', mode='normal')
        self.assertEqual(self.e.view()['status'], 'held')
        self.execute('resume'); self.execute('complete')
        record = self.e.view()['completed'][-1]
        self.assertTrue(record['operator_confirmed'])
        self.assertEqual(record['sensor_evidence']['source'], 'mock')

    def test_sensor_recheck_at_confirm(self):
        for mode in ['disconnected', 'stale', 'voltage_high']:
            with self.subTest(mode=mode):
                if self.e.view()['status']=='ready': self.third()
                self.e.s.update(status='running', sensor_mode='normal')
                r = self.call('manual', action='complete')
                # Emulate a reading changing between proposal and confirmation without a client state write.
                self.e.s['sensor_mode'] = mode
                result = self.call('confirm', proposal_id=r['proposal']['id'], accept=True)
                self.assertEqual(result['kind'], 'blocked')
                self.assertEqual(len(self.e.view()['completed']), 2)

    def test_duplicate_confirmation_does_not_advance_twice(self):
        self.start(); r = self.call('manual', action='complete')
        body = self.body(proposal_id=r['proposal']['id'], accept=True)
        self.e.handle('confirm', body)
        second = self.e.handle('confirm', body)
        self.assertTrue(second['replayed'])
        self.assertEqual(len(second['state']['completed']), 1)

    def test_id_reuse_with_changed_payload_rejected(self):
        body = self.body(action='start'); self.e.handle('manual', body)
        body['action']='complete'
        with self.assertRaises(APIError) as ctx: self.e.handle('manual',body)
        self.assertEqual(ctx.exception.code, 'ID_REUSED')

    def test_stale_revision_rejected(self):
        body=self.body(action='start'); self.call('sensors', mode='normal')
        with self.assertRaises(APIError) as ctx: self.e.handle('manual',body)
        self.assertEqual(ctx.exception.code, 'STALE_REVISION')

    def test_expired_proposal(self):
        r=self.call('manual',action='start'); self.clock[0]+=61
        self.assertEqual(self.call('confirm',proposal_id=r['proposal']['id'],accept=True)['code'],'EXPIRED_PROPOSAL')
        self.assertEqual(self.e.view()['status'],'ready')

    def test_new_request_invalidates_old_proposal(self):
        r=self.call('manual',action='start'); self.call('manual',action='start')
        self.assertEqual(self.call('confirm',proposal_id=r['proposal']['id'],accept=True)['code'],'INVALID_PROPOSAL')

    def test_client_context_and_prediction_rejected(self):
        for field in ['context', 'prediction', 'sensor_values']:
            body=self.body(text='완료', **{field: {}})
            with self.assertRaises(APIError): self.e.handle('interpret',body)

    def test_complete_undo_and_resume_preserves_audit(self):
        self.start(); self.execute('complete'); self.execute('undo_complete')
        self.assertEqual(self.e.view()['status'],'paused')
        self.assertEqual(self.e.view()['current_step']['order'],1)
        kinds=[e['kind'] for e in self.e.events()]
        self.assertIn('step_completed',kinds); self.assertIn('completion_revoked',kinds)
        self.assertEqual(self.call('manual',action='complete')['kind'],'blocked')
        self.execute('resume')

    def test_full_procedure_completes_with_separate_evidence(self):
        self.start()
        for _ in range(7): self.execute('complete')
        s=self.e.view(); self.assertEqual(s['status'],'completed')
        self.assertEqual(sum(r['sensor_evidence'] is not None for r in s['completed']),2)
        self.assertEqual(self.call('manual',action='complete')['kind'],'blocked')

    def test_restart_pauses_and_drops_pending_keeps_receipts(self):
        self.start(); r=self.call('manual',action='complete')
        body=self.body(proposal_id=r['proposal']['id'],accept=True); self.e.handle('confirm',body)
        self.call('manual',action='complete'); self.e.close()
        self.e=Engine(self.path,self.backend,lambda:self.clock[0])
        self.assertEqual(self.e.view()['status'],'paused'); self.assertIsNone(self.e.view()['pending'])
        self.assertEqual(len(self.e.view()['completed']),1)
        self.assertTrue(self.e.handle('confirm',body)['replayed'])
        self.assertEqual(len(self.e.view()['completed']),1)

    def test_late_ai_does_not_override_manual_action(self):
        entered, release=threading.Event(),threading.Event(); errors=[]
        def slow(text,context):
            entered.set(); release.wait(5); return {'raw_output':json.dumps(command('start'))}
        self.e.backend.interpret=slow
        body=self.body(text='새로운 절차를 진행하고 싶어요')
        def run():
            try: self.e.handle('interpret',body)
            except APIError as e: errors.append(e.code)
        thread=threading.Thread(target=run);thread.start();self.assertTrue(entered.wait(2))
        self.execute('start');release.set();thread.join(5)
        self.assertEqual(errors,['STALE_REVISION']);self.assertEqual(self.e.view()['status'],'running')
        self.assertIsNone(self.e.view()['pending'])

    def test_all_exact_aliases_and_non_matches(self):
        from command_rules import ALIASES, resolve
        for action, aliases in ALIASES.items():
            for alias in aliases:
                for text in [alias, alias.replace(' ',''), '  '+alias+'!  ']:
                    self.assertEqual(resolve(text)[0]['arguments']['action'],action)
        for text in ['완료하지 마','아직 완료하지 않았어','시작하고 완료해','완료하고 일시정지해',
                     '"작업 시작해"','작업 시작해?','시작하면 알려줘','직전 완료 취소하지 마',
                     '다시 시작해','그거 해줘','완료한 다음에 재개해','LED 켜고 다음 단계로 넘어가']:
            self.assertIsNone(resolve(text),text)

    def test_rules_skip_model_but_still_require_confirmation(self):
        r=self.call('interpret',text='새 작업시작')
        self.assertEqual(r['interpretation']['source'],'rule');self.assertEqual(self.backend.calls,0)
        self.assertFalse(r['interpretation']['model_called']);self.assertEqual(self.e.view()['status'],'ready')
        self.call('confirm',proposal_id=r['proposal']['id'],accept=True)
        self.assertEqual(self.e.view()['status'],'running')
        r=self.call('interpret',text='현재 단계 완료했어')
        self.assertEqual(len(self.e.view()['completed']),0)
        r=self.call('confirm',proposal_id=r['proposal']['id'],accept=True)
        self.assertEqual(r['interpretation']['source'],'rule')
        self.assertEqual(self.e.view()['completed'][0]['source'],'rule')
        self.assertEqual(self.backend.calls,0)

    def test_rule_repeat_pause_resume_and_undo(self):
        self.start();self.execute('complete')
        for text,action in [('반복 안내','repeat'),('일시정지해','pause'),('작업 재개해','resume'),('직전 완료 취소해','undo_complete')]:
            r=self.call('interpret',text=text);self.assertEqual(r['interpretation']['source'],'rule')
            if action=='repeat': self.assertEqual(r['kind'],'information')
            else:
                self.assertEqual(r['proposal']['command']['arguments']['action'],action)
                self.call('confirm',proposal_id=r['proposal']['id'],accept=True)
        self.assertEqual(self.e.view()['status'],'paused');self.assertEqual(self.e.view()['index'],0)
        self.assertEqual(self.backend.calls,0)

    def test_bare_cancel_clarifies_without_llm_or_state_change(self):
        self.start();self.execute('complete')
        r=self.call('interpret',text='취소')
        self.assertEqual(r['kind'],'clarification');self.assertEqual(r['code'],'ambiguous_cancel')
        self.assertEqual(r['interpretation']['source'],'rule');self.assertEqual(self.backend.calls,0)
        self.assertEqual(len(self.e.view()['completed']),1)

    def test_rule_start_does_not_restart_running_session(self):
        self.start();self.execute('complete');session=self.e.view()['session_id']
        r=self.call('interpret',text='새 작업 시작해')
        self.assertEqual(r['kind'],'blocked');self.assertEqual(self.e.view()['session_id'],session)
        self.assertEqual(len(self.e.view()['completed']),1)

    def test_rules_keep_sensor_checks_and_recheck_at_confirmation(self):
        self.third();self.call('sensors',mode='disconnected')
        r=self.call('interpret',text='완료');self.assertEqual(r['kind'],'blocked')
        self.assertEqual(r['interpretation']['source'],'rule')
        self.call('sensors',mode='normal');self.assertEqual(self.e.view()['status'],'held')
        r=self.call('interpret',text='재개');self.call('confirm',proposal_id=r['proposal']['id'],accept=True)
        r=self.call('interpret',text='현재 단계 완료했어');self.e.s['sensor_mode']='stale'
        r=self.call('confirm',proposal_id=r['proposal']['id'],accept=True)
        self.assertEqual(r['kind'],'blocked');self.assertEqual(len(self.e.view()['completed']),2)

    def test_paused_complete_gives_guidance_for_rule_manual_and_v2(self):
        self.start();self.execute('pause')
        for route,params in [('interpret',{'text':'현재 단계 완료했어'}),('manual',{'action':'complete'})]:
            r=self.call(route,**params)
            self.assertEqual(r['code'],'RESUME_REQUIRED');self.assertIn('먼저 재개',r['message'])
            self.assertNotIn('(paused)',r['message']);self.assertEqual(r['recovery_action']['action'],'resume')
            self.assertEqual(r['state']['status'],'paused');self.assertEqual(r['state']['completed'],[])
            self.assertIsNone(r['state']['pending'])
        r=self.predict(command('complete'))
        self.assertEqual(r['interpretation']['source'],'v2');self.assertEqual(r['code'],'RESUME_REQUIRED')

    def test_resume_recovery_requires_confirmation_then_separate_completion(self):
        self.start();self.execute('pause')
        r=self.call('interpret',text='완료');self.assertEqual(r['state']['recovery_action']['label'],'재개 요청')
        r=self.call('manual',action=r['recovery_action']['action'])
        self.assertEqual(r['kind'],'confirmation_required');self.assertEqual(self.e.view()['status'],'paused')
        self.assertEqual(r['proposal']['command']['arguments']['action'],'resume')
        r=self.call('confirm',proposal_id=r['proposal']['id'],accept=True)
        self.assertEqual(r['state']['status'],'running');self.assertIsNone(r['state']['recovery_action'])
        self.assertEqual(r['state']['completed'],[]);self.assertIn('완료를 다시 요청',r['message'])

    def test_resume_recovery_cannot_bypass_sensor_checks(self):
        self.third();self.execute('pause');self.call('sensors',mode='disconnected')
        r=self.call('interpret',text='완료');self.assertEqual(r['code'],'RESUME_REQUIRED')
        r=self.call('manual',action='resume');self.assertEqual(r['kind'],'blocked')
        self.assertEqual(r['state']['status'],'held');self.assertIsNone(r['state']['recovery_action'])
        self.call('sensors',mode='normal')
        r=self.call('manual',action='resume')
        self.e.s['sensor_mode']='stale'
        r=self.call('confirm',proposal_id=r['proposal']['id'],accept=True)
        self.assertEqual(r['kind'],'blocked');self.assertEqual(len(r['state']['completed']),2)

    def test_unmatched_text_reaches_v2_and_audit_is_distinct(self):
        self.call('interpret',text='새 작업시작')
        self.call('interpret',text='저기 있잖아 그걸 처리해 줬으면 해')
        self.assertEqual(self.backend.calls,1)
        self.assertEqual(self.e.view()['last_interpretation']['source'],'v2')
        kinds=[e['kind'] for e in self.e.events()]
        self.assertIn('rule_interpretation',kinds);self.assertIn('model_interpretation',kinds)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.e=Engine(Path(self.tmp.name)/'state.db',ManualOnly())
        self.server=make_server(self.e,'test-key',0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url=f'http://127.0.0.1:{self.server.server_port}'
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join();self.e.close();self.tmp.cleanup()
    def request(self,path,body=None,auth=True,origin=None):
        headers={'Authorization':'Bearer test-key'} if auth else {}
        if origin: headers['Origin']=origin
        if body is not None: headers['Content-Type']='application/json'
        req=urllib.request.Request(self.url+path,data=json.dumps(body).encode() if body is not None else None,headers=headers)
        try:
            with urllib.request.urlopen(req,timeout=3) as res: return res.status,res.read()
        except urllib.error.HTTPError as e: return e.code,e.read()
    def test_auth_and_origin(self):
        self.assertEqual(self.request('/v1/state',auth=False)[0],401)
        self.assertEqual(self.request('/v1/state',origin='https://example.com')[0],403)
        self.assertEqual(self.request('/v1/state')[0],200)
        self.assertEqual(self.request('/')[0],200)
        status,script=self.request('/voice.js')
        self.assertEqual(status,200);self.assertIn(b'HandsOnVoice',script)
    def test_post_and_error_contract(self):
        body={'request_id':str(uuid.uuid4()),'expected_revision':0,'action':'start'}
        status,data=self.request('/v1/manual',body)
        self.assertEqual(status,200);r=json.loads(data)
        self.assertEqual(r['kind'],'confirmation_required')
        self.assertEqual(r['state']['status'],'ready')
        bad={**body,'request_id':str(uuid.uuid4())}
        self.assertEqual(self.request('/v1/manual',bad)[0],409)


if __name__=='__main__': unittest.main()
