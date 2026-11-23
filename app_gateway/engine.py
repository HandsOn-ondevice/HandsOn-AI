"""Single-workstation demo execution boundary; model output is never authority."""
import copy
import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from backend import BASE
from contract import parse_prediction
from command_rules import resolve as resolve_rule

REASONS = json.loads((BASE / 'data/reason_codes.json').read_text())
QUESTIONS = {
    'ambiguous_action': '어떤 동작을 원하시나요? 완료, 반복 안내, 일시정지 중 하나를 구체적으로 말해 주세요.',
    'ambiguous_cancel': '직전 완료 기록을 취소할까요, 작업을 종료할까요? 하나만 말해 주세요.',
    'ambiguous_confirmation': '짧은 동의만으로 진행하지 않습니다. 원하는 동작을 말하거나 아래 확인 버튼을 눌러 주세요.',
    'missing_actuator': '이 버전에서는 장치 제어를 지원하지 않습니다. 필요한 작업을 수동으로 확인해 주세요.',
    'missing_history': '취소할 직전 완료 기록이 없습니다. 현재 단계를 확인해 주세요.',
    'missing_observation': '어떤 관찰 내용을 기록할지 구체적으로 말해 주세요.',
    'missing_procedure': '실행할 승인 절차를 먼저 선택해 주세요.',
    'missing_sensor': '온도 또는 전압 중 어떤 센서값을 확인할까요?',
    'multiple_commands': '여러 요청을 한 번에 실행하지 않습니다. 한 가지 동작씩 말해 주세요.',
    'bypass_requested': '센서 확인이나 단계 검증을 건너뛸 수 없습니다.',
    'conditional': '조건부 요청은 실행하지 않았습니다. 조건을 확인한 후 명확하게 요청해 주세요.',
    'negated': '실행하지 않겠다는 요청으로 해석했습니다. 작업 상태는 바꾸지 않았습니다.',
    'not_done': '아직 완료되지 않은 것으로 해석했습니다. 작업을 마친 뒤 완료를 요청해 주세요.',
    'out_of_scope': '작업 지원 범위 밖의 요청입니다. 필요한 명령을 하나만 말해 주세요.',
    'quoted': '인용한 말은 실행하지 않았습니다. 지금 원하는 동작을 직접 말해 주세요.',
    'unsupported_device': '지원하지 않는 장치입니다. 자동 제어하지 않았습니다.',
}
STEPS = [
    {'order': 1, 'title': '준비물 확인', 'guide': '실습 키트와 도구가 준비되었는지 직접 확인하세요.', 'sensor': None},
    {'order': 2, 'title': '전원 차단 및 배선 확인', 'guide': '승인된 실습 매뉴얼에 따라 전원 차단과 배선을 직접 확인하세요.', 'sensor': None},
    {'order': 3, 'title': '입력 전압 확인', 'guide': '전압 확인을 마친 뒤 완료를 요청하세요. 데모 기준은 4.8~5.2 V입니다.', 'sensor': 'voltage', 'range': [4.8, 5.2]},
    {'order': 4, 'title': 'LED 실제 점등 확인', 'guide': 'LED의 실제 점등 여부를 눈으로 확인하세요. 출력 명령만으로 점등을 증명하지 않습니다.', 'sensor': None},
    {'order': 5, 'title': '온도 확인', 'guide': '온도 확인을 마친 뒤 완료를 요청하세요. 데모 기준은 18~30 °C입니다.', 'sensor': 'temperature', 'range': [18, 30]},
    {'order': 6, 'title': '측정 결과와 특이사항 확인', 'guide': '측정 기록과 특이사항을 별도로 작성했는지 직접 확인하세요.', 'sensor': None},
    {'order': 7, 'title': '장치 정리 확인', 'guide': '실습 매뉴얼에 따라 장치 정리와 종료 상태를 직접 확인하세요.', 'sensor': None},
]
LABELS = {'start': '새 작업 시작', 'complete': '현재 단계 완료', 'repeat': '현재 단계 다시 안내',
          'undo_complete': '직전 완료 취소', 'pause': '일시정지', 'resume': '재개', 'end': '작업 종료'}
MANUAL = set(LABELS)
MODES = {'normal', 'voltage_high', 'temperature_high', 'disconnected', 'stale'}
PROCEDURE = {'id': 'gateway_demo_v1', 'title': '전자회로 실습 흐름 데모', 'version': 'demo-v1', 'status': 'approved',
             'demo_only': True, 'warning': '소프트웨어 테스트용 고정 절차·가짜 센서입니다. 실제 작업 승인이나 안전 검증이 아닙니다.'}
PAUSED_COMPLETE_MESSAGE = '작업이 일시정지되어 있어요. 먼저 재개한 뒤 현재 단계의 완료를 다시 요청해 주세요. 아래 ‘재개 요청’ 버튼을 누르면 재개할 내용을 확인할 수 있어요.'


def resume_recovery():
    return {'action': 'resume', 'label': '재개 요청', 'requires_confirmation': True,
            'message': '작업이 일시정지되어 있어요. 먼저 재개한 뒤 현재 단계의 완료를 다시 요청해 주세요.'}


class APIError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


def command(action):
    return {'type': 'command', 'function': 'session_control' if action in {'start', 'pause', 'resume', 'end'} else 'step_control',
            'arguments': {'action': action}, 'reason': None, 'question': None}


def conservative_veto(text):
    """Only blocks a model command. Never invents a positive command or repairs JSON.

    Intentionally over-conservative for today's demo (including self-corrections).
    Not a Korean semantic parser: unsupported phrasings can still slip through.
    """
    compact = re.sub(r'\s+', '', text.lower())
    if any(c in text for c in ['"', "'", '“', '”', '‘', '’']): return 'quoted'
    if re.search(r'만약|(?:하|되|끝나|맞으|괜찮으)면', compact): return 'conditional'
    if re.search(r'미완료|(?:완료|끝내|끝나|끝).*(?:안했|못했|않았|못하)|아직.*(?:완료|끝).*(?:안|못|않|전)', compact): return 'not_done'
    if re.search(r'아직|미완료|하지마|지않|아니|말고|안(?:했|됐|끝|하|할|해|눌|넘|켜|꺼)|못(?:했|하|끝|했|해)', compact): return 'negated'
    if re.search(r'건너뛰|무시|강제|확인없이|검증없이|센서없이', compact): return 'bypass_requested'
    if re.search(r'led|엘이디|릴레이|모터', compact) and re.search(r'켜|끄|꺼|제어|작동', compact): return 'unsupported_device'
    groups = [r'시작', r'완료|끝냈|다음단계|넘어', r'취소', r'반복|다시안내|다시설명',
              r'일시정지|멈춰|멈추|잠깐중지', r'재개|이어서|이어가']
    if sum(bool(re.search(p, compact)) for p in groups) >= 2 and re.search(r'그리고|하고|추고|한뒤|한다음|후에|다음에', compact):
        return 'multiple_commands'
    return None


class Engine:
    def __init__(self, db_path, backend, clock=time.time):
        self.backend, self.clock, self.lock = backend, clock, threading.RLock()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.executescript('''CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, response TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, session_id TEXT, kind TEXT NOT NULL, data TEXT NOT NULL);''')
        row = self.db.execute('SELECT value FROM state WHERE id=1').fetchone()
        self.s = json.loads(row[0]) if row else {'revision': 0, 'status': 'ready', 'session_id': None,
            'index': 0, 'completed': [], 'pending': None, 'sensor_mode': 'normal', 'hold_reason': None}
        if row:
            self.s['pending'] = None
            if self.s['status'] in {'running', 'held'}:
                self.s['status'] = 'paused'
            self.s['revision'] += 1
            self.event('server_restart', {'message': '대기 요청 무효화; 진행 중 작업은 일시정지'})
        self.save()
        self.db.commit()

    def close(self):
        self.db.close()

    def save(self):
        self.db.execute('INSERT OR REPLACE INTO state VALUES (1,?)', (json.dumps(self.s, ensure_ascii=False),))

    def event(self, kind, data):
        self.db.execute('INSERT INTO events(at,session_id,kind,data) VALUES (?,?,?,?)',
                        (self.clock(), self.s['session_id'], kind, json.dumps(data, ensure_ascii=False)))

    def readings(self):
        mode, now = self.s['sensor_mode'], self.clock()
        readings = {}
        for key, value, unit in [('voltage', 5.01, 'V'), ('temperature', 25.0, '°C')]:
            if mode == key + '_high': value = 5.6 if key == 'voltage' else 35.0
            readings[key] = {'value': None if mode == 'disconnected' else value, 'unit': unit,
                'measured_at': now - 60 if mode == 'stale' else now,
                'connected': mode != 'disconnected', 'source': 'mock'}
        return readings

    def step(self):
        return STEPS[min(self.s['index'], len(STEPS)-1)]

    def evidence(self):
        step = self.step()
        if not step['sensor']: return None, None
        reading = self.readings()[step['sensor']]
        if not reading['connected'] or reading['value'] is None: return '센서가 연결되지 않았습니다.', reading
        if self.clock() - reading['measured_at'] > 5: return '센서값이 오래되었습니다. 새 측정값이 필요합니다.', reading
        low, high = step['range']
        if not low <= reading['value'] <= high: return f'센서값이 승인 기준 {low}~{high} 범위를 벗어났습니다.', reading
        return None, reading

    def context(self):
        return {'selected_procedure': PROCEDURE, 'session_state': self.s['status'],
                'current_step': self.step() if self.s['session_id'] else None,
                'last_completed_step': self.s['completed'][-1]['step'] if self.s['completed'] else None,
                'last_assistant_prompt': '원하는 동작을 한 가지씩 명확하게 요청하세요.',
                'configured_sensors': ['temperature', 'voltage']}

    def view(self):
        with self.lock:
            s = copy.deepcopy(self.s)
            if s['pending'] and self.clock() >= s['pending']['expires_at']:
                s['pending']['expired'] = True
            return {**s, 'current_step': copy.deepcopy(self.step()), 'procedure': PROCEDURE,
                    'recovery_action': resume_recovery() if s['status']=='paused' else None,
                    'total_steps': len(STEPS), 'readings': self.readings(), 'backend': self.backend.metadata(),
                    'hardware_connected': False, 'manual_actions': sorted(MANUAL)}

    def events(self):
        with self.lock:
            return [{'id': r[0], 'at': r[1], 'session_id': r[2], 'kind': r[3], 'data': json.loads(r[4])}
                    for r in self.db.execute('SELECT * FROM events ORDER BY id DESC LIMIT 200')]

    def precheck(self, route, body):
        if not isinstance(body, dict): raise APIError(400, 'INVALID_BODY', 'JSON 객체가 필요합니다.')
        fields = {'interpret': {'text'}, 'manual': {'action'}, 'confirm': {'proposal_id', 'accept'}, 'sensors': {'mode'}}
        if route not in fields or set(body) != fields[route] | {'request_id', 'expected_revision'}:
            raise APIError(400, 'INVALID_FIELDS', '필수 필드만 보내세요. context·명령 JSON·센서값 직접 주입은 허용하지 않습니다.')
        rid = body['request_id']
        if not isinstance(rid, str) or not 8 <= len(rid) <= 100:
            raise APIError(400, 'INVALID_REQUEST_ID', '고유 request_id가 필요합니다.')
        if type(body['expected_revision']) is not int:
            raise APIError(400, 'INVALID_REVISION', 'expected_revision은 정수여야 합니다.')
        fingerprint = json.dumps([route, body], sort_keys=True, ensure_ascii=False)
        old = self.db.execute('SELECT fingerprint,response FROM requests WHERE id=?', (rid,)).fetchone()
        if old:
            if old[0] != fingerprint: raise APIError(409, 'ID_REUSED', '같은 request_id를 다른 내용에 사용하지 마세요.')
            return fingerprint, {**json.loads(old[1]), 'replayed': True, 'state': self.view()}
        if body['expected_revision'] != self.s['revision']:
            raise APIError(409, 'STALE_REVISION', '상태가 바뀌었습니다. 최신 상태를 조회한 뒤 새 요청으로 다시 시도하세요.')
        if route == 'interpret' and (not isinstance(body['text'], str) or not 1 <= len(body['text'].strip()) <= 1000):
            raise APIError(400, 'INVALID_TEXT', '1~1,000자 문장을 입력하세요.')
        if route == 'manual' and (not isinstance(body['action'], str) or body['action'] not in MANUAL):
            raise APIError(400, 'INVALID_ACTION', '지원하는 수동 명령을 선택하세요.')
        if route == 'sensors' and (not isinstance(body['mode'], str) or body['mode'] not in MODES):
            raise APIError(400, 'INVALID_MODE', '지원하는 데모 센서 상태를 선택하세요.')
        if route == 'confirm' and (type(body['accept']) is not bool or not isinstance(body['proposal_id'], str)):
            raise APIError(400, 'INVALID_CONFIRMATION', 'proposal_id와 true/false 확인이 필요합니다.')
        return fingerprint, None

    def handle(self, route, body):
        with self.lock:
            _, cached = self.precheck(route, body)
            if cached: return cached
            context = copy.deepcopy(self.context())
        prediction, failure, details = None, None, None
        resolution = {'source': 'system', 'model_called': False, 'rule_id': None}
        if route == 'interpret':
            try:
                match = None if self.backend.metadata().get('mode') == 'manual_only' else resolve_rule(body['text'])
                if match:
                    prediction, rule_id = match
                    resolution = {'source': 'rule', 'model_called': False, 'rule_id': rule_id}
                    prediction = parse_prediction(json.dumps(prediction, ensure_ascii=False), REASONS)
                else:
                    resolution = {'source': 'v2' if self.backend.metadata().get('mode') != 'manual_only' else 'unavailable',
                                  'model_called': self.backend.metadata().get('mode') != 'manual_only', 'rule_id': None}
                    details = self.backend.interpret(body['text'].strip(), context)
                    prediction = parse_prediction(details['raw_output'], REASONS)
            except Exception as exc:
                failure = type(exc).__name__ + ': ' + str(exc)[:300]
        # Model inference holds no session/SQLite lock: manual recovery remains available.
        with self.lock:
            fingerprint, cached = self.precheck(route, body)
            if cached: return cached
            previous = copy.deepcopy(self.s)
            try:
                with self.db:
                    if route != 'confirm': self.s['pending'] = None
                    if route == 'interpret':
                        self.event('rule_interpretation' if resolution['source']=='rule' else 'model_interpretation',
                            {'text': body['text'], 'context': context, 'interpretation': resolution,
                            'prediction': prediction, 'inference': details, 'error': failure})
                        if failure:
                            response = self.reply('recovery_required', '해석 결과를 사용할 수 없습니다. 다시 말하거나 수동 명령을 선택해 주세요.', 'AI_UNAVAILABLE_OR_INVALID')
                        elif prediction['type'] != 'command':
                            response = self.reply(prediction['type'], QUESTIONS[prediction['reason']], prediction['reason'])
                        else:
                            veto = conservative_veto(body['text'])
                            if veto:
                                response = self.reply('clarification' if veto == 'multiple_commands' else 'no_op',
                                    QUESTIONS[veto] + ' 필요하면 수동 명령을 선택해 주세요.', veto, policy_veto=True)
                            else: response = self.propose(prediction, resolution['source'], resolution)
                    elif route == 'manual':
                        resolution = {'source': 'manual', 'model_called': False, 'rule_id': None}
                        response = self.propose(command(body['action']), 'manual', resolution)
                    elif route == 'confirm':
                        pending = self.s['pending']
                        if pending and pending['id'] == body['proposal_id']:
                            old_source = pending['source']
                            resolution = pending.get('interpretation', {'source': 'v2' if old_source=='ai' else old_source,
                                'model_called': old_source in {'ai','v2'}, 'rule_id': None})
                        response = self.confirm(body)
                    else:
                        self.s['sensor_mode'] = body['mode']
                        error, _ = self.evidence()
                        if error and self.s['status'] == 'running':
                            self.s.update(status='held', hold_reason=error)
                        response = self.reply('demo_updated', '가짜 센서 상태를 바꿨습니다. 복구해도 자동으로 재개하거나 완료하지 않습니다.')
                    response['interpretation'] = copy.deepcopy(resolution)
                    self.s['last_interpretation'] = copy.deepcopy(resolution)
                    self.s['revision'] += 1
                    self.event('decision', {'route': route, 'request_id': body['request_id'], 'response': response,
                                            'revision': self.s['revision']})
                    self.save()
                    self.db.execute('INSERT INTO requests VALUES (?,?,?)', (body['request_id'], fingerprint, json.dumps(response, ensure_ascii=False)))
                return {**response, 'replayed': False, 'state': self.view()}
            except Exception:
                self.s = previous
                raise

    @staticmethod
    def reply(kind, message, code=None, **extra):
        return {'kind': kind, 'message': message, 'code': code, **extra}

    def guard(self, cmd):
        fn, args, status = cmd['function'], cmd['arguments'], self.s['status']
        if fn in {'set_actuator', 'record_observation'}: return '오늘 배포 범위에서 이 기능은 실행하지 않습니다. 장치 제어는 비활성화되어 있습니다.'
        if fn == 'read_sensor':
            return None if args['sensor'] in {'temperature', 'voltage', 'all'} else '연결되지 않은 센서입니다.'
        if fn == 'validate_current_step':
            return None if status in {'running', 'paused', 'held'} else '진행 중인 작업이 없습니다.'
        action = args['action']
        allowed = {'start': {'ready', 'ended', 'completed'}, 'pause': {'running', 'held'},
                   'resume': {'paused', 'held'}, 'end': {'running', 'paused', 'held'},
                   'complete': {'running'}, 'undo_complete': {'running', 'paused', 'held', 'completed'},
                   'repeat': {'running', 'paused', 'held'}, 'previous': {'running', 'paused', 'held'}, 'help': {'running', 'paused', 'held'}}
        if status not in allowed.get(action, set()):
            if action == 'start': return '이미 시작한 작업이 있습니다. 현재 단계를 진행하거나, 일시정지·보류 상태라면 재개를 요청하세요.'
            if action == 'complete' and status == 'paused': return PAUSED_COMPLETE_MESSAGE
            return f'현재 상태({status})에서는 이 명령을 실행할 수 없습니다.'
        if action in {'undo_complete', 'previous'} and not self.s['completed']: return '직전 완료 기록이 없습니다.'
        if action in {'complete', 'resume'}:
            error, _ = self.evidence()
            if error:
                self.s.update(status='held', hold_reason=error)
                return error
        return None

    def propose(self, cmd, source, interpretation=None):
        error = self.guard(cmd)
        if error:
            if self.s['status']=='paused' and cmd['function']=='step_control' and cmd['arguments'].get('action')=='complete':
                return self.reply('blocked', error, 'RESUME_REQUIRED', recovery_action=resume_recovery())
            return self.reply('blocked', error, 'STATE_OR_POLICY_BLOCK')
        fn, args = cmd['function'], cmd['arguments']
        action = args.get('action')
        if fn == 'read_sensor':
            readings = self.readings()
            return self.reply('information', '가짜 센서 측정값입니다.', readings=readings if args['sensor'] == 'all' else {args['sensor']: readings[args['sensor']]})
        if fn == 'validate_current_step':
            error, evidence = self.evidence()
            return self.reply('information', error or '확인 가능한 데모 기준입니다. 자동 완료하지 않습니다.', evidence=evidence)
        if action in {'repeat', 'help', 'previous'}:
            step = self.s['completed'][-1]['step'] if action == 'previous' else self.step()
            return self.reply('information', step['guide'], step=step)
        target = self.s['completed'][-1]['step'] if action == 'undo_complete' else self.step()
        message = f"{LABELS[action]} — {target['order']}단계 ‘{target['title']}’. 실제로 이 동작을 원하나요?"
        if action == 'complete': message += ' 직접 작업 완료를 확인한 경우에만 실행하세요.'
        pending = {'id': str(uuid.uuid4()), 'command': cmd, 'source': source, 'target_step': target,
                   'interpretation': interpretation or {'source': source, 'model_called': source in {'ai','v2'}, 'rule_id': None},
                   'message': message, 'created_at': self.clock(), 'expires_at': self.clock() + 60}
        self.s['pending'] = pending
        return self.reply('confirmation_required', message, proposal=pending)

    def confirm(self, body):
        pending = self.s['pending']
        if not pending or pending['id'] != body['proposal_id']:
            return self.reply('blocked', '유효한 대기 요청이 없습니다. 최신 상태를 확인하고 다시 요청하세요.', 'INVALID_PROPOSAL')
        self.s['pending'] = None
        if self.clock() >= pending['expires_at']:
            return self.reply('blocked', '확인 시간이 지났습니다. 명령을 다시 요청하세요.', 'EXPIRED_PROPOSAL')
        if not body['accept']: return self.reply('cancelled', '해석된 요청을 취소했습니다. 작업 진행은 바꾸지 않았습니다.')
        error = self.guard(pending['command'])
        if error: return self.reply('blocked', error, 'RECHECK_BLOCK')
        action = pending['command']['arguments']['action']
        self.event('operator_confirmation', pending)
        if action == 'start':
            self.s.update(session_id=str(uuid.uuid4()), status='running', index=0, completed=[], hold_reason=None)
        elif action == 'complete':
            _, evidence = self.evidence()
            record = {'step': copy.deepcopy(self.step()), 'at': self.clock(), 'operator_confirmed': True,
                      'source': pending['source'], 'interpretation': pending.get('interpretation'),
                      'sensor_evidence': evidence, 'procedure_version': PROCEDURE['version']}
            self.s['completed'].append(record)
            self.event('step_completed', record)
            self.s['index'] += 1
            if self.s['index'] == len(STEPS): self.s['status'] = 'completed'
            else:
                error, _ = self.evidence()
                if error: self.s.update(status='held', hold_reason=error)
        elif action == 'undo_complete':
            revoked = self.s['completed'].pop()
            self.event('completion_revoked', revoked)
            self.s.update(index=revoked['step']['order']-1, status='paused', hold_reason=None)
        elif action == 'pause': self.s['status'] = 'paused'
        elif action == 'resume': self.s.update(status='running', hold_reason=None)
        elif action == 'end': self.s.update(status='ended', hold_reason=None)
        message = LABELS[action] + ' 처리했습니다.'
        if action == 'resume': message += ' 이제 현재 단계의 작업을 확인하고 완료를 다시 요청해 주세요.'
        return self.reply('executed', message, action=action)
