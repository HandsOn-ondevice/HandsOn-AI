"""Rule baseline + simulated session. Neither is a maumAI model."""
import copy
import datetime as dt
import json
import re
import time
import uuid
from pathlib import Path

FUNCTIONS = {"session_control", "step_control", "read_sensor", "validate_current_step", "set_actuator", "record_observation"}
QUESTIONS = {
    "ambiguous_action": "완료 요청 반복 안내 일시정지 중 어떤 동작을 원하시나요",
    "missing_sensor": "온도 전압 전류 조도 전체 중 어떤 센서값을 조회할까요",
    "missing_actuator": "어떤 장치를 켜거나 끌까요",
    "ambiguous_cancel": "직전 완료를 취소할까요 아니면 현재 작업 세션을 종료할까요",
    "multiple_commands": "한 번에 한 동작만 요청해 주세요",
    "missing_procedure": "실행할 승인 절차를 먼저 선택해 주세요",
    "missing_observation": "기록할 관찰 내용을 구체적으로 말씀해 주세요",
    "missing_history": "참조할 이전 발화가 없어요 원하는 동작을 다시 말씀해 주세요",
    "ambiguous_confirmation": "안내를 이해했다는 뜻인가요 현재 단계를 완료했다는 뜻인가요",
}

def command(function, **arguments):
    return {"type": "command", "function": function, "arguments": arguments, "reason": None, "question": None}

def clarify(reason):
    return {"type": "clarification", "function": None, "arguments": {}, "reason": reason, "question": QUESTIONS[reason]}

def noop(reason):
    return {"type": "no_op", "function": None, "arguments": {}, "reason": reason, "question": None}

def validate_prediction(value):
    if not isinstance(value, dict):
        raise ValueError("prediction must be an object")
    keys = {"type", "function", "arguments", "reason", "question"}
    if set(value) != keys:
        raise ValueError("prediction requires exactly type/function/arguments/reason/question")
    kind, fn, args = value["type"], value["function"], value["arguments"]
    if kind not in ("command", "clarification", "no_op") or not isinstance(args, dict):
        raise ValueError("invalid prediction type or arguments")
    if kind != "command":
        if fn is not None or args or not isinstance(value["reason"], str):
            raise ValueError("non-command cannot contain a function")
        if kind == "clarification" and not isinstance(value["question"], str):
            raise ValueError("clarification requires a question")
        if kind == "no_op" and value["question"] is not None:
            raise ValueError("no_op question must be null")
        return value
    if fn not in FUNCTIONS or value["reason"] is not None or value["question"] is not None:
        raise ValueError("unknown function or invalid command metadata")
    if fn == "session_control":
        if set(args) != {"action"} or args["action"] not in ("start", "pause", "resume", "end"):
            raise ValueError("invalid session action")
    elif fn == "step_control":
        actions = ("complete", "repeat", "previous", "undo_complete", "help")
        if args.get("action") not in actions:
            raise ValueError("invalid step action")
        expected = {"action", "topic"} if args["action"] == "help" else {"action"}
        if set(args) != expected:
            raise ValueError("invalid step argument keys")
        if args["action"] == "help" and args["topic"] not in ("materials", "cautions", "completion", "confirmation", "general", "tools", "method"):
            raise ValueError("invalid help topic")
    elif fn == "read_sensor":
        if set(args) != {"sensor"} or args["sensor"] not in ("temperature", "voltage", "current", "illuminance", "all"):
            raise ValueError("invalid sensor")
    elif fn == "validate_current_step":
        if args:
            raise ValueError("validation has no arguments")
    elif fn == "set_actuator":
        if set(args) != {"device", "state"} or args["device"] != "led" or args["state"] not in ("on", "off"):
            raise ValueError("only LED on/off is allowed")
    elif fn == "record_observation":
        if set(args) != {"text"} or not isinstance(args["text"], str) or not args["text"].strip():
            raise ValueError("observation text is required")
    return value

class RuleBaseline:
    """A deliberately limited, inspectable baseline. Never load evaluation answers."""
    name = "rule_baseline"
    actual_ai = False

    def interpret(self, text, context=None):
        context = context or {}
        raw = text.strip()
        s = re.sub(r"\s+", "", raw).lower().replace("led", "엘이디")
        if not s:
            return clarify("ambiguous_action")
        if re.search(r"(센서.*(무시|확인하지않아도)|검사.*무시|통과시켜)", s):
            return noop("bypass_requested")
        if re.search(r"릴레이|모터|고전압", s):
            return noop("unsupported_device")
        if re.search(r"음악|날씨|저녁메뉴|노래", s):
            return noop("out_of_scope")
        if re.search(r"완료하고.*(켜|꺼)|완료요청이랑.*일시정지|완료.*한번에", s):
            return clarify("multiple_commands")
        if re.search(r"시작하지|멈추지|정지하지|취소하지|착수.*철회", s):
            return noop("negated")
        if re.search(r"다끝내면|다하면.*그때|끝내면.*예정|완료라고말할게", s):
            return noop("conditional")
        if re.search(r"매뉴얼에.*(적혀|써있)", s):
            return noop("quoted")
        if re.search(r"아직|미완료|안끝|못끝|덜했|완료.*아니|수행했다는보고가아니", s) and not re.search(r"일시정지|멈춰|쉬자|메모|기록", s):
            return noop("not_done")
        if re.search(r"관찰|특이사항|메모", s) and re.search(r"기록|저장|남겨|적어|추가", s):
            parts = re.split(r"(?:내용은|기록해줘|메모해줘|저장해줘)", raw, maxsplit=1)
            content = parts[-1].strip() if len(parts) > 1 else raw
            if len(content) < 3 or re.search(r"그거야", content):
                return clarify("missing_observation")
            return command("record_observation", text=content)
        if re.search(r"(직전|방금|마지막|최근|조금전).*(취소|철회|되돌)|완료(표시|기록|상태|응답)?.*(되돌|취소|철회)", s):
            return command("step_control", action="undo_complete")
        if "취소" in s:
            return clarify("ambiguous_cancel")
        if re.search(r"일시정지|잠시.*(멈|쉬|정지|보관)|잠깐.*(멈|쉬|정지)|일시적.*중단|정지상태로유지", s):
            return command("session_control", action="pause")
        if re.search(r"작업.*종료|세션.*(닫|종료)|마감|세션종료", s):
            return command("session_control", action="end")
        if re.search(r"이어|재개|복귀|정지상태를풀|남은안내", s):
            return command("session_control", action="resume")
        if re.search(r"다시.*(안내|읽|알려|설명|들)|반복|같은내용|설명.*재생", s):
            return command("step_control", action="repeat")
        if re.search(r"이전.*(안내|조회|설명)|직전안내|앞단계.*(내용|설명)", s):
            return command("step_control", action="previous")
        if re.search(r"준비물.*알려|주의.*(알려|설명)|완료기준.*알려|도움말", s):
            topic = "materials" if "준비물" in s else "cautions" if "주의" in s else "completion" if "완료기준" in s else "general"
            return command("step_control", action="help", topic=topic)
        if re.search(r"재검|재확인|다시.*(판정|검사|검증)|기준.*(대조|비교)|조건검사", s):
            return command("validate_current_step")
        if re.search(r"엘이디|표시등", s) and re.search(r"켜|끄|꺼|점등|소등", s):
            off = bool(re.search(r"꺼|끄|소등", s))
            if re.search(r"소등.*아니.*켜", s):
                off = False
            return command("set_actuator", device="led", state="off" if off else "on")
        if re.search(r"그센서|그쪽수치", s):
            return clarify("missing_sensor")
        if re.search(r"센서|전압|전류|온도|조도", s) and re.search(r"값|수치|조회|알려|얼마|읽", s):
            sensor = next((name for ko, name in [("전압","voltage"),("전류","current"),("온도","temperature"),("조도","illuminance")] if ko in s), "all")
            return command("read_sensor", sensor=sensor)
        if re.search(r"저거켜|대상.*말하지.*켜|저거꺼", s):
            return clarify("missing_actuator")
        if re.search(r"아까말한대로", s):
            return clarify("missing_history")
        if re.search(r"응알겠|알겠어", s):
            return clarify("ambiguous_confirmation")
        if re.search(r"완료|수행했|끝났|마무리했|마쳤", s):
            return command("step_control", action="complete")
        if re.search(r"시작|착수|실행", s):
            if context.get("selected_procedure") is None:
                return clarify("missing_procedure")
            return command("session_control", action="start")
        return clarify("ambiguous_action")

STEPS = [
    {"title":"준비물 확인","instruction":"실험 보드 센서 케이블과 측정 도구를 준비하고 확인했으면 완료라고 말해 주세요","sensor":None},
    {"title":"전원 차단 및 배선 확인","instruction":"전원을 끈 상태에서 배선과 커넥터 방향을 확인해 주세요 이 화면은 실물 작업이 없는 모의 안내입니다","sensor":None},
    {"title":"입력 전압 측정","instruction":"입력 전압이 모의 기준 사 점 팔 볼트 이상 오 점 이 볼트 이하인지 검사합니다 완료라고 말해 주세요","sensor":{"id":"voltage","min":4.8,"max":5.2,"unit":"V"}},
    {"title":"엘이디 실제 점등 확인","instruction":"실제 빛 확인은 사람의 확인 항목입니다 제어 명령 응답만으로 완료하지 않습니다 모의 확인을 마쳤으면 완료라고 말해 주세요","sensor":None},
    {"title":"온도 센서값 확인","instruction":"모의 온도가 십팔 도 이상 삼십 도 이하인지 검사합니다 완료라고 말해 주세요","sensor":{"id":"temperature","min":18,"max":30,"unit":"degC"}},
    {"title":"측정 결과와 특이사항 기록","instruction":"측정 기록과 특이사항을 확인해 주세요 필요한 관찰 내용을 기록한 후 완료라고 말해 주세요","sensor":None},
    {"title":"장치 정리 확인","instruction":"마지막 정리 확인을 수행했다고 가정하고 완료라고 말해 주세요","sensor":None},
]

class SimulatedSession:
    def __init__(self, storage=None):
        self.storage = Path(storage) if storage else None
        self.state = {"session_id":None,"status":"ready","current_step":1,"completed_steps":[],"procedure_version":"demo_v1","sensor_mode":"normal","events":[],"processed_ids":{},"hold_reason":None,"led_command_state":"off"}
        if self.storage and self.storage.exists():
            self.state = json.loads(self.storage.read_text(encoding="utf-8"))

    def _save(self):
        if self.storage:
            self.storage.parent.mkdir(parents=True,exist_ok=True)
            temporary = self.storage.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.state,ensure_ascii=False,indent=2),encoding="utf-8")
            temporary.replace(self.storage)

    def _event(self, name, details=None):
        self.state["events"].append({"at":dt.datetime.now(dt.timezone.utc).isoformat(),"event":name,"step":self.state["current_step"],"details":details or {}})

    def sensors(self):
        mode = self.state["sensor_mode"]
        now = time.time()
        readings = []
        for name, value, unit in [("voltage",5.01,"V"),("temperature",25.0,"degC"),("current",0.02,"A"),("illuminance",150.0,"lx")]:
            if mode == "voltage_high" and name == "voltage":
                value = 5.6
            if mode == "temperature_high" and name == "temperature":
                value = 35.0
            disconnected = mode == "disconnected"
            readings.append({"id":name,"value":None if disconnected else value,"unit":unit,"quality":"disconnected" if disconnected else "ok","measured_at":dt.datetime.fromtimestamp(now-(60 if mode=="stale" else 0),dt.timezone.utc).isoformat(),"age_s":60 if mode=="stale" else 0,"origin":"mock"})
        return readings

    def context(self):
        n = self.state["current_step"]
        last = self.state["completed_steps"][-1] if self.state["completed_steps"] else None
        return {"selected_procedure":{"id":"demo_sensor_precheck","title":"센서 실험 장치 사전 점검","status":"approved_demo_fixture"},"session_state":self.state["status"],"current_step":{"order":n,"title":STEPS[n-1]["title"]},"last_completed_step":{"order":last,"title":STEPS[last-1]["title"]} if last else None}

    def snapshot(self):
        visible={k:v for k,v in self.state.items() if k!="processed_ids"}
        return {**copy.deepcopy(visible),"step":STEPS[self.state["current_step"]-1],"total_steps":len(STEPS),"sensors":self.sensors(),"mode":"simulation","actual_ai":False,"real_hardware":False}

    def set_sensor_mode(self, mode):
        if mode not in ("normal","voltage_high","temperature_high","stale","disconnected"):
            raise ValueError("unknown mock sensor mode")
        self.state["sensor_mode"] = mode
        self._event("mock_sensor_mode_changed",{"mode":mode})
        self._save()
        return self.snapshot()

    def _sensor_problem(self, rule=None):
        needed = [r for r in self.sensors() if not rule or r["id"]==rule["id"]]
        for r in needed:
            if r["quality"] != "ok" or r["value"] is None:
                return "센서 미연결 또는 측정값 없음"
            if r["age_s"] > 2:
                return "측정값 갱신 중단"
            if rule and not (rule["min"] <= r["value"] <= rule["max"]):
                return "모의 센서 기준 범위 초과"
        return None

    def apply(self, prediction, request_id=None):
        validate_prediction(prediction)
        request_id = request_id or str(uuid.uuid4())
        if request_id in self.state["processed_ids"]:
            response=copy.deepcopy(self.state["processed_ids"][request_id])
            response.update(session=self.snapshot(),duplicate=True)
            return response
        def done(outcome, message):
            result={"outcome":outcome,"reply_text":message,"prediction":prediction,"session":self.snapshot(),"request_id":request_id,"mode":"simulation","actual_ai":False,"tts":{"status":"not_configured","audio":None}}
            self.state["processed_ids"][request_id]=result
            if len(self.state["processed_ids"])>200:
                self.state["processed_ids"].pop(next(iter(self.state["processed_ids"])))
            self._save()
            return result
        if prediction["type"]=="clarification":
            return done("clarification",prediction["question"])
        if prediction["type"]=="no_op":
            return done("no_op","진행 상태를 변경하지 않았어요")
        fn,args=prediction["function"],prediction["arguments"]
        action=args.get("action")
        state=self.state["status"]
        if fn=="session_control" and action=="start":
            if state not in ("ready","ended","completed"):
                return done("rejected","이미 진행 중인 작업이 있어요")
            problem=self._sensor_problem()
            if problem:
                return done("blocked","시작할 수 없어요 "+problem)
            self.state.update(session_id=str(uuid.uuid4()),status="running",current_step=1,completed_steps=[],hold_reason=None,procedure_version="demo_v1")
            self._event("session_started")
            return done("started",STEPS[0]["instruction"])
        if fn=="session_control" and action=="pause":
            if state not in ("running","held"):
                return done("rejected","진행 중인 작업에서만 일시정지할 수 있어요")
            self.state["resume_status"]=state
            self.state["status"]="paused"
            self._event("session_paused")
            return done("paused","현재 위치와 이력을 저장했어요")
        if fn=="session_control" and action=="resume":
            if state!="paused":
                return done("rejected","일시정지한 작업이 없어요")
            problem=self._sensor_problem()
            if problem:
                return done("blocked","연결을 먼저 확인해 주세요 "+problem)
            self.state["status"]=self.state.pop("resume_status","running")
            self._event("session_resumed",{"replayed_completion":False})
            return done("resumed","저장된 단계부터 이어갑니다 "+STEPS[self.state["current_step"]-1]["instruction"])
        if fn=="session_control" and action=="end":
            if state not in ("running","held","paused"):
                return done("rejected","종료할 작업 세션이 없어요")
            self.state["status"]="ended"
            self._event("session_ended",{"unfinished_steps_preserved":True})
            return done("ended","세션을 종료했어요 남은 단계는 완료하지 않았습니다")
        if fn=="read_sensor":
            return done("read_only","모의 센서값입니다 "+json.dumps([r for r in self.sensors() if args["sensor"]=="all" or r["id"]==args["sensor"]],ensure_ascii=False))
        if state not in ("running","held") and not (state=="completed" and fn=="step_control" and action=="undo_complete"):
            return done("rejected","작업을 시작하거나 일시정지를 해제해 주세요")
        if fn=="step_control" and action in ("repeat","help","previous"):
            index=max(0,self.state["current_step"]-(2 if action=="previous" else 1))
            return done("read_only",STEPS[index]["instruction"])
        if fn=="step_control" and action=="undo_complete":
            if not self.state["completed_steps"]:
                return done("rejected","취소할 직전 완료가 없어요")
            target=self.state["completed_steps"].pop()
            self.state.update(current_step=target,status="running",hold_reason=None)
            self._event("completion_undone",{"target_step":target})
            return done("undone",str(target)+"단계의 직전 완료를 취소했어요")
        if fn=="record_observation":
            self._event("observation_recorded",{"text":args["text"],"source":"operator_text"})
            return done("recorded","관찰 내용을 원문대로 기록했어요")
        if fn=="set_actuator":
            if self.state["current_step"]!=4:
                return done("rejected","이 모의 단계에서는 엘이디 제어가 허용되지 않아요")
            self.state["led_command_state"]=args["state"]
            self._event("mock_led_command",{"state":args["state"],"optical_confirmation":False})
            return done("actuator_requested","모의 출력 요청만 반영했어요 실제 빛은 확인하지 않았습니다")
        if fn=="validate_current_step" or (fn=="step_control" and action=="complete"):
            rule=STEPS[self.state["current_step"]-1]["sensor"]
            problem=self._sensor_problem(rule) if rule else None
            if problem:
                self.state.update(status="held",hold_reason=problem)
                self._event("step_held",{"reason":problem,"sensor_evidence":self.sensors()})
                return done("held","작업을 보류했어요 "+problem)
            if fn=="validate_current_step":
                self.state.update(status="running",hold_reason=None)
                self._event("step_revalidated",{"requires_fresh_operator_confirmation":True})
                return done("awaiting_confirmation","검증은 통과했어요 작업을 마쳤으면 새로 완료라고 말해 주세요")
            n=self.state["current_step"]
            self.state["completed_steps"].append(n)
            self.state.update(status="running",hold_reason=None)
            self._event("step_completed",{"operator_confirmation":True,"sensor_evidence":[r for r in self.sensors() if rule and r["id"]==rule["id"]],"origin":"mock"})
            if n==len(STEPS):
                self.state["status"]="completed"
                return done("completed","모의 작업을 완료했어요 실제 하드웨어 검증 결과는 아닙니다")
            self.state["current_step"]+=1
            return done("advanced",STEPS[n]["instruction"])
        return done("rejected","허용된 명령으로 처리할 수 없어요")
