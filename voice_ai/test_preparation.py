import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave
from pathlib import Path

from core import SimulatedSession, command, noop, clarify
from server import make_server

class FlowTests(unittest.TestCase):
    def test_complete_hold_retry_requires_new_confirmation(self):
        s=SimulatedSession()
        s.apply(command("session_control",action="start"))
        s.apply(command("step_control",action="complete"))
        s.apply(command("step_control",action="complete"))
        self.assertEqual(s.state["current_step"],3)
        s.set_sensor_mode("voltage_high")
        self.assertEqual(s.apply(command("step_control",action="complete"))["outcome"],"held")
        self.assertEqual(s.state["current_step"],3)
        s.set_sensor_mode("normal")
        s.apply(command("validate_current_step"))
        self.assertEqual(s.state["current_step"],3)
        self.assertEqual(s.apply(command("step_control",action="complete"))["outcome"],"advanced")
        self.assertEqual(s.state["current_step"],4)

    def test_noop_and_clarification_do_not_advance(self):
        s=SimulatedSession();s.apply(command("session_control",action="start"))
        for p in (noop("not_done"),clarify("ambiguous_action")):
            s.apply(p)
        self.assertEqual(s.state["current_step"],1)
        self.assertEqual(s.state["completed_steps"],[])

    def test_duplicate_is_not_another_completion(self):
        s=SimulatedSession();s.apply(command("session_control",action="start"))
        s.apply(command("step_control",action="complete"),"one")
        response=s.apply(command("step_control",action="complete"),"one")
        self.assertTrue(response["duplicate"])
        self.assertEqual(s.state["current_step"],2)
        self.assertEqual(s.state["completed_steps"],[1])

    def test_pause_persistence_resume_undo(self):
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/"state.json"
            s=SimulatedSession(file);s.apply(command("session_control",action="start"))
            s.apply(command("step_control",action="complete"))
            s.apply(command("session_control",action="pause"))
            s=SimulatedSession(file)
            self.assertEqual(s.state["status"],"paused")
            s.apply(command("session_control",action="resume"))
            self.assertEqual(s.state["current_step"],2)
            s.apply(command("step_control",action="undo_complete"))
            self.assertEqual(s.state["current_step"],1)
            self.assertEqual(s.state["completed_steps"],[])

    def test_disconnected_start_and_stale_completion(self):
        s=SimulatedSession();s.set_sensor_mode("disconnected")
        self.assertEqual(s.apply(command("session_control",action="start"))["outcome"],"blocked")
        s.set_sensor_mode("normal");s.apply(command("session_control",action="start"))
        s.apply(command("step_control",action="complete"));s.apply(command("step_control",action="complete"))
        s.set_sensor_mode("stale")
        self.assertEqual(s.apply(command("step_control",action="complete"))["outcome"],"held")

    def test_unsupported_function_rejected_and_led_not_completion(self):
        s=SimulatedSession()
        with self.assertRaises(ValueError):
            s.apply({"type":"command","function":"force_complete","arguments":{},"reason":None,"question":None})
        s.apply(command("session_control",action="start"))
        self.assertEqual(s.apply(command("set_actuator",device="led",state="on"))["outcome"],"rejected")
        self.assertEqual(s.state["completed_steps"],[])

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory()
        cls.server=make_server(port=0,storage=Path(cls.directory.name)/"session.json")
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.url="http://127.0.0.1:"+str(cls.server.server_port)
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.directory.cleanup()
    def post(self,route,body,content_type="application/json"):
        raw=json.dumps(body).encode() if isinstance(body,dict) else body
        request=urllib.request.Request(self.url+route,data=raw,headers={"Content-Type":content_type},method="POST")
        try:
            response=urllib.request.urlopen(request)
        except urllib.error.HTTPError as response:
            return response.code,json.loads(response.read())
        with response:
            return response.status,json.loads(response.read())
    def test_explicit_component_not_configured(self):
        for route in ("/v1/stt","/v1/tts"):
            code,data=self.post(route,{})
            self.assertEqual(code,501);self.assertFalse(data["actual_inference"])
    def test_text_interpretation_and_session_api(self):
        code,data=self.post("/v1/command/interpret",{"text":"작업 시작해","context":{"selected_procedure":{"id":"demo"}}})
        self.assertEqual(code,200);self.assertEqual(data["prediction"],command("session_control",action="start"))
        self.assertFalse(data["actual_ai"])
    def test_recording_storage_without_fake_transcript(self):
        buffer=io.BytesIO()
        with wave.open(buffer,"wb") as audio:
            audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(16000);audio.writeframes(b"\0"*3200)
        code,data=self.post("/v1/audio/recordings",buffer.getvalue(),"audio/wav")
        self.assertEqual(code,201);self.assertIsNone(data["transcript"])
        with urllib.request.urlopen(self.url+data["audio_url"]) as response:
            self.assertEqual(response.read(),buffer.getvalue())
    def test_empty_and_invalid_input_rejected(self):
        code,_=self.post("/v1/session/commands",{"text":""})
        self.assertEqual(code,400)
        code,_=self.post("/v1/mock/sensors",{"mode":"fake_real_hardware"})
        self.assertEqual(code,400)

if __name__=="__main__":
    unittest.main(verbosity=2)
