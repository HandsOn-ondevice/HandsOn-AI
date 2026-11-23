"""Local integration server. Default NLU is a rule baseline, not maumAI."""
import argparse
import json
import mimetypes
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from core import RuleBaseline, SimulatedSession, validate_prediction
from doctor import inspect_environment

ROOT=Path(__file__).resolve().parent

class ExternalHttpInterpreter:
    name="external_http_unverified"
    actual_ai=None
    def __init__(self,url):
        if not url.startswith(("http://","https://")):
            raise ValueError("adapter URL must use HTTP or HTTPS")
        self.url=url
    def interpret(self,text,context):
        headers={"Content-Type":"application/json"}
        key=os.environ.get("HANDSON_MAUM_API_KEY")
        if key:
            headers["Authorization"]="Bearer "+key
        req=urllib.request.Request(self.url,data=json.dumps({"text":text,"context":context},ensure_ascii=False).encode(),headers=headers,method="POST")
        with urllib.request.urlopen(req,timeout=15) as reply:
            data=json.loads(reply.read(512_000))
        return validate_prediction(data.get("prediction",data))

def make_server(host="127.0.0.1",port=8765,storage=None,adapter_url=None):
    engine=SimulatedSession(storage)
    interpreter=ExternalHttpInterpreter(adapter_url) if adapter_url else RuleBaseline()
    lock=threading.RLock()
    recordings=Path(storage).parent/"recordings" if storage else ROOT/"runtime/recordings"
    recordings.mkdir(parents=True,exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        server_version="HandsOnPreparation/1.0"
        def log_message(self,fmt,*args):
            # Do not print request bodies, recordings or credentials.
            print("%s %s"%(self.command,self.path.split("?")[0]))
        def send_json(self,status,data):
            raw=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def json_body(self):
            size=int(self.headers.get("Content-Length","0"))
            if size<=0 or size>200_000:
                raise ValueError("JSON body missing or too large")
            value=json.loads(self.rfile.read(size))
            if not isinstance(value,dict):
                raise ValueError("JSON body must be an object")
            return value
        def do_GET(self):
            route=self.path.split("?")[0]
            if route=="/health":
                return self.send_json(200,{"status":"ok","mode":"simulation","nlu_backend":interpreter.name,"actual_nlu_ai":interpreter.actual_ai,"stt":"not_configured","tts":"not_configured","hardware":"mock"})
            if route=="/v1/session":
                with lock:
                    return self.send_json(200,engine.snapshot())
            if route=="/v1/environment":
                return self.send_json(200,inspect_environment())
            if route=="/v1/evaluation/cases":
                return self.send_json(200,json.loads((ROOT/"data/evaluation_cases.json").read_text(encoding="utf-8")))
            if route=="/v1/events":
                with lock:
                    return self.send_json(200,{"events":engine.snapshot()["events"],"origin":"mock_session"})
            audio=re.fullmatch(r"/v1/audio/recordings/([0-9a-f-]+)",route)
            if audio:
                matches=list(recordings.glob(audio[1]+".*"))
                if not matches:
                    return self.send_json(404,{"error":"recording_not_found"})
                file=matches[0]
                data=file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type",mimetypes.guess_type(file.name)[0] or "application/octet-stream")
                self.send_header("Content-Length",str(len(data)))
                self.end_headers();self.wfile.write(data);return
            static={"/":"index.html","/app.js":"app.js","/style.css":"style.css"}
            if route in static:
                file=ROOT/"ui"/static[route]
                data=file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type",(mimetypes.guess_type(file.name)[0] or "text/plain")+"; charset=utf-8")
                self.send_header("Content-Length",str(len(data)))
                self.end_headers();self.wfile.write(data);return
            self.send_json(404,{"error":"not_found"})
        def do_POST(self):
            route=self.path.split("?")[0]
            try:
                if route in ("/v1/stt","/v1/tts"):
                    return self.send_json(501,{"component":route.rsplit("/",1)[-1],"status":"not_configured","actual_inference":False,"error":"model_and_runtime_not_provided","text":None,"audio":None})
                if route=="/v1/audio/recordings":
                    size=int(self.headers.get("Content-Length","0"))
                    mime=self.headers.get("Content-Type","").split(";")[0]
                    extension={"audio/webm":".webm","audio/ogg":".ogg","audio/mp4":".m4a","audio/wav":".wav","audio/x-wav":".wav"}.get(mime)
                    if not extension or not 0<size<=8_000_000:
                        raise ValueError("supported audio body up to 8 MB is required")
                    content=self.rfile.read(size)
                    if len(content)!=size:
                        raise ValueError("incomplete audio upload")
                    identifier=str(uuid.uuid4())
                    (recordings/(identifier+extension)).write_bytes(content)
                    return self.send_json(201,{"recording_id":identifier,"bytes":size,"mime_type":mime,"audio_url":"/v1/audio/recordings/"+identifier,"stt_status":"not_run","transcript":None,"note":"브라우저 원본 컨테이너 저장 실제 STT 전 WAV 변환 필요 여부 확인"})
                body=self.json_body()
                if route=="/v1/mock/sensors":
                    with lock:
                        return self.send_json(200,engine.set_sensor_mode(body.get("mode")))
                if route in ("/v1/command/interpret","/v1/session/commands"):
                    text=body.get("text")
                    if not isinstance(text,str) or not text.strip() or len(text)>4000:
                        raise ValueError("text must contain 1 to 4000 characters")
                    supplied=body.get("context")
                    if supplied is not None and not isinstance(supplied,dict):
                        raise ValueError("context must be an object")
                    with lock:
                        start=time.perf_counter()
                        prediction=validate_prediction(interpreter.interpret(text,supplied if supplied is not None else engine.context()))
                        elapsed=round((time.perf_counter()-start)*1000,3)
                        result={"prediction":prediction,"backend":interpreter.name,"actual_ai":interpreter.actual_ai,"input_mode":"text","text_backend_ms":elapsed}
                        if route.endswith("/commands"):
                            request_id=body.get("request_id")
                            if request_id is not None and (not isinstance(request_id,str) or len(request_id)>100):
                                raise ValueError("request_id must be a short string")
                            result.update(engine.apply(prediction,request_id))
                            result["nlu_backend"]=interpreter.name
                            result["nlu_actual_ai"]=interpreter.actual_ai
                            result["audio_recording_id"]=body.get("recording_id")
                        return self.send_json(200,result)
                return self.send_json(404,{"error":"not_found"})
            except (ValueError,TypeError,json.JSONDecodeError) as exc:
                self.send_json(400,{"error":"invalid_request","message":str(exc)})
            except (urllib.error.URLError,TimeoutError) as exc:
                self.send_json(502,{"error":"external_adapter_unavailable","message":type(exc).__name__,"state_changed":False})
    server=ThreadingHTTPServer((host,port),Handler)
    server.daemon_threads=True
    return server

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--storage",type=Path,default=ROOT/"runtime/session.json")
    p.add_argument("--adapter-url",default=None,help="Your JSON-converting maumAI adapter endpoint, not a pre-defined official API")
    args=p.parse_args()
    server=make_server(args.host,args.port,args.storage,args.adapter_url)
    print("HandsOn demo: http://"+args.host+":"+str(server.server_port),flush=True)
    print("Default mode: rule baseline + mock sensors. Actual STT/LLM/TTS is not configured.",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__=="__main__":
    main()
