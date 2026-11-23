"""Pinned, offline v2 inference. No training, fallback, or device access."""
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / 'hands_on_llama_baseline'
sys.path.insert(0, str(BASE))
ADAPTER = BASE / 'v2/imports/import_20261028T042551Z_6594c1'
ADAPTER_SHA = '0e202f703bf83ae8a34d15d60aaa5ca544e6bd62e07967fe2605c594c60641d8'
PROMPT = BASE / 'lora_data/system_prompt.txt'
PROMPT_SHA = 'a7db1f3698c37f28351a0f0102d39edb3853567241daa48e4e3059f1ed84c46c'
REVISION = '9213176726f574b556790deb65791e0c5aa438b6'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class ManualOnly:
    def metadata(self):
        return {'mode': 'manual_only', 'actual_llm': False, 'maum_ai_model': False}

    def interpret(self, text, context):
        raise RuntimeError('AI_DISABLED')


class V2:
    def __init__(self):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
        if sha(ADAPTER / 'adapter_model.safetensors') != ADAPTER_SHA or sha(PROMPT) != PROMPT_SHA:
            raise RuntimeError('Pinned v2 adapter or concise prompt checksum mismatch')
        record = json.loads((ADAPTER / 'import_record.json').read_text())
        for name, key in [('adapter_config.json', 'adapter_config_sha256'),
                          ('export_manifest.json', 'export_manifest_sha256')]:
            if sha(ADAPTER / name) != record[key]:
                raise RuntimeError('v2 artifact checksum mismatch: ' + name)
        exported = json.loads((ADAPTER / 'export_manifest.json').read_text())
        if exported['training_status']['status'] != 'complete':
            raise RuntimeError('v2 training incomplete')
        cfg = exported['training_config']
        if cfg['base_revision'] != REVISION or cfg['prompt_sha256'] != PROMPT_SHA:
            raise RuntimeError('v2 base/prompt mismatch')
        from lora import AdapterBackend
        self.model = AdapterBackend(ADAPTER, max_new_tokens=192)
        if self.model.metadata()['revision'] != REVISION:
            raise RuntimeError('Base revision mismatch')
        self.prompt = PROMPT.read_text()
        self.lock = threading.Lock()

    def metadata(self):
        return {**self.model.metadata(), 'mode': 'v2', 'actual_llm': True,
                'prompt_sha256': PROMPT_SHA, 'training_performed': False}

    def interpret(self, text, context):
        from baseline import build_messages
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('AI_BUSY')
        try:
            started = time.monotonic()
            result = self.model.generate(build_messages(text, context, self.prompt))
            # Late output is rejected; this is not cancellation of an in-flight MPS kernel.
            if time.monotonic() - started > 20 or result['hit_max_new_tokens']:
                raise RuntimeError('AI_LATE_OR_TRUNCATED')
            return result
        finally:
            self.lock.release()
