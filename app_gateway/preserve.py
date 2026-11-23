"""Hash existing artifacts, never modify them. Run before / after implementation."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    target = HERE / 'checks/preservation_before.json'
    target.parent.mkdir(exist_ok=True)
    if sys.argv[1] == 'before':
        files = {}
        for folder in ('hands_on_llama_baseline', 'hands_on_voice_ai'):
            for p in (ROOT / folder).rglob('*'):
                if p.is_file() and not {'.venv', '__pycache__', '.cache', '.git'}.intersection(p.parts):
                    files[str(p.relative_to(ROOT))] = digest(p)
        with target.open('x') as f:
            json.dump(files, f, ensure_ascii=False, indent=2)
        print('Recorded', len(files), 'existing files')
    else:
        before = json.loads(target.read_text())
        changed = [p for p, sha in before.items() if not (ROOT / p).is_file() or digest(ROOT / p) != sha]
        result = {'checked_files': len(before), 'all_preserved': not changed, 'changed': changed}
        with (target.parent / 'preservation_after.json').open('w') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(json.dumps(result, ensure_ascii=False))
        return bool(changed)


if __name__ == '__main__':
    raise SystemExit(main())
