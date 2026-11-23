"""Hash existing artifacts without importing or running a model."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
EXCLUDED = {'.venv', '__pycache__', '.cache', '.pytest_cache', 'runtime', 'checks'}
ROOT_NAMES = (
    'hands_on_llama_baseline', 'hands_on_app_gateway',
    'HandsOn_Colab', 'HandsOn_Colab_v2', 'HandsOn_Colab_v2_reviewed',
    'HandsOn_Colab_v3_reviewed', 'outputs',
)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def existing_files():
    for name in ROOT_NAMES:
        root = PROJECT / name
        if not root.exists():
            continue
        for path in sorted(root.rglob('*')):
            if path.is_symlink() or not path.is_file():
                continue
            if EXCLUDED.intersection(path.relative_to(root).parts) or path.suffix == '.pyc':
                continue
            yield path


def new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def capture(destination):
    files = {str(path.relative_to(PROJECT)): {'sha256': digest(path), 'bytes': path.stat().st_size}
             for path in existing_files()}
    new_json(destination, {'created_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                           'scope': list(ROOT_NAMES), 'excluded': sorted(EXCLUDED), 'files': files})
    print(f'기존 파일 {len(files)}개 보존 기준 저장: {destination}')


def verify(snapshot, destination):
    original = json.loads(snapshot.read_text(encoding='utf-8'))
    missing, changed = [], []
    for name, expected in original['files'].items():
        path = PROJECT / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            changed.append(name)
    report = {'checked_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'snapshot': str(snapshot), 'checked_files': len(original['files']),
              'unchanged': not missing and not changed, 'missing': missing, 'changed': changed,
              'new_model_evaluations_performed': False, 'training_performed': False}
    new_json(destination, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report['unchanged']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    cap = sub.add_parser('capture')
    cap.add_argument('--output', type=Path, required=True)
    check = sub.add_parser('verify')
    check.add_argument('--snapshot', type=Path, required=True)
    check.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'capture':
        capture(args.output)
    elif not verify(args.snapshot, args.output):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
