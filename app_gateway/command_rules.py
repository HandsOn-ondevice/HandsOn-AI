"""Exact whole-utterance aliases only. Never substring-match a positive command."""
import re
import unicodedata

VERSION = 'explicit-commands-v1'
ALIASES = {
    'start': ['시작', '시작해', '시작해줘', '시작해주세요', '작업 시작', '작업 시작해',
              '작업 시작해줘', '작업 시작해주세요', '새 작업 시작', '새 작업 시작해', '새 작업 시작해줘', '새 작업 시작해주세요'],
    'complete': ['완료', '완료했어', '완료했어요', '완료했습니다', '작업 완료', '현재 단계 완료',
                 '현재 단계 완료했어', '현재 단계 완료했어요', '현재 단계 완료해', '현재 단계 완료해줘', '현재 단계 완료해주세요'],
    'repeat': ['반복', '반복 안내', '반복해', '반복해줘', '다시 안내해', '다시 안내해줘', '다시 안내해주세요',
               '현재 단계 다시 안내해', '현재 단계 다시 안내해줘', '현재 단계 다시 안내해주세요', '현재 단계 다시 설명해줘'],
    'undo_complete': ['직전 완료 취소', '직전 완료 취소해', '직전 완료 취소해줘', '직전 완료 취소해주세요',
                      '방금 완료 취소해', '방금 완료 취소해줘', '마지막 완료 취소해', '마지막 완료 취소해줘'],
    'pause': ['일시정지', '일시정지해', '일시정지해줘', '일시정지해주세요', '작업 일시정지',
              '작업 일시정지해', '작업 일시정지해줘', '작업 일시정지해주세요'],
    'resume': ['재개', '재개해', '재개해줘', '재개해주세요', '작업 재개', '작업 재개해',
               '작업 재개해줘', '작업 재개해주세요', '작업 이어서 진행해', '작업 이어서 진행해줘'],
}
AMBIGUOUS_CANCEL = ['취소', '취소해', '취소해줘', '취소해주세요', '작업 취소', '작업 취소해']


def normalize(text):
    # Preserve negation, quoting, questions and connectors. Only whitespace and
    # terminal full stops/exclamation marks are normalized for exact matching.
    return re.sub(r'\s+', '', unicodedata.normalize('NFC', text).strip()).rstrip('.!。！')


INDEX = {}
for action, aliases in ALIASES.items():
    for alias in aliases:
        key = normalize(alias)
        if key in INDEX: raise ValueError('duplicate rule alias: '+alias)
        INDEX[key] = action


def resolve(text):
    key = normalize(text)
    if key in {normalize(s) for s in AMBIGUOUS_CANCEL}:
        return {'type':'clarification', 'function':None, 'arguments':{}, 'reason':'ambiguous_cancel',
                'question':'직전 완료 기록을 취소할까요, 작업을 종료할까요?'}, VERSION+'/ambiguous_cancel'
    action = INDEX.get(key)
    if action is None: return None
    function = 'session_control' if action in {'start', 'pause', 'resume'} else 'step_control'
    return {'type':'command','function':function,'arguments':{'action':action},'reason':None,'question':None}, VERSION+'/'+action
