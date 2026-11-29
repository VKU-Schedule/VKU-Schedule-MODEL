"""Deterministic, meaning-preserving repair of a model's JSON v2 output (inference only).

Only rewrites forms the spec already defines as equivalent or forbidden; never invents constraints:
- start_time/end_time "8", "8h", "8 giờ", "8:00", "8h30" -> "HH:MM"; level "normal" and null/empty keys dropped;
- review keeps only "phrase" (llm-guide 2.1); duplicate constraints removed;
- an unsupported string is replaced by the clause of the sentence it was copied from when the model
  paraphrased it slightly (the server shows it verbatim to the student).
repair() returns (document or None, notes). None means the output is not valid JSON v2: retry decoding.

Vendored from VKU-Schedule-TRAIN-MODEL@af658e3 `scripts/postprocess.py` (schema: `kaggle_dataset/schema.json`,
identical to VKU-Schedule-SERVER-NSGA2 `docs/specs/json_v2/schema.json`). Only change: the validator loads
`schema.json` next to this file. Keep both copies in sync when the training repo changes them.
"""
import copy
import json
import re
import unicodedata
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent / 'schema.json'
_VALIDATOR = None


def strict_json(text):
    """json.loads that rejects duplicate keys and NaN/Infinity (scripts/common.py)."""
    def reject(value):
        raise ValueError(f'non-finite JSON constant: {value}')

    def reject_duplicate_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key: {key}')
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=reject_duplicate_pairs, parse_constant=reject)


def _validator():
    global _VALIDATOR
    if _VALIDATOR is None:
        from jsonschema import Draft202012Validator
        schema = strict_json(SCHEMA_PATH.read_text(encoding='utf-8'))
        Draft202012Validator.check_schema(schema)
        _VALIDATOR = Draft202012Validator(schema)
    return _VALIDATOR


def _fold(text):
    text = unicodedata.normalize('NFD', str(text).replace('đ', 'd').replace('Đ', 'D'))
    return re.sub(r'\s+', ' ', ''.join(c for c in text if unicodedata.category(c) != 'Mn')).casefold().strip()


def _time(value):
    if not isinstance(value, str):
        return value
    m = re.fullmatch(r'\s*(\d{1,2})\s*(?::|h|g|giờ)?\s*(\d{2})?\s*(?:phút)?\s*(sáng|chiều|tối)?\s*', value.lower())
    if not m:
        return value
    hour, minute = int(m[1]), int(m[2] or 0)
    if m[3] in ('chiều', 'tối') and hour < 12:
        hour += 12
    return f'{hour:02d}:{minute:02d}' if hour < 24 and minute < 60 else value


def _clean_filter(f):
    out = {}
    for key, value in f.items():
        if value is None or value == [] or value == {}:
            continue
        if key in ('start_time', 'end_time'):
            value = {k: _time(v) for k, v in value.items()} if isinstance(value, dict) else _time(value)
        if key == 'review' and isinstance(value, dict) and 'phrase' in value:
            value = {'phrase': value['phrase']}
        out[key] = value
    return out


def _clauses(sentence):
    parts = re.split(r'(?<=[.;!?\n])\s*|,\s+(?=(?:em|mình|tôi|và|còn)\b)', sentence)
    return [p.strip().rstrip('.;!? ').lstrip('-+• ') for p in parts if p and p.strip()]


def _snap(text, sentence):
    # A verbatim fragment is kept as is: the workbooks copy the core phrase ("phòng học có wifi ổn định"),
    # gold_v2 copies the clause; widening a fragment to its clause cost 90 workbook test rows.
    text = text.strip().rstrip('.;!?, ')
    clauses = _clauses(sentence)
    if _fold(text) in _fold(sentence):
        return text
    words = set(re.findall(r'\w+', _fold(text)))
    best, score = text, 0.
    for clause in clauses:
        cw = set(re.findall(r'\w+', _fold(clause)))
        if words and cw:
            s = len(words & cw) / len(words | cw)
            if s > score:
                best, score = clause, s
    return best if score >= .6 else text


def first_json(text):
    """Cut a decoded prediction at the end of its first complete JSON object (= where <|im_end|> was emitted)."""
    start = text.find('{')
    if start < 0:
        return text
    depth, quoted, escape = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if quoted:
            escape = not escape and ch == '\\'
            if ch == '"' and not escape:
                quoted = False
            elif ch != '\\':
                escape = False
            continue
        if ch == '"':
            quoted = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text


def repair(raw, sentence):
    notes = []
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith('```'):
            text = re.sub(r'^```(?:json)?|```$', '', text).strip()
            notes.append('stripped_fence')
        first = first_json(text)
        if first != text:
            text = first
            notes.append('cut_after_first_json')  # model ran past its end token into a second turn
        try:
            doc = json.loads(text)
        except ValueError:
            return None, notes + ['invalid_json']
    else:
        doc = copy.deepcopy(raw)
    if not isinstance(doc, dict) or not isinstance(doc.get('constraints'), list):
        return None, notes + ['not_a_document']
    if doc.get('version', '2.0') != '2.0':
        doc['version'] = '2.0'
        notes.append('version')
    constraints, seen = [], set()
    for c in doc['constraints']:
        if not isinstance(c, dict):
            notes.append('dropped_non_object')
            continue
        c = {k: v for k, v in c.items() if v is not None and v != [] and v != {}}
        if c.get('level') == 'normal':
            del c['level']
        for key in ('prefer', 'avoid', 'scope'):
            if isinstance(c.get(key), dict):
                c[key] = _clean_filter(c[key])
        key = json.dumps(c, sort_keys=True, ensure_ascii=False)
        if key in seen:
            notes.append('duplicate')
            continue
        seen.add(key)
        constraints.append(c)
    if constraints != doc['constraints']:
        notes.append('constraints_normalised')
    doc['constraints'] = constraints
    unsupported = [u for u in doc.get('unsupported', []) or [] if isinstance(u, str) and u.strip()]
    snapped = [_snap(u, sentence) for u in unsupported]
    if snapped != unsupported:
        notes.append('unsupported_snapped')
    if snapped:
        doc['unsupported'] = snapped
    else:
        doc.pop('unsupported', None)
    if not _validator().is_valid(doc):
        return None, notes + ['schema_invalid']
    return doc, notes


if __name__ == '__main__':
    tests = [
        ('{"version":"2.0","constraints":[{"prefer":{"start_time":{"min":"8"}},"level":"must"}]}', 'Em chỉ học sau 8 giờ.'),
        ('{"constraints":[{"prefer":{"end_time":{"max":"4 giờ chiều"}},"level":"normal"}],'
         '"unsupported":["Em muốn học cùng lớp với bạn Nam."]}', 'Về trước 4 giờ chiều. Em muốn học cùng lớp với bạn Nam'),
        ('{"constraints":[{"prefer":{"review":{"phrase":"giảng viên dạy dễ hiểu","aspect":"x","sentiment":"positive"}}}]}', 'x'),
        ('{"constraints": [', 'x'),
        ('{"version":"2.0","constraints":[{"prefer":{"day":"thứ 2"}}]} assistant assistant {"version":"2.0"', 'x'),
    ]
    expected = [{'start_time': {'min': '08:00'}}, {'end_time': {'max': '16:00'}}, {'review': {'phrase': 'giảng viên dạy dễ hiểu'}}, None, {'day': 'thứ 2'}]
    for (raw, sentence), want in zip(tests, expected):
        doc, notes = repair(raw, sentence)
        got = doc['constraints'][0]['prefer'] if doc else None
        assert got == want, (got, want, notes)
        if doc and doc.get('unsupported'):
            assert doc['unsupported'] == ['Em muốn học cùng lớp với bạn Nam'], doc['unsupported']
    print('PASS postprocess')
