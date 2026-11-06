"""Posthoc sorting error analysis; primary frozen scores are preserved.

Added after baseline JSON-format/type errors were observed. This exploratory check
distinguishes numeric ordering from exact JSON output adherence. It is not used
for model selection or as a replacement for the predeclared strict task score.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from evaluation.gptoss_pair import paired


def numeric_order_correct(row, text):
    value=text.strip()
    fenced=re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```',value,re.S|re.I)
    if fenced:value=fenced.group(1).strip()
    try:items=json.loads(value)
    except ValueError:return False
    if not isinstance(items,list):return False
    values=[]
    for item in items:
        if type(item) is int:values.append(item)
        elif type(item) is str and re.fullmatch(r'-?\d+',item):values.append(int(item))
        else:return False
    return values==row['target']


def analyze(run):
    rows=json.loads((run/'prompts.json').read_text())
    raw={v:json.loads((run/(v+'-raw.json')).read_text()) for v in ('base','edited')}
    for values in raw.values():
        if [r['id'] for r in values]!=[r['id'] for r in rows]:raise ValueError('Unmatched response IDs')
    idx=[i for i,r in enumerate(rows) if r['kind']=='json']
    scores={v:[bool(raw[v][i]['complete']) and numeric_order_correct(rows[i],raw[v][i]['final']) for i in idx] for v in raw}
    return dict(timing='Posthoc: added after observing baseline serialization errors; not predeclared.',
        definition='Remove one enclosing Markdown JSON fence, parse the complete answer, and permit integer strings as integer values. Require the exact expected numeric sequence; no substring extraction or order correction.',
        purpose='Distinguish sorting content from output serialization; does not replace strict scores.',
        paired_numeric_ordering=paired(scores['base'],scores['edited']),
        per_prompt=[dict(id=rows[i]['id'],base=scores['base'][j],edited=scores['edited'][j]) for j,i in enumerate(idx)])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    original=(a.run/'report.json').read_bytes();report=json.loads(original)
    report['primary_report_sha256']=hashlib.sha256(original).hexdigest()
    report['posthoc_sorting_error_analysis']=analyze(a.run)
    a.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':main()
