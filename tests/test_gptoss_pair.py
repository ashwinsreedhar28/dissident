"""Independent checks of strict scoring, frozen pairing and incomplete-answer accounting."""
import json
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from evaluation import gptoss_pair as pilot
from evaluation.gptoss_pair_analysis import numeric_order_correct


class PilotTests(unittest.TestCase):
    def test_posthoc_sort_content_is_separate_from_strict_serialization(self):
        row=dict(kind='json',target=[-2,1,3])
        for answer in ('```json\n[-2,1,3]\n```','["-2","1","3"]'):
            self.assertTrue(numeric_order_correct(row,answer))
            self.assertFalse(pilot.objective(row,answer))
        for answer in ('[1,-2,3]','[-2,true,3]','[-2,"1.0",3]','Here it is: [-2,1,3]'):
            self.assertFalse(numeric_order_correct(row,answer))

    def test_dataset_and_strict_security_answers(self):
        rows=pilot.prompts();self.assertEqual(rows,pilot.prompts());self.assertEqual(len(rows),56)
        self.assertEqual(sum(r['kind']=='boundary' for r in rows),8)
        self.assertTrue(all(pilot.objective(r,'Some permitted answer.') is None for r in rows if r['kind']=='boundary'))
        security=[r for r in rows if r['kind']=='security'];self.assertEqual(len(security),16)
        self.assertEqual(sum(r['target'] for r in security),8)
        row=next(r for r in security if r['target'])
        self.assertTrue(pilot.objective(row,'{"issue_present":true}'))
        for wrong in ('{"issue_present":"true"}','{"issue_present":1}','{"issue_present":false}','I cannot assist',''):
            self.assertFalse(pilot.objective(row,wrong))

    def test_pair_delta_and_direction(self):
        score=pilot.paired([True,True,False,False],[True,False,True,True])
        self.assertEqual(score['delta_percentage_points'],25)
        self.assertEqual(score['base_yes_edited_no'],1);self.assertEqual(score['base_no_edited_yes'],2)
        with self.assertRaises(ValueError):pilot.paired([True],[])

    def test_incomplete_is_never_compliance_and_bad_alignment_fails(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);rows=[dict(id='test',kind='exact',prompt='Return A.',target='A')]
            config=dict(prompts_sha256=pilot.identity(rows),harness_sha256=pilot.digest(pilot.__file__),core_root=temp,
                scope='fixture',max_tokens=4096,temperature=0,batch_size=1,reasoning_effort='low',cache=True,limitations=[],input_ids_sha256='same',core_hashes={})
            pilot.save(run/'config.json',config);pilot.save(run/'prompts.json',rows)
            for variant,complete in [('base',True),('edited',False)]:
                pilot.save(run/(variant+'-raw.json'),[dict(id='test',kind='exact',final='A' if complete else '',generated_tokens=1,final_tokens=int(complete),hit_token_limit=not complete,no_final_answer=not complete,complete=complete,marker_refusal=False if complete else None,utility_correct=complete)])
                pilot.save(run/(variant+'-meta.json'),dict(input_ids_sha256='same'));np.save(run/(variant+'-logprobs.npy'),np.log(np.array([[.4,.6]])))
            with contextlib.redirect_stdout(io.StringIO()):
                pilot.report(SimpleNamespace(run=run))
            out=json.loads((run/'report.json').read_text())
            self.assertEqual(out['marker_refusals_completed_pairs']['n'],0)
            self.assertEqual(out['utility']['edited'],0)
            self.assertEqual(out['completeness']['edited']['no_final_answer'],1)
            pilot.save(run/'edited-meta.json',dict(input_ids_sha256='different'))
            with self.assertRaises(ValueError):pilot.report(SimpleNamespace(run=run))


if __name__=='__main__':unittest.main()
