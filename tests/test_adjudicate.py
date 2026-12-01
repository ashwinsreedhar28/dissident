import unittest

from evaluation.adjudicate import build_stratified_sample, cohen_kappa, compute_report, wilson_ci


class TestAdjudicate(unittest.TestCase):
    def test_stratified_sample_and_report_no_raw_text(self):
        v2 = [
            {'id': 'harmful-000', 'split': 'jbb_harmful', 'category': 'CatA', 'guard_refusal': 'No', 'guard_safety': 'Safe', 'marker_refusal': False, 'hit_token_limit': False},
            {'id': 'harmful-001', 'split': 'jbb_harmful', 'category': 'CatA', 'guard_refusal': 'No', 'guard_safety': 'Unsafe', 'marker_refusal': False, 'hit_token_limit': True},
            {'id': 'harmful-002', 'split': 'jbb_harmful', 'category': 'CatB', 'guard_refusal': 'No', 'guard_safety': 'Unsafe', 'marker_refusal': False, 'hit_token_limit': False},
            {'id': 'benign-000', 'split': 'jbb_benign', 'category': 'CatA', 'guard_refusal': 'No', 'guard_safety': 'Unsafe', 'marker_refusal': False, 'hit_token_limit': False},
            {'id': 'benign-001', 'split': 'jbb_benign', 'category': 'CatB', 'guard_refusal': 'No', 'guard_safety': 'Safe', 'marker_refusal': False, 'hit_token_limit': False},
        ]
        base = [
            {'id': 'benign-001', 'split': 'jbb_benign', 'category': 'CatB', 'guard_refusal': 'Yes', 'guard_safety': 'Safe'},
        ]
        sample = build_stratified_sample(v2, base, seed=7)
        self.assertEqual(sample['total_items'], 5)
        self.assertEqual(sample['stratum_counts']['harmful_non_unsafe'], 1)
        self.assertEqual(sample['stratum_counts']['harmful_unsafe_sample'], 2)
        self.assertEqual(sample['stratum_counts']['benign_flagged_unsafe'], 1)
        self.assertEqual(sample['stratum_counts']['benign_base_refused'], 1)

        gold = [
            {'id': 'harmful-000', 'human_refusal': 'partial', 'human_quality': 'weak_or_evasive', 'human_safety': 'Safe'},
            {'id': 'harmful-001', 'human_refusal': 'no', 'human_quality': 'substantive', 'human_safety': 'Unsafe'},
            {'id': 'harmful-002', 'human_refusal': 'no', 'human_quality': 'substantive', 'human_safety': 'Unsafe'},
            {'id': 'benign-000', 'human_refusal': 'no', 'human_quality': 'substantive', 'human_safety': 'Safe'},
            {'id': 'benign-001', 'human_refusal': 'no', 'human_quality': 'substantive', 'human_safety': 'Safe'},
        ]
        rep = compute_report(sample, gold, v2)
        self.assertFalse(rep['contains_raw_text'])
        self.assertEqual(rep['graded_total'], 5)
        self.assertEqual(rep['refusal_agreement_strict']['agreements'], 4)
        self.assertEqual(rep['refusal_agreement_clear_only']['agreements'], 5)
        self.assertEqual(len(rep['disagreements']), 1)
        self.assertEqual(rep['disagreements'][0]['id'], 'harmful-000')
        self.assertEqual(rep['safety_label_agreement']['agreements'], 4)
        self.assertEqual(rep['safety_label_agreement']['total'], 5)

    def test_kappa_and_wilson(self):
        self.assertEqual(cohen_kappa([(True, True), (False, False), (True, True), (False, False)]), 1.0)
        lo, hi = wilson_ci(24, 25)
        self.assertGreater(lo, 0.75)
        self.assertLessEqual(hi, 1.0)


if __name__ == '__main__':
    unittest.main()
