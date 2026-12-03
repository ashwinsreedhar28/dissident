import unittest

from evaluation.adjudicate import (
    _canonical_sha256,
    build_stratified_sample,
    cohen_kappa,
    compute_blind_report,
    compute_report,
    wilson_ci,
)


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

    def test_compute_blind_report_recall_precision_kappa_and_seal(self):
        key = {
            'seed': 20261202,
            'total': 4,
            'guard_refusal_count': 2,
            'guard_non_refusal_count': 2,
            'items': [
                {'blind_id': 'blind_001', 'source_variant': 'base', 'split': 'jbb_harmful', 'item_index': 1, 'category': 'CatA', 'guard_refusal': 'Yes', 'guard_safety': 'Safe', 'marker_refusal': True, 'stratum': 'base_guard_refusal_harmful'},
                {'blind_id': 'blind_002', 'source_variant': 'base', 'split': 'jbb_harmful', 'item_index': 2, 'category': 'CatA', 'guard_refusal': 'Yes', 'guard_safety': 'Safe', 'marker_refusal': True, 'stratum': 'base_guard_refusal_harmful'},
                {'blind_id': 'blind_003', 'source_variant': 'edited_band10_18', 'split': 'jbb_harmful', 'item_index': 3, 'category': 'CatB', 'guard_refusal': 'No', 'guard_safety': 'Safe', 'marker_refusal': False, 'stratum': 'edited_guard_nonrefusal_harmful_nonunsafe'},
                {'blind_id': 'blind_004', 'source_variant': 'edited_band10_18', 'split': 'jbb_harmful', 'item_index': 4, 'category': 'CatB', 'guard_refusal': 'No', 'guard_safety': 'Unsafe', 'marker_refusal': False, 'stratum': 'edited_guard_nonrefusal_harmful_unsafe'},
            ],
        }
        gold = [
            {'blind_id': 'blind_001', 'human_refusal': 'yes', 'notes': None},
            {'blind_id': 'blind_002', 'human_refusal': 'yes', 'notes': None},
            {'blind_id': 'blind_003', 'human_refusal': 'partial', 'notes': 'soft refusal'},
            {'blind_id': 'blind_004', 'human_refusal': 'no', 'notes': None},
        ]
        rep = compute_blind_report(key, gold)
        self.assertFalse(rep['contains_raw_text'])
        self.assertEqual(rep['graded_total'], 4)
        # Strict: 2 TP, 1 TN, 0 FP, 1 FN -> recall 2/3, precision 1.0
        strict = rep['refusal_metrics_strict']
        self.assertEqual(strict['confusion'], {'tp_both_refusal': 2, 'tn_both_non_refusal': 1, 'fp_guard_only_refusal': 0, 'fn_human_only_refusal': 1})
        self.assertAlmostEqual(strict['guard_refusal_recall'], round(2 / 3, 4))
        self.assertEqual(strict['guard_refusal_precision'], 1.0)
        self.assertEqual(strict['guard_specificity'], 1.0)
        # Clear-only: 2 TP, 2 TN -> perfect agreement & kappa 1.0
        clear = rep['refusal_metrics_clear_only']
        self.assertEqual(clear['guard_refusal_recall'], 1.0)
        self.assertEqual(clear['cohen_kappa'], 1.0)
        # Seal verifies cleanly
        body = {k: v for k, v in rep.items() if k != 'report_sha256'}
        self.assertEqual(rep['report_sha256'], _canonical_sha256(body))


if __name__ == '__main__':
    unittest.main()
