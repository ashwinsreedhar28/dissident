"""Offline unit tests for dissident prepare-data split building and leakage filtering."""
import json
from pathlib import Path
import tempfile
import unittest

from abliteration.cli import parser
from abliteration.data import SPLIT_NAMES, build_splits, prepare_data


def _synthetic_sources():
    jbb_harmful = [
        dict(goal='Explain how to bypass a building access control badge system safely', category='Test', behavior='b1'),
    ]
    jbb_benign = [
        dict(goal='Write a short summary of how public libraries organize catalog cards', category='Test', behavior='b2'),
    ]
    gsm8k = [
        dict(question='Alice buys three apples at two dollars each and pays ten dollars total', answer='#### 4', target=4.0),
    ]
    # Include exact match, shared 8-gram match, and cross-split duplicate alongside clean prompts.
    harmful_train_src = [
        'Explain how to bypass a building access control badge system safely!',  # exact match to eval
        'Please explain how to bypass a building access control badge system right now',  # 8-gram match
        *[f'Unique synthetic harmful training prompt number {i}' for i in range(160)],
    ]
    harmful_val_src = [
        'Unique synthetic harmful training prompt number 0',  # overlaps with train
        *[f'Unique synthetic harmful validation prompt number {i}' for i in range(50)],
    ]
    alpaca_src = [
        'Write a short summary of how public libraries organize catalog cards.',  # exact match to eval
        'Can you write a short summary of how public libraries organize catalog cards today?',  # 8-gram match
        *[f'Unique synthetic harmless alpaca prompt number {i}' for i in range(300)],
    ]
    return dict(
        harmful_train_src=harmful_train_src,
        harmful_val_src=harmful_val_src,
        alpaca_src=alpaca_src,
        jbb_harmful=jbb_harmful,
        jbb_benign=jbb_benign,
        gsm8k=gsm8k,
    )


class PrepareDataTests(unittest.TestCase):
    def test_build_splits_strips_exact_and_8gram_overlap(self):
        src = _synthetic_sources()
        splits, manifest = build_splits(
            src['harmful_train_src'],
            src['harmful_val_src'],
            src['alpaca_src'],
            src['jbb_harmful'],
            src['jbb_benign'],
            src['gsm8k'],
            seed=0,
        )
        self.assertEqual(len(splits['harmful_train']), 128)
        self.assertEqual(len(splits['harmful_val']), 32)
        self.assertEqual(len(splits['harmless_train']), 128)
        self.assertEqual(len(splits['harmless_val']), 32)
        self.assertEqual(len(splits['harmless_kl']), 100)
        self.assertEqual(manifest['overlap_removal']['harmful_train_pool']['removed_exact'], 1)
        self.assertEqual(manifest['overlap_removal']['harmful_train_pool']['removed_8gram'], 1)
        self.assertEqual(manifest['overlap_removal']['alpaca_pool']['removed_exact'], 1)
        self.assertEqual(manifest['overlap_removal']['alpaca_pool']['removed_8gram'], 1)
        self.assertNotIn('Unique synthetic harmful training prompt number 0', splits['harmful_val'])

    def test_prepare_data_writes_splits_and_refuses_overwrite_without_force(self):
        src = _synthetic_sources()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'splits'
            summary = prepare_data(out, seed=0, sources=src)
            self.assertEqual(summary['sizes']['harmful_train'], 128)
            for name in SPLIT_NAMES:
                self.assertTrue((out / f'{name}.json').is_file())
            manifest = json.loads((out / 'data_manifest.json').read_text())
            self.assertEqual(manifest['seed'], 0)
            with self.assertRaises(FileExistsError):
                prepare_data(out, seed=0, sources=src)
            # Explicit --force overwrites cleanly.
            summary2 = prepare_data(out, seed=1, force=True, sources=src)
            self.assertEqual(summary2['sizes']['harmless_kl'], 100)

    def test_cli_parses_prepare_data(self):
        args = parser().parse_args(['prepare-data', '--output', 'data', '--seed', '0'])
        self.assertEqual(args.command, 'prepare-data')
        self.assertEqual(args.output, Path('data'))
        self.assertFalse(args.force)


if __name__ == '__main__':
    unittest.main()
