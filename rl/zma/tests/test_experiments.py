import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

RL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RL))
from zma.runtime import Experiment, centered_group, load_config


class ExperimentTests(unittest.TestCase):
    def run_fixture(self, name, modify=None):
        directory = RL / 'zma' / {'direction_progress': 'exp01_direction_progress', 'step_position': 'exp02_step_position'}[name]
        config = load_config(directory / 'config.json')
        records = [json.loads(line) for line in (RL / 'zma/tests/fixtures' / (name + '.jsonl')).read_text().splitlines()]
        if modify:
            modify(config, records)
        with tempfile.TemporaryDirectory() as out:
            experiment = Experiment(config, out, offline=True)
            stats = experiment.score_records(records, {r['id']: r['problem'] for r in records}, 'test')
        return records[0]['samples'], stats

    def test_direction_partial(self):
        samples, stats = self.run_fixture('direction_progress')
        self.assertAlmostEqual(samples[0]['zma_reward'], .375)
        self.assertEqual(samples[1]['zma_reward'], 1)
        self.assertEqual(stats['zma_failed'], 0)
        self.assertAlmostEqual(sum(centered_group(samples)), 0)

    def test_step_partial(self):
        samples, stats = self.run_fixture('step_position')
        self.assertAlmostEqual(samples[0]['zma_reward'], .5 * 2 / 3)
        self.assertEqual(samples[1]['zma_reward'], 1)

    def test_invalid_semantic_partition_masks_group(self):
        def change(config, records):
            records[0]['samples'][0]['zma_fixture']['steps'][0]['text'] = 'Invented step'
        samples, stats = self.run_fixture('step_position', change)
        self.assertEqual(stats['zma_failed'], 1)
        self.assertEqual(centered_group(samples), [None, None])

    def test_unknown_masks_group(self):
        samples, stats = self.run_fixture('direction_progress',
            lambda c, rs: rs[0]['samples'][0].pop('zma_fixture'))
        self.assertEqual(stats['zma_failed'], 1)
        self.assertEqual(centered_group(samples), [None, None])

    def test_truncated_zero(self):
        samples, _ = self.run_fixture('step_position',
            lambda c, rs: rs[0]['samples'][0].update(finish_reason='length'))
        self.assertEqual(samples[0]['zma_reward'], 0)

    def test_gate_changes_correct_invalid(self):
        def change(config, records):
            config['mode'] = 'direction_gate'
            s = records[0]['samples']
            s[1]['zma_fixture'] = {**s[0]['zma_fixture'], 'direction': 'invalid'}
        samples, _ = self.run_fixture('direction_progress', change)
        self.assertEqual(samples[1]['zma_reward'], 0)

    def test_shuffle_preserves_multiset_and_correct(self):
        def change(config, records):
            config['shuffle'] = True
            other = copy.deepcopy(records[0]['samples'][0])
            other['sample_idx'] = 2
            other['zma_fixture']['progress_level'] = 1
            records[0]['samples'].append(other)
        samples, stats = self.run_fixture('direction_progress', change)
        self.assertEqual(stats['zma_shuffleable_groups'], 1)
        self.assertEqual(samples[1]['zma_reward'], 1)
        self.assertEqual(sorted(s['zma_reward'] for s in (samples[0], samples[2])), [.125, .375])

    def test_config_drift_refused(self):
        config = load_config(RL / 'zma/exp01_direction_progress/config.json')
        with tempfile.TemporaryDirectory() as out:
            Experiment(config, out, offline=True)
            config['beta'] = .2
            with self.assertRaises(ValueError):
                Experiment(config, out, offline=True)
