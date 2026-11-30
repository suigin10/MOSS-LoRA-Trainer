import json
from pathlib import Path
import tempfile
import unittest

from moss_trainer.core import ProjectStore, caption_audit, validate


class ValidationRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = ProjectStore(self.root / 'projects')
        self.project = self.store.create('test')
        self.project['subsets'][0]['image_dir'] = str(self.root)

    def test_warmup_must_stay_below_total_steps(self):
        self.project['settings']['training'].update(
            lr_scheduler='cosine', lr_warmup_steps=20000, max_train_steps=10000)
        self.assertTrue(validate(self.project))
        self.project['settings']['training']['lr_warmup_steps'] = 10000
        self.assertTrue(validate(self.project))
        self.project['settings']['training']['lr_warmup_steps'] = 9999
        self.assertEqual(validate(self.project), [])

    def test_load_rejects_non_dict_memory_group_with_value_error(self):
        path = self.store.directory(self.project) / 'project.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['settings']['memory'] = None
        path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.store.load(path)

    def test_load_rejects_non_string_backend(self):
        path = self.store.directory(self.project) / 'project.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['settings']['memory']['backend'] = 123
        path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.store.load(path)

    def test_caption_fallback_stays_inside_dataset_folder(self):
        folder = self.root / 'aa_bb_cc_dd_ee'
        folder.mkdir()
        (folder / 'plain.png').write_bytes(b'x')
        (self.root / 'aa.txt').write_text('outside caption', encoding='utf-8')
        result = caption_audit(folder)
        self.assertEqual(result['matched'], [])
        self.assertEqual(len(result['missing']), 1)

    def test_caption_extension_must_be_a_single_suffix(self):
        for bad in ('.', '..txt', '.t*t', '.txt.bak'):
            self.project['settings']['dataset']['caption_extension'] = bad
            self.assertTrue(validate(self.project), bad)
        self.project['settings']['dataset']['caption_extension'] = '.caption'
        self.assertEqual(validate(self.project), [])

    def test_disabled_samples_do_not_block_validation(self):
        self.project['settings']['samples'].update(enabled=False, width=15, cfg=-1.0)
        self.assertEqual(validate(self.project), [])
        self.project['settings']['samples']['enabled'] = True
        self.assertTrue(validate(self.project))

    def test_resolution_and_sample_sizes_have_a_ceiling(self):
        self.project['settings']['dataset']['resolution'] = 8192
        self.assertTrue(validate(self.project))
        self.project['settings']['dataset']['resolution'] = 768
        self.project['settings']['samples'].update(enabled=True, width=8192)
        self.assertTrue(validate(self.project))

    def test_skip_blocks_default_and_bounds(self):
        self.assertEqual(self.project['settings']['memory']['gradient_checkpointing_skip_blocks'], 0)
        self.project['settings']['memory']['backend'] = 'sd-scripts'
        self.project['settings']['memory']['gradient_checkpointing_skip_blocks'] = 42
        self.assertEqual(validate(self.project), [])
        self.project['settings']['memory']['gradient_checkpointing_skip_blocks'] = 43
        self.assertTrue(any('skip' in e for e in validate(self.project)))

    def test_skip_blocks_reach_training_config(self):
        from moss_trainer.core import training_config
        self.project['settings']['memory']['gradient_checkpointing_skip_blocks'] = 7
        config = training_config(self.project, self.root / 'run')
        self.assertEqual(config['gradient_checkpointing_skip_blocks'], 7)

    def test_presets_reset_skip_blocks_to_safe_baseline(self):
        from moss_trainer.core import apply_character_lokr_preset, apply_preset
        self.project['settings']['memory']['gradient_checkpointing_skip_blocks'] = 10
        apply_preset(self.project['settings'], '12GB')
        self.assertEqual(self.project['settings']['memory']['gradient_checkpointing_skip_blocks'], 0)
        self.project['settings']['memory']['gradient_checkpointing_skip_blocks'] = 10
        apply_character_lokr_preset(self.project['settings'])
        self.assertEqual(self.project['settings']['memory']['gradient_checkpointing_skip_blocks'], 0)

if __name__ == '__main__':
    unittest.main()
