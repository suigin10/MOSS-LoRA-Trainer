"""v0.4.2: Fizgig v9.9.8 pin + Adaptive LR, sd-scripts TE block swap."""
import tempfile
import unittest
from pathlib import Path

from moss_trainer.core import apply_preset, defaults, training_config, validate
from moss_trainer.fizgig_backend import commands, problems, training_preset
from moss_trainer.installer import FIZGIG_COMMIT, FIZGIG_VERSION


def fizgig_project():
    return {'settings': defaults('fizgig'), 'subsets': []}


class FizgigUpdateTests(unittest.TestCase):
    def test_pin_is_v998(self):
        self.assertEqual(FIZGIG_VERSION, 'v9.9.8')
        self.assertEqual(FIZGIG_COMMIT, 'c593a67daca1619e95f21cc8b81e821c8c8e4d76')

    def test_adaptive_lr_defaults_on_and_reaches_command(self):
        project = fizgig_project()
        settings = project['settings']
        self.assertTrue(settings['training']['fizgig_adaptive_lr'])
        self.assertEqual(settings['training']['fizgig_adaptive_lr_min'], 0.0001)
        self.assertEqual(settings['training']['fizgig_adaptive_lr_max'], 0.0002)
        with tempfile.TemporaryDirectory() as folder:
            env = {'source': folder, 'python': 'python'}
            argv = commands(env, Path(folder), settings)[-1][1]
        self.assertIn('--adaptive_lr', argv)
        self.assertIn('--adaptive_lr_min=0.0001', argv)
        self.assertIn('--adaptive_lr_max=0.0002', argv)
        self.assertFalse(problems(project))

    def test_adaptive_lr_off_and_bad_range(self):
        project = fizgig_project()
        settings = project['settings']
        settings['training']['fizgig_adaptive_lr'] = False
        with tempfile.TemporaryDirectory() as folder:
            env = {'source': folder, 'python': 'python'}
            argv = commands(env, Path(folder), settings)[-1][1]
        self.assertNotIn('--adaptive_lr', argv)
        settings['training']['fizgig_adaptive_lr'] = True
        settings['training']['fizgig_adaptive_lr_min'] = 0.001
        self.assertTrue(problems(project))

    def test_presets_carry_adaptive_lr(self):
        for standard in (False, True):
            updates = training_preset(standard=standard)
            self.assertTrue(updates['training']['fizgig_adaptive_lr'])
            self.assertEqual(updates['training']['fizgig_adaptive_lr_max'], 0.0002)


class TextEncoderBlockSwapTests(unittest.TestCase):
    def project(self):
        return {'settings': defaults('sd-scripts'), 'subsets': []}

    def test_default_off_bounds_and_export(self):
        project = self.project()
        memory = project['settings']['memory']
        self.assertEqual(memory['text_encoder_blocks_to_swap'], 0)
        memory['text_encoder_blocks_to_swap'] = 32
        self.assertFalse(any('TE block swap' in e for e in validate(project)))
        with tempfile.TemporaryDirectory() as folder:
            config = training_config(project, Path(folder))
        self.assertEqual(config['text_encoder_blocks_to_swap'], 32)
        memory['text_encoder_blocks_to_swap'] = 33
        self.assertTrue(any('TE block swap' in e for e in validate(project)))

    def test_vram_preset_resets_to_off(self):
        project = self.project()
        project['settings']['memory']['text_encoder_blocks_to_swap'] = 28
        apply_preset(project['settings'], '12GB')
        self.assertEqual(project['settings']['memory']['text_encoder_blocks_to_swap'], 0)


if __name__ == '__main__':
    unittest.main()
