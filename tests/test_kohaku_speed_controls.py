import os
from pathlib import Path
import runpy
import tempfile
import unittest

from moss_trainer.core import ProjectStore, defaults, training_config, validate
from moss_trainer.kohaku_backend import write_configs
from moss_trainer.gui import App


class SpeedControlsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get('MOSS_TEST_TMP'))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = ProjectStore(self.root / 'projects')
        self.p = self.store.create('speed settings')
        images = self.root / 'images'
        images.mkdir()
        (images / 'one.png').write_bytes(b'fixture')
        self.p['subsets'] = [{'image_dir': str(images), 'num_repeats': 1, 'class_tokens': 'a character'}]

    def test_gui_save_reload_and_written_config(self):
        app = App(self.root / 'ui')
        self.addCleanup(app.destroy)
        app.load_project(self.p)
        self.assertEqual(app.variables['memory', 'kohaku_base_precision'].get(), 'fp8_compute')
        self.assertEqual(app.variables['memory', 'kohaku_tune'].get(), 'table')
        self.assertEqual(app.variables['memory', 'kohaku_retune_steps'].get(), '3')
        self.assertIn('speed', app.field_widgets['memory', 'kohaku_memory_profile']['values'])
        for key, value in {'kohaku_memory_profile': 'speed', 'kohaku_log_every': '10',
                           'kohaku_metrics_every': '20'}.items():
            app.variables['memory', key].set(value)
        app.variables['memory', 'compile'].set(True)
        project = app.collect()
        self.store.save(project)
        restored = self.store.load(self.store.directory(project) / 'project.json')
        self.assertEqual(restored['settings'], project['settings'])
        self.assertEqual(validate(restored), [])
        (self.root / 'run').mkdir()
        write_configs(restored, {'python': 'python', 'kohaku_source': 'source'}, self.root / 'run')
        config = runpy.run_path(str(self.root / 'run/kohaku_train.py'))
        self.assertEqual((config['TUNE'], config['RETUNE_STEPS']), ('table', 3))
        self.assertEqual((config['LOG_EVERY'], config['METRICS_EVERY']), (10, 20))
        self.assertEqual((config['MEMORY_PROFILE'], config['COMPILE']), ('speed', 'block'))
        self.assertEqual((config['BASE_PRECISION'], config['FP8_DGRAD']), ('fp8_compute', '16bit'))
        self.assertEqual((config['TARGET_AREA'], config['STEPS'], config['SAVE_EVERY']), (768**2, 10000, 250))
        self.assertEqual((config['PRESET'], config['DIM'], config['ALPHA']), ('attn-mlp', 16, 16.))
        self.assertEqual(config['TIMESTEP_KWARGS'], {'mu': 0., 's': 1., 'shift': 3.})
        app.variables['memory', 'kohaku_tune'].set('off')
        self.assertEqual(str(app.field_widgets['memory', 'kohaku_retune_steps']['state']), 'disabled')
        app.variables['memory', 'backend'].set('sd-scripts')
        self.assertEqual(str(app.field_widgets['memory', 'kohaku_tune']['state']), 'disabled')

    def test_old_projects_preserve_previous_fixed_behavior(self):
        for key in ('kohaku_tune', 'kohaku_retune_steps', 'kohaku_log_every', 'kohaku_metrics_every'):
            self.p['settings']['memory'].pop(key)
        self.p['settings']['dataset']['resolution'] = 512
        self.p['settings']['memory'].pop('kohaku_base_precision')
        self.store.save(self.p)
        restored = self.store.load(self.store.directory(self.p) / 'project.json')
        self.assertEqual(restored['settings']['dataset']['resolution'], 512)
        memory = restored['settings']['memory']
        self.assertEqual((memory['kohaku_tune'], memory['kohaku_retune_steps']), ('off', 0))
        self.assertEqual((memory['kohaku_log_every'], memory['kohaku_metrics_every']), (1, 1))
        self.assertEqual(memory['kohaku_base_precision'], 'auto')

    def test_invalid_intervals_are_rejected(self):
        for key, value in (('kohaku_log_every', 0), ('kohaku_metrics_every', -1),
                           ('kohaku_retune_steps', -1), ('kohaku_retune_steps', 1.5)):
            with self.subTest(key=key, value=value):
                self.p['settings'] = defaults()
                self.p['settings']['memory'][key] = value
                self.assertTrue(validate(self.p))

    def test_sd_scripts_does_not_receive_kohaku_controls(self):
        self.p['settings'] = defaults('sd-scripts')
        config = training_config(self.p, self.root)
        self.assertFalse([key for key in config if key.startswith('kohaku_')])


if __name__ == '__main__':
    unittest.main()
