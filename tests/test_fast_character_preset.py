import unittest

from moss_trainer.core import apply_fast_character_preset, defaults


class FastCharacterPresetTest(unittest.TestCase):
    def test_preset_values(self):
        settings = defaults('kohaku')
        apply_fast_character_preset(settings)
        t = settings['training']
        self.assertEqual((t['network_algo'], t['network_dim'], t['network_alpha']), ('LoRA', 16, 16.0))
        self.assertEqual((t['learning_rate'], t['optimizer_type']), (0.0001, 'AdamW8bit'))
        self.assertEqual((t['lr_scheduler'], t['kohaku_lr_min_ratio']), ('cosine', 0.1))
        self.assertEqual((t['max_train_steps'], t['save_every_n_steps']), (6500, 250))
        self.assertEqual(settings['dataset']['resolution'], 768)
        m = settings['memory']
        self.assertEqual((m['kohaku_log_every'], m['kohaku_metrics_every']), (10, 10))
        self.assertEqual(m['blocks_to_swap'], 0)
        self.assertTrue(m['convrot_int8'] and m['convrot_int8_text_encoder'])
        self.assertFalse(m['compile'])
        s = settings['samples']
        self.assertTrue(s['enabled'])
        self.assertEqual((s['sample_every_n_steps'], s['width'], s['height']), (500, 768, 768))

    def test_fast_resolution_variant(self):
        settings = defaults('kohaku')
        apply_fast_character_preset(settings, fast_resolution=True)
        self.assertEqual(settings['dataset']['resolution'], 512)
        self.assertEqual(settings['samples']['width'], 512)
        self.assertEqual(settings['training']['max_train_steps'], 6500)

    def test_preset_keeps_paths_backend_and_defaults_unchanged(self):
        settings = defaults('kohaku')
        settings['model']['pretrained_model_name_or_path'] = 'model.safetensors'
        apply_fast_character_preset(settings)
        self.assertEqual(settings['model']['pretrained_model_name_or_path'], 'model.safetensors')
        self.assertEqual(settings['memory']['backend'], 'kohaku')
        fresh = defaults('kohaku')
        self.assertEqual(fresh['training']['max_train_steps'], 10000)
        self.assertEqual(fresh['memory']['blocks_to_swap'], 16)


if __name__ == '__main__':
    unittest.main()
