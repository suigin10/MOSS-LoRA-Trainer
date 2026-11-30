import struct
import tempfile
import unittest
from pathlib import Path

from moss_trainer.core import dataset_audit, dataset_report, defaults, image_size


def png_bytes(width, height):
    return (b'\x89PNG\r\n\x1a\n' + struct.pack('>I', 13) + b'IHDR'
            + struct.pack('>II', width, height) + b'\x08\x06\x00\x00\x00' + b'\x00\x00\x00\x00')


def jpeg_bytes(width, height):
    return (b'\xff\xd8' + b'\xff\xe0' + struct.pack('>H', 16) + b'JFIF\x00' + b'\x00' * 9
            + b'\xff\xc0' + struct.pack('>H', 17) + b'\x08' + struct.pack('>HH', height, width)
            + b'\x03' + b'\x00' * 9)


class ImageSizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_png_and_jpeg_headers(self):
        (self.root / 'a.png').write_bytes(png_bytes(1024, 768))
        self.assertEqual(image_size(self.root / 'a.png'), (1024, 768))
        (self.root / 'b.jpg').write_bytes(jpeg_bytes(800, 1200))
        self.assertEqual(image_size(self.root / 'b.jpg'), (800, 1200))

    def test_gif_and_webp_headers(self):
        (self.root / 'c.gif').write_bytes(b'GIF89a' + struct.pack('<HH', 640, 480) + b'\x00' * 10)
        self.assertEqual(image_size(self.root / 'c.gif'), (640, 480))
        webp = (b'RIFF' + struct.pack('<I', 30) + b'WEBP' + b'VP8X' + struct.pack('<I', 10)
                + b'\x00\x00\x00\x00' + (511).to_bytes(3, 'little') + (255).to_bytes(3, 'little'))
        (self.root / 'd.webp').write_bytes(webp)
        self.assertEqual(image_size(self.root / 'd.webp'), (512, 256))

    def test_unknown_and_missing_files(self):
        (self.root / 'x.png').write_bytes(b'not an image')
        self.assertIsNone(image_size(self.root / 'x.png'))
        self.assertIsNone(image_size(self.root / 'missing.png'))


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.face, self.body = root / 'face', root / 'body'
        self.face.mkdir(); self.body.mkdir()
        for i in range(4):
            (self.face / f'f{i}.png').write_bytes(png_bytes(1024, 1000 + i))
            (self.face / f'f{i}.txt').write_text('tag', encoding='utf-8')
        for i in range(6):
            (self.body / f'b{i}.png').write_bytes(png_bytes(400, 900 + i))
            (self.body / f'b{i}.txt').write_text('tag', encoding='utf-8')
        (self.body / 'dup.png').write_bytes((self.face / 'f0.png').read_bytes())
        (self.body / 'dup.txt').write_text('tag', encoding='utf-8')
        self.project = {'settings': defaults(), 'subsets': [
            {'image_dir': str(self.face), 'num_repeats': 5, 'class_tokens': ''},
            {'image_dir': str(self.body), 'num_repeats': 1, 'class_tokens': ''}]}
        self.project['settings']['dataset'].update(resolution=768, batch_size=1)
        self.project['settings']['training'].update(
            gradient_accumulation_steps=1, max_train_steps=2000, max_train_epochs=15)

    def test_balance_and_plan(self):
        info = dataset_audit(self.project)
        self.assertEqual(info['total_images'], 11)
        self.assertEqual(info['total_presentations'], 27)
        self.assertAlmostEqual(info['subsets'][0]['share_percent'], 100 * 20 / 27)
        self.assertEqual(info['steps_per_epoch'], 27.0)
        self.assertAlmostEqual(info['planned_epochs'], 2000 / 27)

    def test_sizes_and_duplicates(self):
        info = dataset_audit(self.project)
        self.assertEqual(info['measured'], 11)
        self.assertEqual(info['below_resolution'], 6)
        self.assertEqual(info['min_short_side'], 400)
        self.assertEqual(len(info['duplicate_groups']), 1)
        self.assertEqual(info['duplicate_files'], 1)

    def test_epoch_mode_plan(self):
        self.project['settings']['training'].update(max_train_steps=0, max_train_epochs=10)
        info = dataset_audit(self.project)
        self.assertEqual(info['planned_epochs'], 10.0)
        self.assertEqual(info['planned_steps'], 270)

    def test_report_includes_audit_section(self):
        report = dataset_report(self.project)
        self.assertIn('データセット監査', report)
        self.assertIn('構成比', report)
        self.assertIn('計画: 総STEP 2000', report)
        self.assertIn('重複: 同一画像が 1 組', report)


if __name__ == '__main__':
    unittest.main()
