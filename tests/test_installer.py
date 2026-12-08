import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from moss_trainer.installer import FIZGIG_COMMIT, download, extract_source, install, resolve_base_python, run, install_attention, validate_attention_options


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get('MOSS_TEST_TMP'))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.data = self.root / 'data'
        self.data.mkdir()
        self.old = {'python': 'previous/python.exe', 'sd_scripts': 'previous/scripts'}
        (self.data / 'environment.json').write_text(json.dumps(self.old), encoding='utf-8')

    def test_optional_attention_defaults_install_nothing(self):
        with patch('moss_trainer.installer.run') as commands:
            install_attention('python', 'cu128', self.root, 'constraints')
        commands.assert_not_called()

    def test_optional_xformers_is_pinned_and_cannot_replace_torch(self):
        for profile, version in [('cu128', '0.0.32.post2'), ('cu124', '0.0.29.post3')]:
            with patch('moss_trainer.installer.run') as commands:
                install_attention('python', profile, self.root, 'constraints', xformers=True)
            pip, kernel = [call.args[0] for call in commands.call_args_list]
            self.assertIn('xformers==' + version, pip)
            self.assertIn('--no-deps', pip)
            self.assertIn('--only-binary=:all:', pip)
            self.assertIn('https://download.pytorch.org/whl/' + profile, pip)
            self.assertTrue(kernel[1].endswith('attention_check.py'))
            self.assertEqual(kernel[-1], 'xformers')

    def test_optional_flash_requires_local_wheel_and_gpu_validation(self):
        with self.assertRaises(ValueError):
            validate_attention_options('sd-scripts', flash_wheel='https://example.com/flash.whl')
        wheel = self.root / 'flash_attn-2.8.3-cp312-cp312-win_amd64.whl'
        wheel.touch()
        self.assertEqual(validate_attention_options('sd-scripts', flash_wheel=str(wheel)), str(wheel))
        with patch('moss_trainer.installer.run') as commands:
            install_attention('python', 'cu128', self.root, 'constraints', flash_wheel=str(wheel))
        self.assertIn('--no-deps', commands.call_args_list[0].args[0])
        self.assertEqual(commands.call_args_list[1].args[0][-1], 'flash')
        with self.assertRaises(ValueError):
            install(self.root / 'backend', self.data, backend='kohaku', profile='cu130', xformers=True)
        self.assertFalse((self.root / 'backend').exists())

    def test_optional_attention_kernel_failure_stops_installation(self):
        failure = subprocess.CalledProcessError(1, ['attention_check'])
        with patch('moss_trainer.installer.run', side_effect=[None, failure]) as commands:
            with self.assertRaises(subprocess.CalledProcessError):
                install_attention('python', 'cu128', self.root, 'constraints', True, 'flash.whl')
        self.assertEqual(commands.call_count, 2)

    def fake_download(self, url, target):
        if 'commits/main' in url:
            Path(target).write_text(json.dumps({'sha': 'a' * 40}), encoding='utf-8')
        else:
            with ZipFile(target, 'w') as bundle:
                bundle.writestr('sd-scripts-commit/moss_image_train_network.py', '# fixture')
                bundle.writestr('sd-scripts-commit/requirements.txt', '# fixture')

    def test_initial_creation_then_repair_uses_same_dedicated_venv(self):
        def fake_run(argv, cwd=None):
            if argv[1:3] == ['-m', 'venv']:
                venv = Path(argv[3])
                python = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
                python.parent.mkdir(parents=True)
                python.touch()
                (venv / 'pyvenv.cfg').write_text('include-system-site-packages = false')
        with patch('moss_trainer.installer.resolve_base_python', return_value=sys.executable), \
             patch('moss_trainer.installer.download', side_effect=self.fake_download) as downloads, \
             patch('moss_trainer.installer.run', side_effect=fake_run) as steps, \
             patch('moss_trainer.installer.probe', return_value={'gpu': 'fixture'}), \
             patch('moss_trainer.installer.probe_errors', return_value=[]), \
             patch('moss_trainer.installer.subprocess.run', return_value=subprocess.CompletedProcess([], 0)):
            one = install(self.root / 'backend', self.data)
            two = install(self.root / 'backend', self.data)
        self.assertEqual(one, two)
        self.assertEqual(downloads.call_count, 2)  # API + ZIP on the first run only
        self.assertEqual(json.loads((self.data / 'environment.json').read_text()), two)
        self.assertEqual(len(list((self.root / 'backend').glob('moss-env'))), 1)
        venv_commands = [call.args[0] for call in steps.call_args_list if 'venv' in call.args[0]]
        self.assertEqual(len(venv_commands), 1)
        self.assertFalse(any('--system-site-packages' in c for c in venv_commands))
        self.assertTrue(any('pytorch-optimizer==4.0.0' in call.args[0] for call in steps.call_args_list))

    def test_failure_preserves_previous_environment(self):
        with patch('moss_trainer.installer.resolve_base_python', return_value=sys.executable), \
             patch('moss_trainer.installer.download', side_effect=self.fake_download), \
             patch('moss_trainer.installer.run', side_effect=RuntimeError('pip failed')):
            with self.assertRaises(RuntimeError):
                install(self.root / 'backend', self.data)
        self.assertEqual(json.loads((self.data / 'environment.json').read_text()), self.old)
        record = next((self.root / 'backend').glob('*/installation.json'))
        self.assertEqual(json.loads(record.read_text())['status'], 'failed')

    def test_fizgig_setup_repair_and_failed_verification(self):
        root = self.root / 'backend'
        source = root / 'fizgig-env' / 'Fizgig'
        venv = source / 'venv'
        python = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        def fake_archive(url, target):
            self.assertTrue(url.endswith('/zip/' + FIZGIG_COMMIT))
            with ZipFile(target, 'w') as bundle:
                for name in ('requirements.txt', 'uv_install_deps.py', 'src/fizgig/families/cache.py', 'src/fizgig/families/train.py',
                             'LICENSE', 'NOTICE', 'LICENSES/GPL-3.0.txt', 'docs/THIRD_PARTY_NOTICES.md'):
                    bundle.writestr('Fizgig-pinned/' + name, name)

        def fake_run(argv, **kwargs):
            if argv[1:3] == ['-m', 'venv']:
                self.assertEqual(argv[3], venv)
                python.parent.mkdir(parents=True)
                python.touch()
                (venv / 'pyvenv.cfg').touch()

        with patch('moss_trainer.installer.resolve_base_python', return_value=sys.executable), \
             patch('moss_trainer.installer.download', side_effect=fake_archive) as downloads, \
             patch('moss_trainer.installer.run', side_effect=fake_run) as steps:
            registered = install(root, self.data, backend='fizgig', profile='cu134')
            self.assertEqual(registered, {**self.old, 'fizgig_python': str(python), 'fizgig_source': str(source)})
            self.assertEqual((source / 'NOTICE').read_text(), 'NOTICE')
            self.assertEqual(json.loads((self.data / 'setup_options.json').read_text())['backend'], 'fizgig')
            dependency_call = next(call for call in steps.call_args_list if source / 'uv_install_deps.py' in call.args[0])
            self.assertEqual(dependency_call.kwargs['extra_env'], {'VIRTUAL_ENV': str(venv), 'UV_PYTHON': str(python)})
            self.assertEqual(install(root, self.data, backend='fizgig', profile='cu134'), registered)
            self.assertEqual(downloads.call_count, 1)
            self.assertEqual(sum(call.args[0][1:3] == ['-m', 'venv'] for call in steps.call_args_list), 1)

            def fail_cli(argv, **kwargs):
                if argv[-1] == '--help':
                    raise subprocess.CalledProcessError(1, argv)

            steps.side_effect = fail_cli
            with self.assertRaises(subprocess.CalledProcessError):
                install(root, self.data, backend='fizgig', profile='cu134')
        self.assertEqual(json.loads((self.data / 'environment.json').read_text()), registered)
        self.assertEqual(json.loads((source.parent / 'installation.json').read_text())['status'], 'failed')

    def test_failed_cuda_probe_does_not_register_environment(self):
        with patch('moss_trainer.installer.resolve_base_python', return_value=sys.executable), \
             patch('moss_trainer.installer.download', side_effect=self.fake_download), \
             patch('moss_trainer.installer.run'), \
             patch('moss_trainer.installer.probe', return_value={}), \
             patch('moss_trainer.installer.probe_errors', return_value=['CUDA unavailable']):
            with self.assertRaises(ValueError):
                install(self.root / 'backend', self.data)
        self.assertEqual(json.loads((self.data / 'environment.json').read_text()), self.old)

    def test_unsafe_archive_path_is_rejected(self):
        archive = self.root / 'unsafe.zip'
        with ZipFile(archive, 'w') as bundle:
            bundle.writestr('root/../outside', 'bad')
        with self.assertRaises(ValueError):
            extract_source(archive, self.root / 'source')
        self.assertFalse((self.root / 'outside').exists())

    def test_unmanaged_environment_is_never_modified(self):
        folder = self.root / 'backend' / 'moss-env'
        folder.mkdir(parents=True)
        sentinel = folder / 'other-project.txt'
        sentinel.write_text('keep')
        with self.assertRaises(ValueError):
            install(self.root / 'backend', self.data)
        self.assertEqual(sentinel.read_text(), 'keep')
        self.assertFalse((folder / '.moss-studio.json').exists())

    def test_interrupted_download_preserves_completed_file(self):
        target = self.root / 'archive.zip'
        target.write_bytes(b'previous-complete-download')
        class Interrupted:
            count = 0
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, size):
                self.count += 1
                if self.count == 1:
                    return b'partial-download'
                raise OSError('connection interrupted')
        with patch('moss_trainer.installer.urllib.request.urlopen', return_value=Interrupted()):
            with self.assertRaises(OSError):
                download('https://example.com/fixture.zip', target)
        self.assertEqual(target.read_bytes(), b'previous-complete-download')

    def test_real_fresh_venv_excludes_global_packages(self):
        target = self.root / 'fresh venv'
        run([sys.executable, '-m', 'venv', '--without-pip', str(target)])
        cfg = (target / 'pyvenv.cfg').read_text()
        self.assertIn('include-system-site-packages = false', cfg)
        python = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        result = subprocess.run([str(python), '-c', 'import sys; print(sys.prefix != sys.base_prefix)'], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), 'True')

    def test_base_python_and_environment_sanitization(self):
        self.assertEqual(resolve_base_python(sys.executable), str(Path(sys.executable).resolve()))
        with patch.dict(os.environ, {'PYTHONPATH': 'other-packages', 'PIP_TARGET': 'outside'}), patch('moss_trainer.installer.subprocess.run') as child:
            run([sys.executable, '-c', 'pass'])
        environment = child.call_args.kwargs['env']
        self.assertNotIn('PYTHONPATH', environment)
        self.assertNotIn('PIP_TARGET', environment)


if __name__ == '__main__':
    unittest.main()
