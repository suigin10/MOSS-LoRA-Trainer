"""Backend routing. Old environments and projects default to sd-scripts."""
from pathlib import Path

ENGINE_NAMES = {'sd-scripts': 'sd-scripts', 'kohaku': 'Kohaku', 'fizgig': 'Fizgig'}


def backend(settings):
    return settings.get('memory', {}).get('backend', 'sd-scripts')


def selected_environment(env, settings):
    if backend(settings) == 'fizgig':
        return {**env, 'backend': 'fizgig', 'python': env.get('fizgig_python', ''),
                'source': env.get('fizgig_source', '')}
    if backend(settings) == 'kohaku':
        return {**env, 'backend': 'kohaku',
                'python': env.get('kohaku_python', env.get('python', '') if env.get('backend') == 'kohaku' else ''),
                'source': env.get('kohaku_source', env.get('source', '') if env.get('backend') == 'kohaku' else '')}
    return {**env, 'backend': 'sd-scripts', 'python': env.get('python', ''), 'sd_scripts': env.get('sd_scripts', '')}


def source_dir(env):
    if env.get('backend') == 'fizgig':
        return env.get('source', env.get('fizgig_source', ''))
    return env.get('source', env.get('kohaku_source', '')) if env.get('backend') == 'kohaku' else env.get('sd_scripts', '')


def environment_valid(env):
    source = Path(source_dir(env))
    if env.get('backend') == 'fizgig':
        from .fizgig_backend import SCRIPTS
        scripts = SCRIPTS
    elif env.get('backend') == 'kohaku':
        scripts = ('scripts/train/moss.py',)
    else:
        scripts = ('moss_image_train_network.py',)
    return (bool(env.get('python')) and Path(env['python']).is_absolute()
            and Path(env['python']).is_file() and source.is_absolute()
            and all((source / script).is_file() for script in scripts))
