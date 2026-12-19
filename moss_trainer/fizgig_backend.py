"""Map the Trainer project to Fizgig's MOSS-Image v9.9.8 CLI."""
import json
from pathlib import Path
import re

from .i18n import tr


# Only show the fields that affect a Fizgig run.
VISIBLE = {
    'model': 'pretrained_model_name_or_path text_encoder vae tokenizer_cache_dir',
    'dataset': 'resolution batch_size enable_bucket bucket_no_upscale caption_extension caption_dropout_rate',
    'training': ('output_name network_algo lokr_factor network_dim network_alpha learning_rate optimizer_type '
                 'weight_decay lr_scheduler lr_scheduler_num_cycles lr_scheduler_power lr_warmup_steps '
                 'max_train_epochs gradient_accumulation_steps max_grad_norm save_every_n_epochs save_state '
                 'keep_latest_state_only save_state_on_train_end seed resume fizgig_ema '
                 'fizgig_adaptive_lr fizgig_adaptive_lr_min fizgig_adaptive_lr_max'),
    'memory': 'backend blocks_to_swap fizgig_precision fizgig_compile fizgig_checkpointing',
    'flow': 'fizgig_lownoise fizgig_sft fizgig_face_boost fizgig_masked fizgig_background',
    'samples': ('enabled sample_every_n_epochs sample_at_first width height infer_steps cfg sample_seed '
                'negative_prompt prompts fizgig_preview_checkpoint'),
}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.avif'}
SCRIPTS = ('src/fizgig/families/cache.py', 'src/fizgig/families/train.py')


def training_preset(*, standard=False):
    from .core import defaults

    settings = defaults('fizgig')
    keys = {
        'dataset': ('resolution', 'batch_size'),
        'training': ('network_algo', 'network_dim', 'network_alpha', 'learning_rate', 'optimizer_type',
                     'weight_decay', 'lr_scheduler',
                     'lr_warmup_steps', 'max_train_steps', 'max_train_epochs', 'save_every_n_steps',
                     'save_every_n_epochs', 'gradient_accumulation_steps', 'max_grad_norm', 'seed', 'fizgig_ema',
                     'fizgig_adaptive_lr', 'fizgig_adaptive_lr_min', 'fizgig_adaptive_lr_max',
                     'resume', 'network_weights'),
        'memory': ('fizgig_precision', 'blocks_to_swap', 'fizgig_compile', 'fizgig_checkpointing'),
        'flow': ('fizgig_lownoise', 'fizgig_sft', 'fizgig_face_boost'),
    }
    updates = {group: {key: settings[group][key] for key in names} for group, names in keys.items()}
    if standard:
        updates['dataset']['resolution'] = 1024
        updates['training'].update(network_dim=32, network_alpha=32.0)
        updates['flow']['fizgig_face_boost'] = True
    return updates


def resume_metadata(folder):
    folder = Path(folder)
    if not all((folder / name).is_file() for name in ('lora.safetensors', 'optimizer.pt', 'training_state.json')):
        raise ValueError(tr('Fizgig: 完了したMOSS-Imageのstateフォルダを指定してください。'))
    meta = json.loads((folder / 'training_state.json').read_text(encoding='utf-8'))
    if (not isinstance(meta, dict) or meta.get('architecture') != 'mossimage'
            or type(meta.get('epoch')) is not int or meta['epoch'] < 1):
        raise ValueError(tr('Fizgig: 完了したMOSS-Imageのstateフォルダを指定してください。'))
    return meta


def problems(project, files=False):
    from .core import caption_audit

    s = project['settings']
    t, d, m, f, sample = (s[key] for key in ('training', 'dataset', 'memory', 'flow', 'samples'))
    errors = []

    def require(condition, message, **values):
        if not condition:
            errors.append(tr(message, **values))

    require(t['network_algo'] in ('LoRA', 'LoKr'), 'Fizgig: 学習方式はLoRAまたはLoKrを選んでください。')
    require(t['network_algo'] != 'LoKr' or t['lokr_factor'] > 0, 'Fizgig: LoKr factorは正の整数を指定してください。')
    require(not t['network_weights'], 'Fizgig: 初期LoRA重みを解除してください。再開にはFizgigのstateを指定します。')
    require(t['max_train_epochs'] > 0, 'Fizgig: 学習エポック数を1以上にしてください。')
    require(0 <= t['fizgig_ema'] < 1, 'EMA decayは0以上1未満にしてください。')
    if t['fizgig_adaptive_lr']:
        require(0 < t['fizgig_adaptive_lr_min'] <= t['fizgig_adaptive_lr_max'],
                'Fizgig: Adaptive LRは 0 < 下限 ≦ 上限 にしてください。')
    require(-1 <= m['blocks_to_swap'] <= 40, 'Fizgig: Block swapは-1（自動）または0〜40を指定してください。')
    share = f['fizgig_lownoise'].strip()
    if share:
        parts = share.split(':')
        valid = len(parts) in (1, 3, 4, 5) and all(re.fullmatch(r'[0-9]{1,4}', part) for part in parts)
        if valid:
            numbers = list(map(int, parts))
            valid = 0 <= numbers[0] <= 100
            if len(parts) >= 3:
                valid = valid and numbers[1] > 0 and 0 <= numbers[2] <= 100
            if len(parts) >= 4:
                valid = valid and numbers[3] >= numbers[1]
            if len(parts) == 5:
                valid = valid and numbers[4] > 0
        require(valid, 'Fizgig: Clean-end shareは0〜100の値、または有効なエポック指定を入力してください。')
    require(f['fizgig_background'] == '1' or (f['fizgig_masked'] and d['batch_size'] == 1),
            'Fizgig: 背景の削減にはマスク学習とバッチサイズ1が必要です。')
    require(not f['fizgig_face_boost'] or d['resolution'] >= 896,
            'Fizgig: 顔ブーストには基準解像度896以上が必要です。')
    if sample['enabled']:
        require(sample['sample_every_n_epochs'] > 0,
                'Fizgig: サンプルのエポック間隔を1以上にしてください。')
        require(not any(' --' in line for line in sample['prompts'].splitlines()),
                'Fizgig: サンプルの行内オプションを外して共通パラメーターを使用してください。')
        preview = sample['fizgig_preview_checkpoint']
        if files and preview:
            require(Path(preview).is_absolute() and Path(preview).is_file(),
                    'Fizgig: プレビュー用モデルを絶対パスで指定してください。')
    if files and t['resume']:
        try:
            meta = resume_metadata(t['resume'])
            require(t['max_train_epochs'] > meta['epoch'],
                    'Fizgig: 総エポック数を保存済みの {p0} より大きくしてください。', p0=meta['epoch'])
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    if files:
        for sub in project['subsets']:
            folder = Path(sub['image_dir'])
            if not sub['image_dir'] or not folder.is_dir():
                continue
            audit = caption_audit(folder, d['caption_extension'], fizgig=True)
            require(bool(audit['images']), 'Fizgig: 学習に使える画像がありません: {p0}', p0=folder)
            require(not audit['read_errors'], 'Fizgig: キャプションを読み取れません: {p0}', p0=folder)
            missing = audit['missing'] or audit['empty']
            require(not missing or bool(sub['class_tokens'].strip()),
                    'Fizgig: キャプションがない画像にはclass tokensを指定してください: {p0}', p0=folder)
    return errors


def dataset_config(project, run_dir):
    from .core import dump_toml

    d = project['settings']['dataset']
    general = dict(resolution=[d['resolution']] * 2, batch_size=d['batch_size'],
                   caption_extension=d['caption_extension'], enable_bucket=d['enable_bucket'],
                   bucket_no_upscale=d['bucket_no_upscale'])
    config = '[general]\n' + dump_toml(general)
    for index, sub in enumerate(project['subsets'], 1):
        options = dict(image_directory=sub['image_dir'], num_repeats=sub['num_repeats'],
                       cache_directory=str(Path(run_dir).resolve() / 'cache' / str(index)),
                       item_prefix=f'{index}/', default_caption=sub['class_tokens'].strip())
        config += '\n[[datasets]]\n' + dump_toml(options)
    return config


def sample_prompts(settings):
    lines = (line.strip() for line in settings['samples']['prompts'].splitlines())
    return ''.join(line + '\n' for line in lines if line and not line.startswith('#'))


def commands(env, run_dir, settings):
    s = settings
    t, m, f, sample, model = (s[key] for key in ('training', 'memory', 'flow', 'samples', 'model'))
    folder = Path(run_dir).resolve()
    source = Path(env['source']).resolve()
    cache, train = ([env['python'], '-E', '-u', str(source / script), '--family', 'moss_image',
                     '--dataset_config', str(folder / 'dataset.toml')] for script in SCRIPTS)
    latents = cache + ['--stage', 'latents', '--model', model['vae']]
    text = cache + ['--stage', 'text', '--model', model['text_encoder']]
    options = dict(dit=model['pretrained_model_name_or_path'], output_dir=folder / 'output',
                   output_name=t['output_name'], network_type=t['network_algo'].lower(),
                   optimizer_type=t['optimizer_type'].lower(), precision=m['fizgig_precision'],
                   compile_blocks=m['fizgig_compile'], gradient_checkpointing=m['fizgig_checkpointing'],
                   ema_decay=t['fizgig_ema'], caption_dropout=s['dataset']['caption_dropout_rate'],
                   vae=model['vae'], text_encoder=model['text_encoder'])
    for key in ('network_dim', 'network_alpha', 'learning_rate', 'lr_scheduler', 'lr_warmup_steps',
                'lr_scheduler_num_cycles', 'lr_scheduler_power', 'max_train_epochs', 'max_grad_norm',
                'gradient_accumulation_steps', 'save_every_n_epochs', 'seed'):
        options[key] = t[key]
    options['blocks_to_swap'] = m['blocks_to_swap']
    # Fizgig clamps zero to one; the epoch count retains every state in this run.
    options['keep_last_n_states'] = 1 if t['keep_latest_state_only'] else t['max_train_epochs']
    if t['network_algo'] == 'LoKr':
        options['lokr_factor'] = t['lokr_factor']
    if t['resume']:
        options['resume'] = t['resume']
    if t['weight_decay'].strip():
        options['optimizer_args'] = f'weight_decay={float(t["weight_decay"])}'
    if f['fizgig_lownoise'].strip():
        train += ['--family_option', 'lownoise_pct=' + f['fizgig_lownoise'].strip()]
    if f['fizgig_sft']:
        train += ['--family_option', 'lora_sft=1']
    if f['fizgig_face_boost']:
        # Match Fizgig v9.9.8's Standard launch settings.
        options.update(face_weight=9, face_area='head', face_cycle='3:1', face_until='12:600')
    if f['fizgig_masked']:
        train += ['--masked_training']
        options['background_kept'] = f['fizgig_background']
    for key in ('save_state', 'save_state_on_train_end'):
        if t[key]:
            train.append('--' + key)
    if t['fizgig_adaptive_lr']:
        train.append('--adaptive_lr')
        options['adaptive_lr_min'] = t['fizgig_adaptive_lr_min']
        options['adaptive_lr_max'] = t['fizgig_adaptive_lr_max']
    if sample['enabled']:
        options.update(sample_prompts=folder / 'sample_prompts.txt', sample_width=sample['width'],
                       sample_height=sample['height'], sample_steps=sample['infer_steps'],
                       sample_cfg_scale=sample['cfg'], sample_seed=sample['sample_seed'],
                       sample_negative=sample['negative_prompt'],
                       sample_every_n_epochs=sample['sample_every_n_epochs'])
        if sample['sample_at_first']:
            train.append('--sample_at_first')
        if sample['fizgig_preview_checkpoint']:
            options['preview_checkpoint'] = sample['fizgig_preview_checkpoint']
    train.extend(f'--{key}={value}' for key, value in options.items())
    return [('Latent cache', latents), ('Text cache', text), ('Training', train)]


def command(env, run_dir):
    return [env['python'], '-E', '-u', str(Path(__file__).with_name('fizgig_run.py')),
            str(Path(run_dir).resolve() / 'fizgig_commands.json')]