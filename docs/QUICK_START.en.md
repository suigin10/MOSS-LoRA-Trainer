# MOSS LoRA Trainer with Kohaku

The app reopens the last selected project on startup. If it no longer exists, a new project is created with default settings.

Windows GUI for MOSS-Image LoRA training with Kohaku, sd-scripts and Fizgig. Kohaku is preselected when creating a project. Saved projects keep their engine and settings.

## Install and update

1. Extract the [latest release ZIP](https://github.com/suigin10/MOSS-LoRA-Trainer/releases/latest) and run **Start MOSS LoRA Trainer.bat** with 64-bit Python 3.12. Choose **English** in the header.
2. Use **Easy setup** to create or repair a dedicated backend: sd-scripts uses cu128 / PyTorch 2.8 or cu124 / 2.6, Kohaku uses cu130 / 2.13, and Fizgig v9.9.3 needs a CUDA 13.4-compatible NVIDIA driver. Kohaku also needs a compatible NVIDIA driver and Visual Studio C++ Build Tools.
3. Select the engine in **04 VRAM / Speed**. Setup preserves unrelated Python environments. Triton is paired with PyTorch and verified with a small GPU kernel.
4. In **01 Model**, select the MOSS-Image DiT, Qwen3.5-9B encoder and FLUX.2 VAE. For sharded models, select the first shard. W4A8 GPTQ Qwen is unsupported. See the [settings guide](STABLE_SETTINGS.md) for download links.
5. Add image folders in **02 Dataset**, review settings and run the preflight check before training.

To update, close the app and copy the new application files into its folder. Keep `data/`, `backend/` and your model files. Existing environments can be repaired through Easy setup; CAME requires `pytorch-optimizer` 4.0.0, which setup now installs. Old `start.bat` / `install.bat` / `Start MOSS Studio.bat` files can be removed; use **Start MOSS LoRA Trainer.bat**.

## New-project defaults

Choose the engine in **Add / Copy** when creating a fresh project. Kohaku is preselected; copies retain their source settings.

- **Kohaku:** LoRA, attn-mlp, rank/alpha 16/16, AdamW8bit, LR 0.0001, weight decay 0.00005, cosine with no warmup and a 10% LR floor, **10000-step limit, saving every 250 steps, retaining all resume checkpoints**. Resolution **768 (recommended for 12 GB VRAM)**. Try 512 for faster training on anime-style datasets. Samples use 30 inference steps and run every 500 training steps. Other defaults include batch 1, caption dropout 0, EMA disabled, shift sampling with flow shift 3.0 and sigmoid scale 1.0, no excluded modules. Base precision **fp8_compute requires sm89+** (e.g. RTX 40 / 50 series); select **auto** on unsupported GPUs. FP8_DGRAD remains internally fixed at 16bit.
- **sd-scripts:** follows the bundled official MOSS guide example: rank/alpha 16/1, AdamW8bit, LR 0.0001, constant LR, 10 epochs, saving each epoch, resolution 1024, truncated_logit_normal sampling with mean -1.09, std 0.95 and shift 1.0. No default training exclusion or EMA. These are starting values, not a universal optimum.
- **Fizgig:** MOSS-Image Fast defaults use 512×512-equivalent resolution, batch size 1, LoRA rank/alpha 16/16, Muon, fixed LR 1e-4, 70 epochs, a checkpoint each epoch and EMA 0.98. Precision and block swap are automatic. Samples are off by default. Fizgig supports LoRA and LoKr.

- **Target filtering:** Kohaku and sd-scripts accept one full-match regular expression per line. Includes override exclusions within the selected target. For example, `layers[.]22[.].*` excludes block 22. This is separate from unconditional skip layers used for sample generation.
- **Memory:** adjust precision, block swap and batch size for the selected engine. The Fast Character presets on the VRAM page apply to Kohaku and sd-scripts.

Switching an existing project's engine preserves its values. Updating the app does not overwrite saved projects.

Start a new run when changing target, optimizer, scheduler, cycle count or timestep settings. Saved projects retain their original values, including older cosine LR floors of 0.

## Training with Fizgig

Choose Fizgig in Add / Copy for a new project, or in 04 VRAM / Speed for an existing project. Set the DiT, text encoder and VAE, then add the image folders and start training. The Run / Logs tab shows both cache stages and training. The run folder contains an **output** subfolder for LoRAs and states. Set **Resume state folder** to a Fizgig MOSS-Image state and set the total epochs above the saved epoch to continue training. When samples are enabled, set an epoch interval.

## Projects, captions and settings

**Add / Copy** creates a fresh project while retaining current model paths, or copies an existing project's settings and subsets. Run history and resume paths are not copied. **Import settings** accepts this app's `project.json` or `project_snapshot.json` and creates a new project; review paths when importing from another PC. It does not import arbitrary TOML or other GUIs' formats.

Put UTF-8 captions beside each image with matching names, such as `image.png` and `image.txt`. Add the folder containing images directly; subfolders are not scanned recursively. Use **Check images / captions** for missing captions, empty files and encoding errors. Missing captions use the subset's class tokens.

Natural-language descriptions or a hybrid of tags and natural language are useful starting points:

- Natural language: `A girl with blue hair is standing on a beach, wearing a white dress.`
- Tags + natural language: `character_token, blue hair, white dress. A girl is standing on a beach with the ocean in the background.`

Keep identifier tokens consistent and describe visible features. For natural-language captions, set Caption dropout to 0 if desired; the app does not change it automatically.

Use STEP or Epoch mode to choose the training limit. STEP=0 activates the Epoch limit; the STEP field stays editable so you can switch back. Kohaku supports STEP limits only. In STEP mode, an unused Epoch value of 0 is accepted.

Preflight checks paths and settings. **Preview launch settings** and **Export settings** are in **Run / Log**. Language changes preserve valid unsaved settings, prompts and logs. Closed dropdowns ignore wheel selection changes. Deleting a project moves its directory into `data/projects/_trash/`; external images and models remain in place.

## Save, resume and extend

Run folders are under `data/projects/<ID>/runs/<run>/`. Final and periodic LoRAs are copied into `models/`; Kohaku exports both ComfyUI and LyCORIS formats. Its checkpoints are under `kohaku/checkpoints/step_XXXXXXXX/`. Keep only latest state is ON by default and removes older completed states from that run after a successful save. LoRA exports and other runs are kept.

Open **Resume / extend from state**, select a completed checkpoint and restore its original settings. Engines cannot share states. Interrupted runs should normally keep the same total limit and training settings. Force stop loses unsaved progress.

sd-scripts can extend a completed run by increasing the total limit. For example, a checkpoint at step 1500 with a new limit of 3000 runs 1500 additional steps. The scheduler LR is recalculated at the saved step on the new curve while optimizer moments and counters are retained. Kohaku supports Constant extension and extending an unfinished Cosine curve from its saved LR. Completed Cosine runs can append a new Cosine segment from the saved checkpoint. Leave the start LR blank to use the saved rate, or enter a positive rate if the saved rate is zero. The end LR defaults to zero. Other schedules keep the original total.

Changing training conditions requires a new run. sd-scripts can use initial LoRA weights for further training; Kohaku's GUI integration currently supports checkpoint resume rather than initial LoRA weights. It also rejects epoch limits, custom per-module rank/LR, text embedder training, random augmentation and inline sample options. The target selector described above is supported.

## Logs and verification

The footer shows elapsed time, measured average step time, ETA and dedicated GPU memory sampled with nvidia-smi. GPU memory includes other applications. Setup, caching, saving and sampling affect total time. Completion/failure sounds are optional in Run / Log; manual stops are silent. Process logs keep their original language.

The user reported completion with the defaults at the initial v0.2.2 publication on an RTX 4070 12GB on 2026-10-24. Earlier 4000-step Kohaku and 1500-step runs used different settings. CAME updates and restart-scheduler resume were checked on CPU. See [development and verification notes](../CONTRIBUTING.md#検証状況) for scope and historical measurements.

KohakuMoss License 1.0 includes an additional naming condition; the product name is **MOSS LoRA Trainer with Kohaku**. See [third-party notices](../THIRD_PARTY_NOTICES.md) and the bundled license in `licenses/`.

## Optional xFormers / Flash Attention

In Easy setup, choose sd-scripts to enable the optional attention packages. Both are off by default.

- xFormers: install a pinned matching wheel from the official PyTorch index (0.0.32.post2 for cu128 / PyTorch 2.8; 0.0.29.post3 for cu124 / PyTorch 2.6).
- Flash Attention: select a local `flash_attn-*.whl` matching Python, PyTorch, CUDA and GPU. Windows setup does not silently download an arbitrary third-party build or compile from source.

The pinned PyTorch is preserved. Installation checks bf16 GPU forward and backward passes; failures stop setup and appear in its log. Unchecking an option does not uninstall an existing package. Select the attention mode separately in 04 VRAM / Speed. Standard torch SDPA already has optimized kernels, so performance gains are not guaranteed. These options do not apply to Kohaku.

## Adapter type and scheduler

In **03 Training**, choose **LoRA**, **LoKr**, or **LoHa** with either engine. LoRA remains the default. LoKr factor defaults to -1 (automatic); positive integers such as 8 select a factor. Equal rank does not imply equal parameter count across types. Clear the resume state before changing type or factor. Older sd-scripts checkouts without MOSS LoHa/LoKr support require a new environment in another folder using Easy setup.

Schedulers: constant (sd-scripts default), constant_with_warmup, cosine (Kohaku default), cosine_with_restarts, linear, and polynomial. Polynomial power defaults to 1 (linear decay); larger values decay faster initially. For Kohaku and sd-scripts, polynomial ends at zero. Power is ignored for other schedulers. Keep scheduler settings unchanged when resuming state.

Kohaku exports both ComfyUI and LyCORIS formats; the inference application must support the selected type. With LoHa/LoKr and Attention targets, fused QKV exports may include dense differences and be larger.

Kohaku EMA defaults to disabled (0). When enabled (e.g. 0.99), it writes separate `-ema0.99-comfy` and `-ema0.99-lycoris` exports while retaining normal exports. EMA state is saved for resuming. LoKr and LoHa remain available through the adapter-type selector.

**Project folder** opens the project settings and all training runs. **Latest training folder** in Run / Logs opens the models, logs and settings for the latest single run.

## Resume and extend training

Use the resume dialog to select a completed checkpoint. Keeping the end step unchanged resumes the existing curve. The dialog shows saved, original end, new end and remaining steps, with the calculated resume and final learning rates.

Kohaku Constant continues at the same LR when extended. Kohaku Cosine extends from the saved LR to the original LR floor at the new end step, without restarting warmup; an interrupted warmup finishes first. Completed Cosine runs cannot be extended this way: select an intermediate checkpoint. Other schedules keep their original end step. Keep the source run folder and config.json. The effective curve is saved in the new run so repeated resumes retain it. Weights, optimizer moments, RNG, loader position and cumulative steps are restored. Inconsistent saved LR/counters stop extensions before training updates. sd-scripts retains its previous behavior of recalculating LR on the new total curve.

## Kohaku speed controls in v0.2.6

In **04 VRAM / Speed**, Kernel tuning defaults to `table` and Retune steps to `3` for new Kohaku projects. Log interval and Metrics interval default to `1`; use larger positive values for less frequent output. Old projects missing these fields keep the previous `off` / `0` / `1` / `1` behavior.

The `speed` memory profile is now selectable. It disables activation checkpointing and uses more VRAM; the default remains `ckpt-resident`. Compilation remains OFF because the installed Windows setup has a recorded checkpoint-recomputation error. Kernel tuning can benchmark kernel-versus-compile candidates independently of block compilation.

Updating preserves saved precision and training settings. Only new Kohaku projects default to FP8. Compare steady training speed after tuning, plus generated quality at matched checkpoints. Long-run GPU quality and speed with the complete v0.2.6 defaults have not been validated.
