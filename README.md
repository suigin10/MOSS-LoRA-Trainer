# MOSS LoRA Trainer with Kohaku

**MOSS-ImageのLoRAを作成する、Windows向け学習GUI。**
Kohaku・sd-scripts・Fizgigの導入から、データセット設定、学習、再開、LoRAの書き出しまで、同じ画面で操作できます。

[GitHubの配布ページ](https://github.com/suigin10/MOSS-LoRA-Trainer/releases/latest) · [設定ガイド](docs/STABLE_SETTINGS.md) · [English](docs/QUICK_START.en.md)

<img src="docs/images/amber-ui.png" alt="琥珀色UIの学習設定画面" width="800">

## はじめる

**必要なもの：** Windows、Python 3.12（64bit）、CUDA / bf16対応のNVIDIA GPU、モデルと教師画像。
Kohakuには対応するNVIDIAドライバとVisual Studio Build ToolsのC++ワークロードも必要です。
モデルの入手先と12GB向け設定は[設定ガイド](docs/STABLE_SETTINGS.md)を参照してください。

1. [最新版の配布ZIP](https://github.com/suigin10/MOSS-LoRA-Trainer/releases/latest)を展開し、`Start MOSS LoRA Trainer.bat` を起動します。
2. 右上の「かんたん導入」で学習エンジンと専用環境を作成します。
3. 「01 モデル」でモデル、「02 データセット」で教師画像を指定します。
4. 学習設定を確認し、「学習前チェック」→「学習を開始」を押します。

GUIはPython標準のtkinterで動作します。学習用パッケージとTritonは専用環境へ導入します。学習エンジンとモデル本体はZIPに含みません。

### Fizgigを導入する

「かんたん導入」で `fizgig` を選び、「導入・確認・修復を開始」を押します。Fizgig v9.9.8とWindows NVIDIA向けの依存ライブラリを `fizgig-env` に導入します。学習にはCUDA 13.4対応のNVIDIAドライバが必要です。導入後、「新規 / コピー」で学習エンジンに `fizgig` を選んでプロジェクトを作成します。既存プロジェクトでは「04 VRAM・速度」の学習エンジンで切り替えられます。導入済みの専用環境はそのまま使えます。別の場所にある環境は「実行環境」でFizgig用Pythonとソースを指定します。

「01 モデル」でDiT・Qwen3.5-9B・VAEを設定し、「02 データセット」で画像フォルダを追加します。学習方式はLoRA・LoKr、学習期間と保存間隔はエポック単位です。「▶ 学習を開始」でLatentキャッシュ、テキストキャッシュ、学習の順に実行します。「ログ」で進捗を確認でき、LoRAとstateは実行フォルダ内の `output` に保存されます。再開するときは「03 学習」の再開stateにFizgigのstateフォルダを指定します。

新規Fizgigプロジェクトの学習初期値は、Fizgig v9.9.8のMOSS-Image Fastに合わせています。512×512相当（約0.25 MP）、Rank／Alpha 16、Muon、Adaptive LR（1e-4〜2e-4）、70エポック、毎エポック保存、EMA 0.98です。精度とブロックスワップは自動で、サンプル生成は初期状態ではOFFです。保存済みのプロジェクトは保存時の学習設定を読み込みます。

Fizgigを選ぶと「04 VRAM・速度」の **Fizgig Fast**（0.25 MP・Rank 16）と **Fizgig Standard**（1 MP・Rank 32・顔ブーストON）で設定を切り替えられます。顔ブーストは「05 Flow 詳細」で個別に切り替えられます。

MOSS-Image SFTでAttentionのみを学習する設定、Clean-end share、マスク学習、背景の削減は「05 Flow 詳細」にあります。サンプルの生成設定と任意のプレビュー用DiTは「06 サンプル」にあります。

## 主な機能

- **学習エンジン** 新規プロジェクトはKohaku、sd-scripts、Fizgigから選べます。
- **プロジェクト管理：** 設定の保存・コピー・読み込みに対応。起動時は最後のプロジェクトを復元し、見つからなければデフォルトで新規作成します。
- **学習と追加学習：** キャッシュ準備、stateからの再開、ログ・進捗・VRAM表示、サンプル生成に対応します。
- **学習方式：** Kohakuとsd-scriptsはLoRA・LoKr・LoHa、FizgigはLoRA・LoKrに対応します。cosine・再スタート付きcosine・polynomialなどのSchedulerに対応します。
- **LoRA出力：** KohakuはComfyUI形式・LyCORIS形式で保存。GUIの表示言語は日本語／英語を切り替えられます。

## v0.4.2の更新内容（2026-12-19）

- Fizgigの固定版をv9.9.8へ更新し、新規FizgigプロジェクトとFast / Standardプリセットの初期値をAdaptive LR（1e-4〜2e-4）に合わせました。「03 学習」でON/OFFと下限・上限を変更できます。
- sd-scriptsにTEブロックのCPUストリーミング（0〜32）を追加し、テキスト出力キャッシュ時のVRAMを減らせるようにしました。再導入で反映されます。[リリースノート](docs/releases/v0.4.2.md)

## v0.4.1の更新内容（2026-12-09）

- Fizgig FastとFizgig Standardのボタンを追加しました。Standardでは顔ブーストを有効にし、Fastに切り替えると解除します。[リリースノート](docs/releases/v0.4.1.md)

## v0.4.0の更新内容（2026-12-08）

- Fizgig v9.9.3を学習エンジンとして統合しました。モデルとデータセットの設定、キャッシュ作成、学習、進捗確認を既存の画面で操作できます。
- 新規Fizgigプロジェクトは公式MOSS-Image Fastに沿った初期値で始まります。詳しくは[設定ガイド](docs/STABLE_SETTINGS.md#fizgig-moss-image-fast)と[リリースノート](docs/releases/v0.4.0.md)を参照してください。

## v0.3.0の更新内容（2026-12-08）

- 「04 VRAM」に「キャラ高速 (12GB)」プリセットを追加。単体キャラ・60〜90枚前後のデータセット向けに、Kohakuの実績値（768px・LoRA 16/16・AdamW8bit・LR 1e-4・cosine・shift 3）を土台に、上限を10000→6500 STEP（確立済みLoRAのピーク約6000、4500でも近接）・250 STEP保存とし、サンプルは500 STEPごとに768pxで生成します。ログ／メトリクス間隔は10にし、Block swapは0にします（ConvRot INT8時は1024pxでも約9GBとされ、768pxではswap転送が不要な見込み。sd-scriptsでVRAMが不足する場合は16へ戻してください）。
- 「キャラ高速 512 (12GB)」も追加。学習解像度を512pxにし、1 STEPあたりの画像トークンを約44%にして同じ6500 STEPを短時間で回す案です。512pxと768pxの品質差は実機未検証のため、既定は768px側です。
- 新規プロジェクトの初期値そのものは変更していません。時短候補の評価と実測待ち項目は速度設定ガイドにまとめました。

## v0.2.9の更新内容（2026-11-30）

- 読み込めないプロジェクトがあってもアプリが起動するようにしました。壊れたプロジェクトは名前と理由を表示して一覧から除外します。

## v0.2.8の更新内容（2026-11-30）

- 「画像・キャプションの確認」にデータセット監査を追加。構成比・概算epoch・解像度統計・同一画像の重複を表示します。
- sd-scripts用に部分gradient checkpointing（後方ブロックの再計算省略、0〜42）を追加。ConvRot INT8で空いたVRAMを速度に換えられます。
- Warmupと総STEP数の関係、キャプション参照、プロジェクト読込などの検証まわりを修正しました。詳細は変更履歴を参照してください。

## v0.2.7の更新内容（2026-11-04）

- 新規Kohakuでは250 STEPごとの再開用stateを全保持し、500 STEPごとに30ステップでサンプルを生成します。サンプルプロンプトは学習対象に合わせて変更してください。
- Cosine完走済みstateから追加のCosine区間を設定できます。保存時のLRが0の場合は、延長開始LRを指定します。
- 学習解像度の既定は768pxです。アニメ調のデータなら、速度を優先して512pxも試せます。

## v0.2.6の更新内容（2026-11-01）

[配布ZIPとSHA-256](https://github.com/suigin10/MOSS-LoRA-Trainer/releases/tag/v0.2.6)を公開しています。更新時はアプリを閉じ、`data/`・`backend/`・モデル・データセットを保持してアプリ本体を置き換えてください。

- 新規Kohakuのベース計算を **fp8_compute** に変更。sm89以降（RTX 40 / 50シリーズなど）向けです。非対応GPUでは「04 VRAM」のベース計算を`auto`に変更してください。`FP8_DGRAD`は内部で`16bit`に固定します。
- 新規Kohakuの基準値は **768px・LoRA 16/16・AdamW8bit・LR 1e-4・cosine・warmup 0・下限10%・shift 3・10000STEP・250STEP保存**。12GB VRAMでは768推奨です。
- 「04 VRAM」にカーネル調整・再調整STEP数・ログ／メトリクス間隔を追加。新規初期値は **table・3・1・1**。メモリ構成に`speed`を追加し、既定は`ckpt-resident`、torch.compileはOFFを維持します。
- 既存プロジェクト・再開state・sd-scriptsの設定は保持します。更新によって既存プロジェクトがFP8へ自動変更されることはありません。

速度と生成品質はGPU・画像・キャプションによって変わります。v0.2.6の基準値による長時間GPU学習・生成品質比較は未検証です。詳細は[速度設定ガイド](docs/KOHAKU_SPEED_SETTINGS.md)を参照してください。

## キャラクターLoKrの実機確認・生成物の配布

RTX 4070 12GBで、KohakuのキャラクターLoKr（Rank / Alpha 32 / 32・attn-mlp・4000STEP）の学習完走を利用者の実機で確認しました。この学習条件は参考例です。

**学習した生成物の配布には、小さいLyCORIS版（`*-lycoris.safetensors`）を推奨します。** 今回の確認例ではLyCORIS版が約18MB、ComfyUI版が約2.2GBでした。ComfyUI版はQKVの互換性変換で大きくなる場合があり、容量差は学習内容を削ったことによるものではありません。

現在のComfyUIはLoKrとMOSSの分離QKVに対応しています。配布時は使用した学習ベースモデル・通常版／EMA版・動作確認した生成環境を記載してください。

## ガイド

| 知りたいこと | ドキュメント |
| --- | --- |
| モデルの入手先・初期値・12GB向け設定 | [設定ガイド](docs/STABLE_SETTINGS.md) |
| キャプション・プロジェクト・学習・再開・出力先 | [利用ガイド](docs/USER_GUIDE.ja.md) |
| Installation and training in English | [English quick start](docs/QUICK_START.en.md) |
| 不具合報告・開発・実機検証の記録 | [開発・検証](CONTRIBUTING.md) |
| 更新内容 | [変更履歴](CHANGELOG.md) |

## 更新する

アプリを終了してから、新しいZIPのファイルを上書きしてください。**`data/`・`backend/`・モデルは保持してください。** 保存済みの学習設定は維持されます。
旧ランチャー `start.bat`・`install.bat`・`Start MOSS Studio.bat` は削除でき、現在の起動ファイルは `Start MOSS LoRA Trainer.bat` です。

## ライセンス・クレジット

GUIのソースと同梱通知音は[MIT License](LICENSE)です。学習エンジンとモデルには各配布元のライセンスが適用されます。
Kohakuは名称条件付きのKohakuMoss License 1.0で、主要表示名にKohakuを含めています。詳細は[第三者ライセンス](THIRD_PARTY_NOTICES.md)と[ライセンス本文](licenses/)を参照してください。

- [KohakuMossTrainer](https://github.com/KohakuBlueleaf/KohakuMossTrainer)：Kohaku学習バックエンド
- [sd-scripts](https://github.com/kohya-ss/sd-scripts/blob/main/docs/moss_image_train_network.md)：学習バックエンド・設定の参考
- [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image)：対象モデル
- [Anima Standalone Trainer](https://github.com/gazingstars123/Anima-Standalone-Trainer)：GUI・プロジェクト管理の参考

本プロジェクトは独立したGUIであり、上記プロジェクトの公式製品ではありません。

### Kohakuの除外・包含パターン

GUIの除外・包含パターンはKohakuでも使用できます。1行につき1つの正規表現を入力し、モジュール名に完全一致した場合に適用します。例：`layers[.]22[.].*`でブロック22を除外します。包含は除外の例外として優先され、選択した学習対象（attn / attn-mlp / ffn-down）の範囲を広げません。学習対象が変わるため、パターンを変更するときは新規学習してください。
