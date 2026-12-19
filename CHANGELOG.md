# 変更履歴

## 0.4.2 — 2026-12-19

- Fizgigの固定版をv9.9.3からv9.9.8へ更新。v9.9.8のMOSS-Image Fast / Standardに合わせて、新規Fizgigプロジェクトと両プリセットでAdaptive LR（下限1e-4〜上限2e-4）を初期値にしました。「03 学習」にFizgig用Adaptive LRのON/OFFと下限・上限を追加しています。導入済みのFizgig環境は版が異なるため、「かんたん導入」では新しい導入先を選んでください。
- sd-scriptsに「Qwen: TEブロックのCPUストリーミング数」を追加。Qwen3.5-9Bの32層の一部をCPUから読み込み、テキスト出力キャッシュ時のVRAMを減らせます（0で無効、32で最小。sd-scripts最新版の機能を使うため、導入済み環境では再導入で反映されます）。
- あわせて、sd-scripts最新版でCheckpointing省略（gradient_checkpointing_skip_blocks）がMOSS-Imageでも実際に効くようになりました。設定項目は従来どおりです。


## 0.4.1 — 2026-12-09

- 「04 VRAM・速度」にFizgig FastとFizgig Standardを追加。Fastは512×512相当・Rank 16、Standardは1024×1024相当・Rank 32と顔ブーストを適用します。
- 「05 Flow 詳細」にFizgigの顔ブーストを追加。基準解像度896以上で、学習序盤に検出した顔と髪の損失を重く扱います。

## 0.4.0 — 2026-12-08

- 同じ画面でMOSS-Image LoRA・LoKrを設定・実行できる学習エンジンとしてFizgig v9.9.3を追加。かんたん導入は専用のCUDA 13.4環境を登録します。
- 新規Fizgigプロジェクトは公式MOSS-Image Fastの学習設定を採用。512×512相当、Rank／Alpha 16、Muon、固定LR 1e-4、70エポック、EMA 0.98を初期値にしました。
- キャッシュと学習のログ、エポック単位の出力とFizgig stateからの再開、サンプル生成、Fizgig固有の設定を追加しました。保存済みプロジェクトは保存した設定で開きます。

## 0.3.0 — 2026-12-08

- 「04 VRAM」に「キャラ高速 (12GB)」プリセットを追加（core: apply_fast_character_preset）。Kohaku実績値（768px・LoRA 16/16・attn-mlp・AdamW8bit・LR 1e-4・Weight decay 5e-5・cosine・warmup 0・下限10%・shift 3・fp8_compute・ckpt-resident・ConvRot INT8）を土台に、上限10000→6500 STEP、250 STEP保存、サンプル500 STEPごと768px、ログ／メトリクス間隔10、Block swap 0（sd-scripts向け。INT8時のVRAM見積に基づく。要実機確認）。
- 「キャラ高速 512 (12GB)」を追加。解像度512pxで1 STEPの画像トークン約44%。ステップ計画は同じ。品質差は未検証。
- プリセットはモデルパス・サブセット・学習エンジン・サンプルプロンプトを変更しない。再開指定と初期LoRA重みは解除する。
- 新規プロジェクトの初期値は変更なし。速度設定ガイドに時短手段の評価表（導入済み／実測待ち候補）を追加。


## 0.2.9 — 2026-11-30

- 起動時に読み込めないプロジェクトがあるとアプリ全体が起動できなかった問題を修正。壊れたプロジェクトは名前と理由を警告で表示して一覧から除外し、正常なプロジェクトで起動する。プロジェクトの作成・保存・削除も壊れたプロジェクトに引きずられない。単体読み込み（load）の厳密な検証は従来どおり。

## 0.2.8 — 2026-11-30

- Warmupが総STEP数以上だと検証で弾くようにした（constant以外）。従来はcosine等でWarmupが全体を覆い、意図した学習率曲線にならないまま起動できた。
- キャプションのフォールバック参照がデータセットフォルダ外のファイルを読む問題を修正。ファイル名だけで判定し、同じフォルダ内だけを見る。
- プロジェクト読込で `memory` グループや `backend` の型が不正な場合に AttributeError で落ちず、ValueError で報告するようにした。
- キャプション拡張子は `.txt` のような単一の拡張子だけを許可するようにした。
- サンプル生成が無効なときは、無効なサンプル寸法・CFG等で起動を止めないようにした。
- 学習解像度とサンプル寸法に4096の上限を追加。
- 設定ガイドの「学習中サンプル」表記を新規Kohaku初期値（ON・500 STEPごと）に合わせて修正。
- sd-scripts用に「Checkpointing を省略する後方ブロック数」（gradient_checkpointing_skip_blocks、0〜42）を追加。空きVRAMを再計算の省略に換えて高速化できる。ConvRot INT8で空いたVRAMの使い道として併用可能。容量別プリセットとLoKrプリセットは、この値を安全側の0へ戻すようにした（他のメモリ系リセットと同様）。
- 「画像・キャプションの確認」にデータセット監査を追加。サブセットごとの構成比（提示枚数と割合）、計画STEP数に対する概算epoch、画像の短辺の最小・中央値・最大と学習解像度未満の枚数、同一画像の重複（バイト一致）を表示する。画像サイズはPillowなしでヘッダから読む。
- 上記の回帰テストを追加。

## 0.2.7 — 2026-11-04

- Kohakuの完走済みCosineチェックポイントから、開始・終了LRを指定した減衰区間を追加。
- 新規Kohakuは再開用stateを全保持し、500 STEPごとに30ステップでサンプルを生成。
- 設定ガイドにアニメ調データでの512px学習を追記。

## 0.2.6 — 2026-11-01

- 新規Kohakuのベース計算をfp8_computeへ変更。sm89以降が必要で、非対応GPUはautoを選択。FP8_DGRADは16bitを維持し、既存の保存値とsd-scriptsの設定は変更しない。
- 新規Kohakuの基準値を768px・LoRA 16/16・attn-mlp・AdamW8bit・LR 1e-4・Weight decay 5e-5・cosine・warmup 0・下限10%・shift 3・10000STEP・250STEP保存へ整理。batch 1、EMAなし、学習除外なし、最新stateのみ保持。
- 「04 VRAM」にカーネル調整・再調整STEP数・ログ／メトリクス間隔を追加。新規初期値はtable・3・1・1。旧プロジェクトの未指定値は従来のoff・0・1・1を補完。
- メモリ構成にspeedを追加。ckpt-residentとcompile OFFを既定として保持。12GB VRAMでは768推奨と明記。
- GUI入力・設定生成・保存／読込・旧設定移行・日英表示のテストを追加し、README、設定ガイド、日英利用ガイド、リリースノートを更新。


## 0.2.5 — 2026-10-28

- 再現性の良かったKohakuの実機設定を新規初期値へ反映。LoRA・16/16・AdamW・LR 0.0001・Weight decay 0.00005・cosine・warmup 0・1024px・4000STEP・100STEP保存・Caption dropout 0・EMAなし・学習除外なし・最新stateのみ保持。
- 学習解像度欄と日英ガイドに、速度重視なら512または768へ下げる案内を追加。
- RTX 4070 12GBで2026-10-28に4000STEP学習の正常終了を確認。sd-scriptsの初期値、既存プロジェクトと再開stateの設定は維持。


## 0.2.4 — 2026-10-27

- 新規Kohakuの既定値をRank / Alpha 8 / 4、AdamW8bit、LR 0.0002、Weight decay 0.0001、512px、Caption dropout 0、EMA 0.99へ変更。cosine・warmup 100・下限10%・100STEP保存を維持し、学習上限は余裕を持たせた4000STEP。既存プロジェクトの保存値は保持。
- 新規作成画面に学習エンジン選択を追加。sd-scriptsは公式MOSSガイドの設定例（Rank / Alpha 16 / 1、LR 0.0001、constant、10エポック、truncated_logit_normal）に準拠。旧プロジェクトの不足項目は従来値で補完。
- Kohakuの除外・包含パターンに対応。完全一致と包含優先を維持し、新規Kohakuではブロック22を除外。生成時のSkip layersとは別設定。
- 容量別プリセットとキャラクターLoKrの一括設定ボタンを削除。Weight decayのレシピ案内文を削除し、README・日英ガイド・設定ガイドを更新。

## 0.2.3 — 2026-10-25

- フォルダボタンを「プロジェクトフォルダ」「最新の学習フォルダ」に整理し、保存内容の違いを説明。最新の学習フォルダにもアイコンを追加。

- 新規プロジェクトとキャラクターLoKrのKohaku学習対象をattn-mlp（Attention＋FFN）へ変更。保存済みプロジェクトは維持。

- キャラクターLoKrプリセットを4000STEP・Rank / Alpha 32 / 32・Swap 0へ調整。

- 新規初期値をRank / Alpha 16 / 16、sigma・学習用flow shift 1.0、2500STEPへ変更。100STEP保存・保存済み設定は維持。

- Weight decayとKohaku専用EMA decayを追加。EMA有効時は通常版とは別の平均化重みを出力。「キャラクターLoKr」プリセットで記事の対応設定を一括適用。機能・設定値が実験的であることをUI・ガイドへ明記。

- Kohaku / sd-scriptsの学習方式にLoRA・LoKr・LoHa選択とLoKr factorを追加。既存設定はLoRAを維持。
- 両エンジンにpolynomial Schedulerとpowerを追加。既定のcosineを維持。
- 方式・factor・powerのstate再開チェック、設定の保存・プレビュー・出力、日本語・英語のガイドを更新。

## 0.2.2 — 2026-10-24

- かんたん導入にsd-scripts用xFormers / Flash Attentionの任意導入を追加。初期状態は両方OFF。対応xFormersの自動選択、Flash Attentionのローカルwheel指定、導入後のGPU順伝播・逆伝播検証に対応。Attentionの選択値は維持。

- KohakuVault 1.0でキャッシュ読み込みが `read_range` エラーになる問題を修正。公開APIによる一括読み込みへ対応し、従来版も維持。

- 起動時に最後に開いたプロジェクトを復元。名称変更後もIDで特定し、対象がない場合はデフォルト設定の新規プロジェクトを作成します。

- UIを琥珀色の配色へ変更。クリーム色の背景、焦げ茶のヘッダーとログ、琥珀色のボタン・タブ・アイコンへ統一。

- 名称をMOSS LoRA Trainer with Kohakuへ統一。UI・起動時エラー・ログ・ドキュメント・配布ZIPを更新し、起動ファイルをStart MOSS LoRA Trainer.batへ変更。

- 公開後の調整: 衣装の学習結果を踏まえ、デフォルト学習率を1e-4へ戻しました。その他の初期値は維持。

- cosine_with_restartsを両エンジンへ追加。初期値2周期、warmupは開始時のみ。通常のcosineを既定に維持し、周期数の入力・出力・state再開の差分チェックに対応。

- CAMEを両エンジンへ追加し、導入処理・依存チェック・Kohaku連携を追加。新規Optimizerは両エンジンともAdamW、Schedulerはcosine・warmup 100。

- Kohakuでshift timestepに対応。新規初期値をshift・flow shift 3.0へ変更し、sd-scriptsの設定ガイドにも反映。既存のsigma設定とstate互換性チェックを維持。

- Caption dropoutに自然文キャプションでは0推奨と表示。STEP数0の入力で編集欄が無効になる問題を修正し、STEP指定時は未使用のEpoch数0を許可。

- Kohakuの学習対象にFFN_downのみ・Attention＋FFN・Attentionのみの選択を追加。新規初期値をFFN_downのみ・学習率1e-4・2000STEP・100STEPごと保存に変更。
- 旧プロジェクトの学習対象をAttention＋FFNとして保持し、state再開時の対象変更を検出。sd-scriptsの包含・除外設定と速度調整を設定ガイドへ追記。
- 両エンジンの新規STEP数を2000・保存間隔を100に統一。日英ドキュメントと設定ガイドを整理。
- 利用者より、RTX 4070 12GBで初回公開時のデフォルト設定の学習完走を報告。

## 0.2.1 — 2026-10-21

- 利用者のRTX 4070 12GBで、Kohakuの4000STEP学習完走・サンプル生成・最終LoRA出力を確認。READMEと検証記録に設定条件・実測値を追記。

- Kohakuのサンプル画像で幅・高さが逆転する問題を修正。縦長・横長の設定を正しい高さ・幅の順で出力。

- Alphaの整数値は末尾の.0を省略して表示。小数値の入力・保存は維持。

- 確認操作を画像・キャプション確認、学習前チェック、実行設定プレビューに整理。エクスポートは実行・ログへ移動。
- 設定ガイドを設定値・使い方・モデル指定に絞って簡潔化。

- Kohaku（旧設定・新設定）とsd-scriptsの両バックエンドで1500STEPの学習完走を、利用者のRTX 4070 12GB実機で確認した旨を記載。

- 新規学習条件をKohaku公式LoRAレシピを参考に、32/32・AdamW8bit・cosine・warmup100・下限10%・4000step・200step保存（Optimizer・保存間隔はGUI独自値）・caption dropout0.1へ変更。
- cosine下限をGUIで設定可能にし、既存プロジェクトの下限0%とstate再開互換性を保持。
- 設定ガイド・README・日英UIを更新し、sd-scriptsの開始値と過去の速度測定条件を明記。

## 0.2.0 — 2026-10-20

- 主要表示名をMOSS LoRA Trainer with Kohakuに変更。KohakuMossのライセンス本文・通知を収録。
- Kohaku専用環境、Tritonの自動導入とGPU診断、キャッシュ、学習、checkpoint再開に対応。
- 新規プロジェクトのエンジンをKohaku、メモリ構成をckpt-residentへ変更。既存設定は保持。
- AdamW8bitはGPU状態・非fused更新、自動チューニングOFF。子プロセスはUTF-8で起動。
- 確認済みGPU AdamW8bit checkpointでは、メモリ構成だけ変更して再開可能。
- 保存前にLoRA exportを退避し、state整理後もモデル履歴を保持。
- 起動ファイルをStart MOSS LoRA Trainer.batへ統一。不要な旧バッチと重複メモを整理。
- アプリ・主要操作・タブのアイコンを刷新。
- 設定表は独立したMarkdownへ移し、GUIには設定ガイドボタンを配置。
- モデル案内を設定ガイドへ、Kohaku説明を利用ガイドへ、検証記録を開発文書へ統合。

## 0.1.x

- sd-scriptsによるMOSS-Image LoRA学習、独立したセットアップ環境、VRAMプリセット。
- プロジェクト作成・コピー・削除、設定保存・書き出し・読み込み。
- state再開と追加学習、進捗・残り時間・VRAM表示、通知音。
- 日本語・English切り替え、キャプション検査、CPUスレッド数設定。
- 小さい画面での下部操作固定、スクロール操作と選択欄の挙動改善。
