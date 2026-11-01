# 開発と不具合報告

## テスト

Python 3.12とtkinterを使用します。GUI・単体テストの実行に学習用モデルやPyTorchのインストールは不要です。

```powershell
python -m unittest discover -s tests -v
```

GUIテストはウィンドウを生成し、通知音APIをモック化します。Windowsでの実行を想定しています。`MOSS_TEST_TMP` 環境変数でテスト用一時フォルダの親ディレクトリを指定できます。

## 不具合報告に含める情報

- 再現手順と期待した動作・実際の動作
- アプリの版、Windows・Python・GPU・VRAM
- 学習用PyTorch・CUDA・sd-scriptsの版（分かる範囲）
- 使用モデルのファイル名、関係する設定、ログの該当部分

実行ログは `data/projects/<ID>/runs/<実行ID>/training.log`、導入ログは `data/setup-logs/` にあります。共有前に個人名・ローカルパス・トークンなど不要な情報を除いてください。設定共有には書き出した `project_snapshot.json` を使えますが、モデル・画像のパスも含まれる点に注意してください。

GPU学習の完走結果は歓迎します。成功条件・モデル・設定とともに報告し、GUIの単体テストと実機の動作確認は区別して記録してください。

## 検証状況

### v0.2.6 — 2026-11-01

ローカルWindowsで210件を実行し、206件成功・4件スキップ。スキップは上流Kohakuの追加依存を使う任意のCPU統合テストです。

- 新規Kohakuをfp8_compute・768px・16/16・AdamW8bit・LR 1e-4・cosine（warmup 0、下限10%）・shift 3・10000STEP・250STEP保存へ整理。TUNE=table、RETUNE_STEPS=3、ログ／メトリクス間隔1。12GB VRAMでは768推奨。
- GUI入力、設定保存／読込、生成設定への反映、旧プロジェクトのauto精度とoff・0・1・1補完、sd-scriptsへの設定漏れ防止、日英翻訳を自動テスト。
- fp8_computeの対応条件はsm89以降。非対応GPUの学習前チェックとautoへの切り替え案内を維持。FP8_DGRADは16bit固定。
- v0.2.6の基準値による長時間GPU学習・生成品質比較は未検証。以下の旧バージョン実機測定と区別する。


### v0.2.2 — 2026-10-24

- 利用者より、RTX 4070 12GBでv0.2.2公開時のデフォルト設定の学習完走を報告。当時の初期値はFFN_downのみ・32/32・AdamW・LR 5e-5・cosine・warmup 100・下限10%・shift 3.0・2000STEP・100STEP保存。現行設定の速度やVRAMの数値は未測定。
- 自動テスト163件成功。学習対象、CAMEと依存チェック、shift、再スタート付きcosine、STEP/Epoch入力、翻訳、旧設定移行と再開差分を確認。
- 実際のKohaku/LyCORISで小さなCPUモデルを使用し、FFN_down・Attention＋FFN・Attentionの対象層が一致することを確認。
- Kohakuのshift samplerは4096サンプルでsd-scriptsの計算式と一致。CAMEは実際のoptimizer接続でCPU更新・state復元後の重み一致を確認。
- 再スタート付きcosineは下限0%・10%の各2501点で基準曲線と一致。AdamW・CAMEで再スタート直前・直後のstate復元後も重み一致。Kohakuの割り切れない周期は整数STEPに分割する。
- CAMEと再スタート付きcosineのGPU本学習・生成品質比較、新規専用環境への導入完走は未確認。pytorch-optimizer 4.0.0の既存Kohaku環境への追加とpip checkは成功。

### 過去の実機報告・診断

以下は2026-10-21時点の記録。Windows / Python 3.12 / RTX 4070 12GB。

- resident初期値の変更後、自動テスト146件成功。設定ガイドをMarkdownへ移した後、GUI・翻訳8件とガイドボタンの読み込みを再確認。
- 利用者のRTX 4070 12GB実機で、Kohakuの4000STEP学習完走・サンプル生成・最終LoRA出力を確認（2026-10-21報告）。実行スナップショットは32/32・AdamW8bit・LR 1e-4・cosine・4000STEP・200STEPごと保存・ckpt-resident・auto・画像＋テキスト上限6144。サンプル生成ON（250STEPごと）。status.jsonはcompleted・returncode 0。
- 上記4000STEP実行のGUI表示値は学習平均4.35秒/STEP、総所要4時間51分24秒（準備・保存込み）、GPU全体の専用VRAM観測最大11.3GiB / 12GiB。新規プロジェクトのサンプル生成は初期OFF。
- 利用者のRTX 4070 12GB実機で、Kohaku（旧設定・新設定）とsd-scriptsの両バックエンドで1500STEPの学習完走を確認（2026-10-21報告）。100STEP学習と50STEP追加学習も成功。
- INT8・AdamW8bit・auto精度の各12STEP診断で、従来構成4.518秒/step、ckpt-resident4.102秒/step。residentのデバイスVRAMは約10.3GiB。lossは有限。
- 実際の150STEP checkpointからresidentで153STEPまで再開成功。
- FP8比較は3.370秒/stepだったが生成品質は未比較。標準設定には採用しない。
- 新規専用venvへのネット経由導入完走、最終的な生成品質比較は未確認。

自動テストとGPU実機診断は別の確認です。導入・失敗時の登録防止などにはモックを使用しています。
各値は同じ実データでの短期測定であり、他の画像やキャプション・GPUの速度を保証しません。

### 参照ソース

- 過去のGPU診断時のMOSS-LoRA-Trainer: 6a12d8bbce7340a990db7152abfb39e78a5d2d7c
- KohakuMossTrainer固定先: 0c4737e3b8787a7df0f2d28a2972640a5f8522f6

### torch.compileの診断

同じINT8・ckpt-resident・実データの20STEP比較では、OFFが20STEP完走（2〜20STEP中央値4.091秒）。
ONは既定設定とLRU並べ替え無効化で最初のSTEPにCheckpointError（forward再計算の保存テンソル数67対62）が発生。
LRU無効＋再コンパイル上限64では1STEPが138.3秒（compile111.4秒）で通ったが、2STEP目で上限へ到達後に同じエラー。
ONの安定速度は未測定であり、初期値はOFFを維持する。回避策は診断限定でアプリには適用しない。

### 2026-10-21 公式初期値への整合

新規初期値とcosine下限、既存プロジェクトの下限0%移行、state再開差分チェック、sd-scripts書き出し、日本語・英語UIを含む148テスト成功。32/32・AdamW・cosineのGPU速度・VRAM・生成品質比較は未実施。

### v0.2.1の公開前確認

確認操作の役割分離、Kohakuの書き出し内容、エンジン別の検証、日英UIを含む152テスト成功。設定ガイドは設定値・使い方・モデル指定に整理。利用者のRTX 4070 12GBで、Kohaku（旧設定・新設定）とsd-scriptsの両バックエンドで1500STEPを完走した記録を掲載。
