# 設定ガイド / Settings guide

## Fizgig MOSS-Image Fast

| 項目 / Setting | Fizgig v9.9.8（新規初期値） |
| --- | --- |
| 解像度 / Resolution | 512×512相当（約0.25 MP） |
| Adapter / Rank / Alpha | LoRA / 16 / 16（LoKrも選択可） |
| Optimizer / LR | Muon / 1e-4（固定） |
| 学習期間 / Epochs | 70 |
| 保存間隔 / Save interval | 1 epoch |
| EMA / Clean-end share | 0.98 / 11:7:40:8:3 |
| Batch / 勾配累積 | 1 / 1 |
| Precision / Block swap / Compile Blocks | Auto / Auto / Auto |
| サンプル / Samples | 初期OFF |

元のプリセットとMOSS-Imageのモデル構成は[Fizgig v9.9.8のガイド](https://github.com/shootthesound/Fizgig/blob/v9.9.8/docs/MOSS_IMAGE.md)を参照してください。

### Fizgig MOSS-Image Standard

Fizgigを選び、「04 VRAM・速度」で **Fizgig Standard** を押すと、1024×1024相当・Rank／Alpha 32・Muon・Adaptive LR（1e-4〜2e-4）・70エポック・EMA 0.98と、精度・ブロックスワップの自動設定を適用します。モデル、データセット、サンプル設定は引き継ぎ、再開の指定は解除します。設定を確認してから保存してください。

「04 VRAM・速度」の **Fizgig Fast** を押すと、512×512相当・Rank／Alpha 16に切り替わり、顔ブーストを解除します。

Standardでは「05 Flow 詳細」の顔ブーストを有効にします。検出した顔と髪の損失を最大9倍に重み付けし、最初の12エポックまたは600 STEPの早い方まで段階的に適用します。基準解像度896以上で使用できます。顔を検出できなかった画像には適用されません。

## 学習の開始設定

| 項目 / Setting | Kohaku（新規初期値） | sd-scripts（公式ガイドの設定例） |
| --- | --- | --- |
| 解像度 / Resolution | 768 | 1024 |
| 学習方式 / Adapter type | LoRA | LoRA |
| Rank / Alpha | 16 / 16 | 16 / 1 |
| Optimizer | AdamW8bit | AdamW8bit |
| 学習率 / Learning rate | 0.0001 | 0.0001 |
| Scheduler | cosine | constant |
| Warmup | 0 | 0 |
| 最小学習率の比率 / Minimum LR ratio | 0.1（初期学習率の10%） | 対象外 |
| 学習対象 / Training target | attn-mlp（Attention＋FFN） | 標準（または下記のFFN_down指定） |
| 最大STEP / Total steps | 10000 | 10 epochs |
| 保存間隔 / Save interval | 250 steps | 1 epoch |
| サンプル生成 / Sample generation | 500 STEPごと、30生成ステップ | 初期OFF |
| Weight decay | 0.00005 | Optimizerの既定値 |
| EMA | 0（無効） | 対象外 |
| 学習除外 / Excluded modules | なし | 必要に応じて指定 |
| Caption dropout | 0 | 0 |
| Timestep sampling | shift | truncated_logit_normal |
| 学習用 flow shift | 3.0 | 1.0 |
| Sigmoid scale | 1.0 | 1.0 |
| 勾配クリップ / Gradient clipping | 1 | 1 |
| Batch / 勾配累積 / Accumulation | 1 / 1 | 1 / 1 |
| キャプション上限（01モデル） | 4096 | 4096 |
| 画像＋テキスト上限（04 VRAM） | 6144 | 対象外 |

新規プロジェクトの作成画面で学習エンジンを選択すると、そのエンジンの初期値を適用します。既存プロジェクトのエンジン切り替えでは設定を上書きしません。sd-scriptsは同梱の公式ガイド`docs/moss_image_train_network.md`のコマンド例に準拠します。学習率は公式でも一例とされており、データセットに応じて調整してください。
Choose the engine in the new-project dialog to apply its defaults. Switching an existing project preserves its settings.

10000STEPを基準上限とし、250STEPごとの保存結果を比較して用途に合うチェックポイントを選んでください。保存済みプロジェクトや実行中の設定は変更しません。

**12GB VRAMでは学習解像度768を推奨します。アニメ調のデータでは速度を優先して512pxも試せます。**

## 12GB向けのメモリ設定

| 項目 / Setting | Kohaku | sd-scripts |
| --- | --- | --- |
| DiT・Qwen | INT8モデルファイル | ConvRot INT8 ON |
| メモリ構成 / Memory profile | ckpt-resident | block swap 16 |
| ベース計算 / Base precision | fp8_compute（sm89以降） | INT8 backward bf16 |
| Gradient checkpointing | profileに従う | ON |
| CPU / Unsloth offload | profileに従う | OFF / OFF |
| Attention | 自動 | torch |
| Latent / text disk cache | ON / ON | ON / ON |
| DataLoader workers / CPU threads | 2 / 2 | 2 / 2 |
| torch.compile / 学習中サンプル | OFF / ON（500 STEPごと・30生成ステップ） | OFF / OFF |

- 新規Kohakuはfp8_compute（sm89以降）が初期値です。非対応GPUはautoへ変更してください。autoはモデルの保存精度を使います。12GBではINT8のDiT・Qwenファイルを指定してください。FP8_DGRADは内部で16bit固定です。
- KohakuでVRAMが不足する場合は、メモリ構成をckpt-ring4-actoff-optstream-gradoffへ変更します。
- 容量別プリセットのボタンは廃止しました。量子化・swap・batchは必要に応じて個別に調整してください（v0.3.0で追加したキャラ高速プリセットは末尾の節を参照）。

## LoRA / LoKr / LoHa

「03 学習」の「学習方式」で選びます。Kohaku・sd-scriptsの両方に対応し、初期値はLoRAです。Rank・Alpha・学習率は方式を切り替えても保持します。同じRankでも学習パラメーター数や効き方は異なります。

| 方式 | 設定 |
| --- | --- |
| LoRA | 通常の低ランク方式。既存プロジェクトもLoRAを維持 |
| LoKr | Kronecker積を使う方式。factorの初期値-1は自動分解。参考ガイドのfactor 8も指定可能 |
| LoHa | Hadamard積を使う方式。LoKr factorは使用しません |

方式やLoKr factorを変える場合はstateを外して新規学習してください。sd-scriptsで初期重みを指定する場合も同じ方式の重みを使用します。古いsd-scriptsがLoHa・LoKrのMOSS対応を含まない場合は、「かんたん導入」で別フォルダに新しい専用環境を作成してください。

Kohakuの出力は従来どおりComfyUI形式・LyCORIS形式の2種類です。読み込み先にも選んだ方式の対応が必要です。LoHa・LoKrでAttentionを含めると、fused QKVのComfyUI出力に密行列の差分が含まれ、ファイルが大きくなる場合があります。

[参考ガイド](https://www.imagelora.dev/guides/how-to-train-moss-image-lora)のLoKr設定は別の学習ツールの例です。factor 8を全データセット共通の推奨値とはしていません。[sd-scripts公式](https://github.com/kohya-ss/sd-scripts/blob/main/docs/loha_lokr.md)

### キャラクターLoKrの参考設定（実験的）

機能・設定値は実験的です。

一括設定ボタンは廃止しました。以下は過去の参考設定です。[MOSS Image character recipe that works](https://www.imagelora.dev/guides/how-to-train-moss-image-lora)を参考にした設定です。「01 モデル」にはMOSS Image BaseのConvRot INT8モデルとQwenのConvRot INT8ファイルを指定してください。

| 項目 | 設定 |
| --- | --- |
| 学習方式 / LoKr factor | LoKr / 8 |
| Kohaku学習対象 | attn-mlp（Attention＋FFN） |
| Rank / Alpha | 32 / 32 |
| 最大STEP | 4000 |
| CPUにスワップするブロック数 | 0 |
| Optimizer / 学習率 | AdamW8bit / 0.0001 |
| Weight decay | 0.00005 |
| Timestep sampling / 学習用flow shift / Sigmoid scale | shift / 3.0 / 1.0 |
| Kohaku: EMA decay | 0.99 |
| バッチ / 勾配累積 | 2 / 2（実効バッチ4） |
| 解像度 | 512 |
| DiT・Qwen ConvRot INT8 | ON |

学習条件を変更するときは再開state・初期重みの指定を解除し、設定を確認して保存してください。Kohakuでは通常版に加えて`-ema0.99-comfy.safetensors`・`-ema0.99-lycoris.safetensors`も出力し、再開stateにEMA状態を保存します。

## 学習対象

除外・包含パターンは両エンジンに対応します。1行1正規表現、モジュール名に完全一致、包含は除外の例外として優先されます。Kohakuでは選択した学習対象の範囲内で適用します。新規Kohakuプロジェクトの除外パターンは空欄です。サンプル生成用のSkip layersとは別設定です。

「03 学習」のKohaku学習対象は、attn-mlp（Attention＋FFN、初期値）、ffn-down（FFN_downのみ）、attn（Attentionのみ）から選べます。ffn-downは全ブロックのFFN_downだけを学習します。画風LoRAの比較用に使えますが、効果はデータセットによって異なります。対象を変える場合は再開stateを外し、新規学習してください。対象欄のなかった既存プロジェクトは従来のattn-mlpを引き継ぎます。

sd-scriptsでもFFN_downのみを試す場合は「05 Flow・LoRA 詳細」で以下を入力します（Kohakuの対象欄は適用されません）。

- 除外パターン: `.*`
- 包含パターン: `layers[.][0-9]+[.]proj[.]ffn_down`

[参考: エマノン氏のMOSS-image LoRA作成まとめ](https://note.com/emanon_14/n/nc76e266c379f)。対象限定は学習条件の変更であり、画質が同一になる高速化ではありません。

## Kohakuの速度調整

「04 VRAM」にカーネル調整・再調整STEP数・ログ／メトリクス間隔があります。新規基準値はtable・3・1・1です。メモリ構成speedも選択できます。詳細は[Kohakuの速度設定](KOHAKU_SPEED_SETTINGS.md)を参照してください。

## sd-scriptsの速度調整

- Latent・テキストのディスクキャッシュはONを維持します。
- VRAMに余裕があればblock swapを16から12、8と段階的に減らします。VRAM不足が出る場合は戻します。サンプル生成時の余裕も必要です。
- さらに余裕がある場合のみGradient checkpointingのOFFを比較します。VRAM使用量が大きく増えるため12GBではONから開始してください。
- 余裕の範囲で「Checkpointing を省略する後方ブロック数」（0〜42）を増やすと、後ろのブロックの再計算を省いて速くなります。VRAMは1ブロックあたり約1GB増えるのが目安です。ConvRot INT8で空いたVRAMの使い道として併用できます。
- ベースモデルの量子化はメモリ設定のConvRot INT8（DiT / Qwen）を使ってください。sd-scriptsのMOSS-Image学習では `--fp8_base` は未対応で、指定しても無効化されます。
- 学習中サンプルをOFFにすると生成の待ち時間を減らせます。保存を減らす方法もありますが、再開ポイントが少なくなります。
- torch.compileは初回コンパイルの時間と追加メモリを含めて比較します。xformersへの変更やINT8 backwardへの変更で速くなるとは限りません。INT8 backwardは数値精度も変わります。

対応状況は[sd-scriptsのMOSS実装](https://github.com/kohya-ss/sd-scripts/blob/main/moss_image_train_network.py)と[包含・除外指定の実装](https://github.com/kohya-ss/sd-scripts/blob/main/networks/lora_generic.py)を参照してください。

## Optimizer

両エンジンの初期OptimizerはAdamW8bitです。Kohakuはcosine・warmup 0、sd-scriptsは公式ガイドの例に合わせconstant・warmup 0を使用します。AdamWとCAMEも選べます。CAMEに切り替えても学習率・Schedulerは自動変更しません。CAMEはpytorch-optimizer 4.0.0を使い、専用環境へ「かんたん導入」で追加できます。KohakuではGPU上で通常stepを実行し、CAME標準のbetas=(0.9, 0.999, 0.9999)、eps1=1e-30、eps2=1e-16を使用します。Optimizerを変える場合はstateを外して新規学習してください。

## Schedulerの比較

Kohakuの既定はcosine（再スタートなし）、sd-scriptsの既定はconstantです。比較するときは「03 学習」のLR schedulerでcosine_with_restartsを選びます。Kohaku・sd-scriptsの両方に対応します。

- Restart周期数の初期値は2です。2周期で、途中の再スタートは1回です。
- warmupは学習開始時だけに適用し、残りのSTEP数を周期に分けます。周期数はこのSchedulerを選んだときだけ編集できます。
- Kohakuは「最小学習率の比率」を各周期に適用します（初期値0.1）。sd-scriptsは各周期を0に向けて減衰します。割り切れない周期はKohakuでは整数STEPに分割します。
- Scheduler・周期数を変更するときはstateを外して新規学習してください。Kohakuのstate再開では総STEP数も維持します。

### Polynomial

両エンジンで`polynomial`も選択できます。Warmup後から0まで減衰します。専用の「Polynomial power」は1でlinear相当、1より大きいと早めに減衰し、0より大きく1未満では後半に急減します。初期値は1です。cosineやlinear等ではこの値を使用しません。

選択肢は`constant`・`constant_with_warmup`・`cosine`・`cosine_with_restarts`・`linear`・`polynomial`です。各エンジンの既定値から始めてください。`constant`ではwarmupを使用しません。

## Timestep sampling

新規Kohakuはshift・学習用flow shift 3.0、sd-scriptsはtruncated_logit_normal・学習用flow shift 1.0です。sigmaではlogit mean -1.09・logit std 0.95を使用します。shiftを試す場合はTimestep samplingをshift、学習用flow shiftを3.0、sigmoid scaleを1.0に変更します。Kohakuではlogit_normal（mu=0、s=sigmoid scale）に静的shiftを適用し、sd-scriptsのshiftと同じ分布を作ります。KohakuのWeighting scheme欄はlogit_normalのまま使用します。shift時はlogit mean / stdを使用しません。

sigmaではWeighting schemeをlogit_normalにします。既存プロジェクトは保存済みのsigma・sigmoid等を維持します。方式を変更するときは新規学習を開始してください。サンプル生成用のflow shiftは別設定です。

## 再開・追加学習

- 既存プロジェクトは保存済み設定を保持します。新規初期値へ自動で置き換わりません。
- state再開では学習対象・Rank・Alpha・Optimizer・Scheduler・学習率などを元の設定に揃えてください。
- Kohakuのconstantは同じLRで総STEPを延長できます。未完了のcosineは保存時のLRから残り曲線を延長できます。完走済みcosineは新しいCosine区間を追加できます。延長開始LRは空欄なら保存時の値、保存時の値が0なら正の値を指定します。延長終了LRは空欄なら0です。他のSchedulerは元の総上限を維持します。
- 旧版のcosine設定で最小学習率の比率が未指定の場合は、従来の0を引き継ぎます。

## モデルの指定

| 用途 | ファイル・ダウンロード先 |
| --- | --- |
| INT8 DiT（12GB / 16GB） | [moss_image_base_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/blob/main/diffusion_models/moss_image_base_int8_convrot.safetensors) |
| INT8 Qwen（12GB / 16GB） | [qwen3.5_9b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/blob/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) |
| VAE（共通） | [flux2-vae.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/blob/main/vae/flux2-vae.safetensors) |
| bf16 DiT（24GB以上） | [moss_image_base_bf16.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/blob/main/diffusion_models/moss_image_base_bf16.safetensors) |
| bf16 Qwen（24GB以上） | [MOSS-Image-Base / text_encoder](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/main/text_encoder) |

bf16 Qwenの分割ファイル4個は同じフォルダに置き、GUIにはmodel-00001-of-00004.safetensorsを指定します。
Tokenizer欄は通常空欄で構いません。QwenのW4A8 GPTQ形式は非対応です。
モデルは任意のフォルダに保存でき、ComfyUIで使っているファイルも指定できます。

SFT版を使う場合はDiTを [INT8 SFT](https://huggingface.co/Comfy-Org/MOSS-Image/blob/main/diffusion_models/moss_image_sft_int8_convrot.safetensors) または [bf16 SFT](https://huggingface.co/Comfy-Org/MOSS-Image/blob/main/diffusion_models/moss_image_sft_bf16.safetensors) に変更します。

Kohakuの新規プロジェクトではstateを全保持します。ディスク容量を節約する場合は「state は最新の1つだけ保持」をONにします。

## キャラ高速プリセット（v0.3.0、12GB向け）

「04 VRAM」の「キャラ高速 (12GB)」で適用します。単体キャラ・60〜90枚前後を想定し、Kohakuの新規初期値（実績値）を土台に、上限を10000→6500 STEPへ短縮します（確立済みLoRAのピーク約6000、4500でも近接した実測に基づく）。250 STEP保存、サンプル500 STEPごと・768px・30 steps、ログ／メトリクス間隔10、Block swap 0（sd-scripts用。Kohakuでは不使用）も設定します。モデルパス・サブセット・学習エンジン・サンプルプロンプトは変更しません。

「キャラ高速 512 (12GB)」は解像度を512pxにする版です。1 STEPの画像トークンは約44%になりますが、512pxと768pxの品質差は実機未検証です。MOSSの過学習は線・色の変化ではなく未学習ポーズへの汎化低下として現れるため、サンプルには学習にないポーズ・構図のプロンプトを1行入れておくと判定しやすくなります。
