# Model Artifacts

Deployable weights are **not** committed to this repository. `models/` is gitignored on
purpose (`AGENTS.md`: keep generated weights out of Git). Artifacts are published on the
**Hugging Face Hub**; this file is the tracked manifest that ties a repo commit to the exact
binaries it was built with.

Verify a downloaded artifact before use:

```bash
sha256sum -c checksums.txt
```

Windows: `Get-FileHash <file> -Algorithm SHA256`.

---

## 1. Model versions

| Mode | `model_version` | Base | Input | Classes |
|---|---|---|---|---|
| Damage | `damage-yolo11n-640-20261203` | yolo11n | 640×640 | `damage_0` (crack), `damage_1` (spalling) |
| Waste | `waste-yolo11n-640-20261207` | yolo11n | 640×640 | `floater` |

Class mapping provenance: `damage_0 = crack`, `damage_1 = spalling` is corroborated from
the DamSegment publication figures (Data in Brief 2026;66:112671), not stated in prose by
the authors. See the comment on `DAMAGE_LABELS` in
`src/assessment/condition_assessment.py`.

## 2. Measured accuracy

Evaluation protocol: `rect=False`, `conf=0.001`, `iou=0.7`, held-out **test** split.
Never compare these numbers against figures produced with a different harness.

| Mode | Split | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| Damage | test (228 img) | 0.5432 | 0.3253 | 0.528 | 0.541 |
| Waste | test (300 img) | 0.9133 | 0.6447 | 0.936 | 0.825 |

Per-class damage AP50 on test: `damage_0` 0.4544, `damage_1` 0.6319.

Quantization gates (drop must stay ≤ 0.02 mAP50):

| Artifact | mAP50 | Drop | Verdict |
|---|---:|---:|---|
| damage ONNX INT8 (val) | 0.5814 | 0.0114 | pass |
| waste ONNX INT8 (test) | 0.9086 | 0.0047 | pass |
| damage TFLite dynamic INT8 (test) | 0.5401 | 0.0031 | pass |

**Do not use `*_full_integer_quant.tflite`.** One shared per-tensor scale cannot span box
coordinates (0–672 px) and class scores (0–1), so every score rounds to zero and mAP is
0.0000. Only `dynamic_int8` is usable.

## 3. Artifacts

SHA-256 of every published asset. Sizes in MiB.

| File | Size | SHA-256 |
|---|---:|---|
| `damage_float32.tflite` | 10.08 | `e21eb62d5ad8c9cd75491ed38aab6a4cc64496d62ad4e5775c465d80b9232b86` |
| `damage_float16.tflite` | 5.10 | `cda2059a99e70a185ec6cee8491ca5fed0003915bfb3d2bcd08f92c3aec532d9` |
| `damage_dynamic_int8.tflite` | 2.77 | `1e29a5a1e8021a3073a383a003dd83c61638a2cb80f581355aeb0ab2b6414a8d` |
| `waste_float32.tflite` | 10.08 | `ea280c1eb874f07e055c0f7c65338f2843768e8049f4bd6269084c9a200dbd90` |
| `waste_float16.tflite` | 5.10 | `6c53a5901668ee736f186878bea349752437d66c258c1229dcdea4aff3547ddb` |
| `waste_dynamic_int8.tflite` | 2.77 | `627c0f72773b14480d37d00549728b74d9e8b6486574811037e5a3d53cb24b3e` |
| `damage.onnx` | 10.09 | `e321ddb18ae2efcfff60dc5f2b183c5931bab371976788360a3fc207e985eaff` |
| `damage_640_int8.onnx` | 2.87 | `2819a8e9e6fa9e3de68898aafdc91daa041440674f5d1e2b21ea36dfd5de8115` |
| `waste.onnx` | 10.09 | `89a384ff3e7360790c2716dfcf50745fcbf341f2b9748fa0921c02f8a91d3b15` |
| `waste_int8.onnx` | 2.87 | `c5d36b97c139e7545b36709f8b2faabbfe22abe90dbed3f6543dcb759ee2fb27` |
| `damage_best.pt` | 5.26 | `0812d9612e8a7976ef67098a1d3d33c55f6e063d60de4e3790acc18edbf5d567` |
| `waste_best.pt` | 5.26 | `bdb3600463822879bc305f9b9e4ee5226db7e16f15fba68844108c4d0f457cd3` |

The two `.pt` files are published under distinct names because both checkpoints are called
`best.pt` in their own directories.

Recommended shipping artifact for the Android app: **`*_dynamic_int8.tflite`** (smallest and
fastest under XNNPACK).

## 4. Tensor contract (verified from the artifacts)

```
input   (1, 640, 640, 3)  NHWC, float32, 0..1, RGB
output  damage (1, 6, 8400)   waste (1, 5, 8400)
        rows 0-3 : cx, cy, w, h  in PIXELS (0..640), NOT normalized
        rows 4+  : per-class scores 0..1
NMS     NOT embedded — apply IoU NMS (0.7) on device
fp16    fp16 weights, but input AND output remain float32
```

Preprocessing must match training: keep aspect ratio, pad to 640×640 with gray 114,
BGR→RGB, divide by 255. Map boxes back by subtracting the padding and dividing by the
scale factor.

## 5. Publishing to the Hugging Face Hub

Artifacts live on the Hub, not in the commit history. The staging folder
`models/release/v0.1.0-models/` (gitignored) holds the 12 artifacts, `checksums.txt` and a
model card `README.md` prepared for this purpose.

Current repository: **`WenDEVLIFE/canalguard-ai`** — public, AGPL-3.0, 15 files
(12 artifacts + model card + `checksums.txt` + Hub-generated `.gitattributes`). Uploads were
verified by re-downloading two artifacts and comparing SHA-256 against `checksums.txt`.

```bash
# authenticate once (token from https://huggingface.co/settings/tokens)
hf auth login

# upload; the repo is created automatically if it does not exist
hf upload WenDEVLIFE/canalguard-ai models/release/v0.1.0-models . \
  --commit-message "CanalGuard AI models v0.1.0"

# to make it private instead
hf upload WenDEVLIFE/canalguard-ai models/release/v0.1.0-models . --private
```

`README.md` in that folder becomes the model card. Upload the folder **contents**, not the
folder itself, so the files land at the repo root (`hf upload <repo> <local_path> .`).

Never `git add models/` — the directory is ignored deliberately. A build that needs the
artifacts downloads them from the Hub and verifies `checksums.txt`.

## 6. Licensing and attribution

- **Ultralytics YOLO** — AGPL-3.0. Fine-tuned weights are part of the derivative work:
  distributing the app requires the whole project to be AGPL-3.0 with source published, or
  a paid Enterprise License. Do not publish the app under different terms without resolving
  this first.
- **DamSegment** (damage training data) — CC BY 4.0, attribution required.
- **IWHR\_AI\_Lable\_Floater\_V1** (waste training data) — the figshare record carries **no
  licence**; the accompanying article is CC BY-NC-ND 4.0. Written clarification from the
  authors is still outstanding. Do not describe this dataset as openly licensed.
