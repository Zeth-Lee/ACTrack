# ACTrack

## Installation

The environment uses PyTorch 2.5.1 and CUDA 12.1. From the repository root, install the dependencies in a new environment:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install --no-deps -e third_party/sam3
```

For DiDi evaluation, also install:

```bash
python -m pip install vot-toolkit==0.8.1
```

Use the bundled `third_party/` sources, which include the SAM3 memory selection and motion prior used by ACTrack.

## Model weights

Download the checkpoints through the [MCITrack](https://github.com/kangben258/MCITrack) and [SAM3](https://github.com/facebookresearch/sam3) instructions. The default L384 model needs:

```text
weights/
├── mcitrack_l384.pth.tar
└── sam3.pt
pretrained/
└── fast_itpn_large_1600e_1k.pt
```

The encoder initialization file under `pretrained/` is used during model construction. The SAM3 tokenizer vocabulary is included in the repository.

Model paths are set in the YAML configuration and resolve relative to the repository root. Supply the VLM API key through the `ARK_API_KEY` environment variable.

## RGB tracking

Arrange each sequence as a directory of numerically named JPEG frames and a `groundtruth.txt` file containing `x, y, width, height` annotations:

```text
data/lasot/airplane/airplane-1/
├── img/
│   ├── 00000001.jpg
│   ├── 00000002.jpg
│   └── ...
└── groundtruth.txt
```

Run a sequence from its first-frame box:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_rgb.py \
  --config configs/rgb/l384.yaml \
  --frames data/lasot/airplane/airplane-1/img \
  --init-file data/lasot/airplane/airplane-1/groundtruth.txt \
  --output outputs/airplane-1
```

The run saves `predictions.txt`, matching confidence, frame logs, and a completion record. Choose a new output directory for each run. For RGB-D, RGB-T, RGB-Event or RGB with an optional T5 embedding, see [ACTrack-EM inference](#multimodal-inference-actrack-em).

Evaluate the predictions:

```bash
python scripts/evaluate_rgb.py \
  --predictions outputs/airplane-1/predictions.txt \
  --groundtruth data/lasot/airplane/airplane-1/groundtruth.txt
```

For a full dataset, save a sequence manifest as `run.json` in the repository root, with one entry per sequence:

```json
{
  "sequences": [
    {
      "name": "airplane-1",
      "frames": "data/lasot/airplane/airplane-1/img",
      "init_file": "data/lasot/airplane/airplane-1/groundtruth.txt"
    }
  ]
}
```

Run:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_benchmark.py \
  --manifest run.json --config configs/rgb/l384.yaml \
  --output outputs/lasot
```

## DiDi evaluation

Place the dataset under `data/DiDi`, with `list.txt` and one directory per sequence. Each sequence contains `color/` frames and `groundtruth.txt`.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_didi.py \
  --dataset data/DiDi --workspace workspaces/didi_full \
  --score
```

The adapter initializes from the first-frame region and returns bounding boxes with matching confidence. Each sequence runs in a fresh process. Use `--sequence VOT2022-ST_leaves` for one sequence or `--prepare-only` to create the workspace.

## Multimodal inference (ACTrack-EM)

ACTrack-EM uses the LoRATv2-derived Instance Matching Tool. SAM3 motion and
perception and the VLM reprompt gate still use RGB. The matching tool takes
synchronized RGB-D, RGB-T, or RGB-Event images, or RGB alone.

Set the three checkpoint paths in [`configs/actrack_em.yaml`](configs/actrack_em.yaml).
Use the SAM3 checkpoint for both the matching backbone and the SAM3 tools.
The other two files are the SAM3-based multimodal LoRATv2 `model.safetensors`
from Phase 1 (`p1-B-224-mm`) and Phase 2 (`p2-B-378-mm`). For the original
adapter-only exports, the loader applies Phase 1 followed by Phase 2, merging
the LoRA updates into the corresponding attention and MLP weights.
The default files are `weights/sam3.pt`, `weights/actrack_em_phase1.safetensors`,
and `weights/actrack_em_phase2.safetensors`.

For example, run a DepthTrack sequence:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_rgb.py \
  --config configs/actrack_em.yaml --modality rgbd \
  --frames /data/DepthTrack/sequence/color \
  --aux-frames /data/DepthTrack/sequence/depth \
  --init-file /data/DepthTrack/sequence/groundtruth.txt \
  --output outputs/depthtrack-sequence
```

| Setting | `--modality` | RGB / auxiliary example |
| --- | --- | --- |
| DepthTrack | `rgbd` | `color/` / `depth/` |
| LasHeR | `rgbt` | `visible/` / `infrared/` |
| VisEvent | `rgbe` | `vis_imgs/` / `event_imgs/` |
| RGB or TNL2K | `rgb` | RGB frames only |

Directory inputs are sorted by natural filename order and paired by position.
When that order does not give the correct correspondence, supply
`--frame-list rgb.txt --aux-frame-list aux.txt` with one path per line in
paired order. List entries are relative to their own list files. RGB-X
requires one auxiliary frame per RGB frame. Auxiliary images must be
registered to RGB; the runner resizes them to the RGB dimensions. Pass
first-frame box coordinates in zero-based `x y w h` format. For TNL2K,
optionally pass `--language-embedding /path/to/t5_embedding.pt`: a pre-extracted
4096-value T5 tensor or a `{"y": ..., "mask": ...}` token cache. With no
embedding the matching tool uses its learned placeholder.

RGB-X matching expands the SAM3 anchor box by `1.5` (RGB and RGB-language
use `2.5`). The tracker uses a fixed 224-pixel template, two 224-pixel FIFO
templates and a 378-pixel search. It refreshes the references only when
raw matching confidence exceeds `0.9` and the gap is at least `floor(n/5)`.
The legacy Phase 2 checkpoint also needs its 378-pixel reference KV slot
before the live search; it is populated on initialization and reference
updates. The second slot makes the only localization prediction.

The example uses `ARK_API_KEY` for the VLM gate; to run without VLM calls, set
`agent.vlm_reprompt_gate_enabled: false` in the YAML. Perception and motion
remain active.

## Acknowledgements

We thank [MCITrack](https://github.com/kangben258/MCITrack) and [SAM3](https://github.com/facebookresearch/sam3) for their implementations and pretrained models.
