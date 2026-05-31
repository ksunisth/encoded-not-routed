# Encoded but Not Routed: Explaining the Table-Chart Gap in Scientific Claim Verification

## Dataset

Download [SciTabAlign+ data](https://github.com/Alab-NII/tables-vs-charts) and set the environment variable `SCITABALIGN_ROOT` to point to the dataset root directory before running any experiments:

```bash
export SCITABALIGN_ROOT=/path/to/scitab_align_plus
```

## Models

Three instruction-tuned VLMs are evaluated:

| Key | Model |
|-----|-------|
| `qwen7b` | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `qwen32b` | `Qwen/Qwen2.5-VL-32B-Instruct` |
| `internvl8b` | `OpenGVLab/InternVL3-8B` |

## Installation

```bash
pip install -r requirements.txt
```

## Experiments

The experiment has four phases. Run them in order.

### Phase 1 — Baseline Accuracy

Runs inference for all model × format conditions and records per-instance predictions.

```bash
python baselines/run_baselines.py --model qwen7b --gpu 0
```

### Phase 2 — Hidden State Extraction

Extracts and saves layer-wise hidden states.

```bash
python extraction/extract.py --model qwen7b --format all --gpu 0
```

### Phase 3 — Linear Probing

Trains leave-one-out logistic regression probes at every layer, reports corrected AUROC.

```bash
python probing/run_probing.py --model qwen7b --gpu 0
```

Also run the claim-only control:
```bash
python probing/claim_only_probe.py --model qwen7b --gpu 0
```

And the probe-as-classifier comparison:
```bash
python probing/probe_as_classifier.py
```

### Phase 4 — Cross-Format Representation Similarity

Computes per-layer cosine similarity between table and chart representations.

```bash
python alignment/run_alignment.py --model qwen7b
```

### Additional Analyses

**Attention analysis** — last-token attention to image tokens vs text tokens (requires Phase 1 data):
```bash
python probing/extract_attention.py --model qwen7b
```

**CoT** — tests whether chain-of-thought prompting closes the gap:
```bash
python eval/run_cot_eval.py --model qwen7b --gpu 0
```
