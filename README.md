# Cylindrical Flow Matching for Audio Postfiltering

Aramis Tanelus and Marios Glytsos

Can magnitude-aware phase weighting improve a generative audio postfilter? We compare Cartesian and cylindrical flow matching and a disk-induced phase loss. Each model refines audio at 4.5 kbps from the same frozen NDAC-75 codec.

Distillation repo: https://github.com/aramist/flow_map_matching

[Listen to the Jamendo audio demo](https://mariosgly.github.io/cylindrical-audio-postfilter-demo/).

## Install and prepare data

Run from the repository root on Linux with an NVIDIA GPU compatible with CUDA 12.6. Install Conda and Git first.

```bash
conda create -n cylindrical-audio-train python=3.11 pip git -y
conda activate cylindrical-audio-train
bash scripts/setup.sh training
python scripts/download_models.py
python prepare_data.py --audio-dir /path/to/mtg-jamendo
```

Setup clones the pinned FlowDec source into `external/FlowDec`. The model download puts the official NDAC-75 and FlowDec-75m weights in `models/`. Both directories are ignored by Git.

Download and unpack the full-quality [MTG-Jamendo audio](https://github.com/MTG/mtg-jamendo-dataset#downloading-the-data). Preparation downloads `raw.tsv`, groups tracks by artist, and writes an audited split of roughly 80/10/10 of the artists to `data/jamendo.csv`. Pass `--metadata /path/to/raw.tsv` to use a local copy. To reuse known splits, pass `--input-manifest /path/to/splits.csv` with `path,split,group,source_id` columns. Paths can be relative to that CSV. Exact poster scores depend on using the original cohort and checkpoints.

## Train

```bash
python train.py --geometry cylindrical --phase-loss disk --ema   --batch-size 4 --accumulate 16 --max-updates 16000 --name small-disk
```

Training uses two-second mono crops at 48 kHz and writes `last.ckpt` inside `runs/`. The command above uses one GPU and accumulates 64 crops per update. Use `--devices 2 --accumulate 8` for the same effective batch on two GPUs. To resume, repeat the run's arguments with `--resume /path/to/last.ckpt`.

### Model options

- **Cartesian** (`--geometry cartesian`) takes a straight path and learns real and imaginary velocities. `--geometry disk` is an alias.
- **Cylindrical** (`--geometry cylindrical`) learns magnitude and phase velocities with equal weight. Phase follows the shortest arc.
- **Disk loss** (`--geometry cylindrical --phase-loss disk`) gives phase errors more weight where the signal is louder.
- **State-weighted loss** (`--geometry cylindrical --phase-loss state-weighted`) weights phase errors by magnitude relative to the noise level. Supply the original calibration JSON with `--phase-calibration`.
- **Warped disk** (`--geometry warped-disk`) bends the Cartesian path to reduce magnitude cancellation.

Use `--geometry cartesian --backbone flowdec` to train the FlowDec backbone. Some `--ablation` presets also add a high-frequency reconstruction loss. See [the presets](cylindrical_audio_postfilter/jamendo_ablation.py).

For the 23.7M-parameter poster runs, add `--flowdec-match capacity`. Set `--max-updates` to 12117 for Cartesian, 12051 for cylindrical, or 20000 for disk loss.

## Score

The scoring environment adds CLAP and fwSSNR dependencies. Scoring setup may require a C compiler. Share the same checkout, audio manifest, and downloaded model assets across the two environments.

```bash
conda create -n cylindrical-audio-score python=3.11 pip git -y
conda activate cylindrical-audio-score
bash scripts/setup.sh scoring
huggingface-cli download lukewys/laion_clap 630k-audioset-best.pt   --local-dir models/clap-laion-audio

python score.py plan --name jamendo-nfe6 --released-flowdec   --checkpoints runs/small-disk-*/last.ckpt
python score.py score --name jamendo-nfe6
python score.py report --name jamendo-nfe6
```

Pass one or more checkpoint paths to compare additional runs. The scorer includes the frozen NDAC baseline, uses two noise seeds and six network evaluations per postfilter, and writes FAD × 100, SI-SDR, fwSSNR, and logSpecMSE under `jamendo-scores/plans/jamendo-nfe6/`. Use `--limit 8` when planning a small comparison. Rerun `score` to finish an interrupted comparison.

For already-rendered teacher and student audio, run `python score_audio.py clips.csv --output jamendo-scores/distillation`. The CSV columns are `clip_id,original_wav,teacher_wav,student_wav`. Each file must be ten seconds of mono audio at 48 kHz. Distillation training requires the separate implementation used for that experiment.
