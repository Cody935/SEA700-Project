"""
Angled-photo whole-plate model (SEA710 Group 3, foodcal) -- local / VS Code version of
angled_portion_n5k_colab.ipynb. Same method, same numbers; only the Colab parts are gone.

WHAT IT DOES
  1. Downloads the Nutrition5k labels + official RGB train/test split, drops 12 impossible labels.
  2. Streams the side-view videos one at a time, keeps 4 frames each, deletes the video.
  3. Trains ResNet-50 (ImageNet) -> grams, kcal, fat, carbs, protein.
  4. Tests on the official test dishes, makes the report tables/figures, saves angled_model.pt.

SETUP (once, in the VS Code terminal)
  pip install numpy pandas requests matplotlib pillow
  pip install torch torchvision          # on an NVIDIA GPU PC use the CUDA command from pytorch.org instead
  ffmpeg must be on PATH:   Windows: winget install Gyan.FFmpeg  (then restart VS Code)   Mac: brew install ffmpeg
  Check:  ffmpeg -version   and   python -c "import torch; print(torch.cuda.is_available())"

RUN
  python train_angled_model.py                  # download frames (<= 75 min), then train if a GPU is found
  python train_angled_model.py --stage download # frames only (no GPU needed). Re-run to continue where it stopped
  python train_angled_model.py --stage train    # skip the download, train on the frames already on disk
  python train_angled_model.py --quick          # small trial: 400 train dishes, 3 epochs, 10 min download
  python train_angled_model.py --allow-cpu      # train without a GPU (slow)
  python train_angled_model.py --stage train --allow-cpu --benchmark   # time a few steps, print the estimated time per epoch, exit
  python train_angled_model.py --stage train --allow-cpu --arch resnet34 --img 224 --frames-per-video 3 --init foodcal_runs\\angled_best.pt --lr 5e-5 --ema 0.995 --epochs 3 --tag ft --calibrate
      # FINE-TUNE a finished run (second pass, written to separate files; the first run's files are not touched):
      # --init FILE   start from these weights instead of ImageNet (use the same --arch/--img/--frames-per-video as the run)
      # --lr X        peak learning rate (default 3e-4; use ~5e-5 when fine-tuning)
      # --ema D       keep a moving average of the weights (D ~ 0.995); smooths the epoch-to-epoch noise
      # --tag NAME    suffix for this run's checkpoints and outputs (angled_best_NAME.pt, angled_outputs_NAME/, ...)
      # --calibrate   after training, measure the average over/under-prediction on the VALIDATION dishes and remove it
  python train_angled_model.py --stage train --allow-cpu --arch resnet18 --img 160 --frames-per-video 2 --benchmark
      # --arch NAME            resnet50 (default) | resnet34 | resnet18. Smaller = much faster on a CPU, a bit less accurate.
      # --img N                crop size in pixels (default 256). 160 is ~2.5x cheaper than 256.
      # --frames-per-video K   use K of the 4 saved frames per video for training/validation (1-4, default 4).
      #                        Frames of one video are nearly identical, so 2 loses little and halves the time.
  python train_angled_model.py --stage train --allow-cpu --arch resnet18 --img 160 --frames-per-video 2 --epochs 8 --max-hours 9
      # --epochs N      train N epochs (default 12). Pick N so that N x (minutes per epoch) fits your time.
      # --max-hours H   safety net: stops after the epoch that would run past H hours, then STILL tests, makes the
      #                 figures and saves angled_model.pt from the best epoch so far. Ctrl+C does the same.
      #                 (Stopping early leaves the learning rate un-decayed, so a planned --epochs is slightly better.)

Everything is written next to this file in  foodcal_runs/ :
  side_frames/   extracted frames (~1.5 GB, deletable after training)
  angled_ckpt.pt, angled_best.pt   training checkpoints (training resumes after you stop it)
  angled_outputs/   tables + figures for the report, plus angled_model.pt and angled_model.json
  angled_outputs.zip
Then copy  foodcal_runs/angled_model.pt  next to backend.py in app/.
"""
import argparse
import csv
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import matplotlib
matplotlib.use('Agg')                       # save figures to files; no pop-up windows
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

# ------------------------------------------------------------------------------------------------ settings
HERE = Path(__file__).resolve().parent
RUNS_DIR = str(HERE / 'foodcal_runs')
DATA_DIR = os.path.join(RUNS_DIR, 'n5k')                 # labels and split lists
FRAMES_DIR = os.path.join(RUNS_DIR, 'side_frames')       # side_frames/<dish_id>/<camera>_<k>.jpg  (kept between runs)
TMP_DIR = os.path.join(RUNS_DIR, 'side_tmp')             # videos live here only while their frames are extracted
OUT_DIR = os.path.join(RUNS_DIR, 'angled_outputs')       # tables and figures for the report
DONE_CSV = os.path.join(FRAMES_DIR, 'done.csv')          # dish_id,camera,frames  (0 = no video in the bucket)
BASE_URL = 'https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset'

# Download and frame extraction
CAMERAS = ['A', 'B', 'C', 'D']
TRAIN_CAMS_PER_DISH = 2        # train/val dishes: 2 of the 4 cameras (rotating), halves the download
TEST_CAMS_PER_DISH = 4         # test dishes: all 4 cameras, so the error can be compared per angle
FRAMES_PER_VIDEO = 4           # evenly spaced keyframes kept from each video
FRAME_SHORT_SIDE = 320         # frames are stored with this short side (pixels)
EXTRACT_MINUTES = 75           # stop starting new downloads after this long and train with what is there
WORKERS = 12                   # parallel downloads
MAX_TRAIN_DISHES = None        # e.g. 400 for a quick trial run
MAX_HOURS = None               # training time limit for this run (set with --max-hours)
INIT = None                    # weights to start from (--init); None = ImageNet weights
EMA_DECAY = None               # moving average of the weights (--ema)
CALIBRATE = False              # remove the validation bias from the predictions (--calibrate)
TAG = ''                       # suffix for this run's files (--tag), so an extra run never overwrites the first

# Training
TARGETS = ['mass_g', 'kcal', 'fat_g', 'carb_g', 'protein_g']
LOSS_W = [1.0, 1.0, 0.5, 0.5, 0.5]   # mass and kcal matter most; the macros help as extra tasks
ARCH = 'resnet50'              # resnet50 | resnet34 | resnet18 (the app reads this from the checkpoint)
FRAMES_TRAIN_PER_VIDEO = 4     # of the 4 saved frames per video, how many to use for training and validation
IMG = 256                      # training crop (pixels)
EPOCHS = 12
BATCH = 64
LR = 3e-4
WD = 1e-4
VAL_FRAC = 0.15                # share of train dishes (whole recording sessions) held out to pick the best epoch
SESSION_GAP_S = 300            # dishes scanned less than 5 minutes apart count as one recording session
SEED = 0

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
RESIZE = int(round(IMG * 1.125))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BLUE, ORANGE, GREY = '#2a6fdb', '#e8772e', '#8a8a8a'

session = requests.Session()
session.mount('https://', requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64))


# ------------------------------------------------------------------------------------------------ helpers
def fetch(rel, tries=4):
    """Download BASE_URL/rel to DATA_DIR/rel. Returns the local path, or None if the file does not exist."""
    dest = os.path.join(DATA_DIR, rel)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for k in range(tries):
        try:
            r = session.get(f'{BASE_URL}/{rel}', timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with open(dest + '.part', 'wb') as f:
                f.write(r.content)
            os.replace(dest + '.part', dest)
            return dest
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def download(rel, dest, tries=4):
    """Stream BASE_URL/rel to dest. Returns dest, or None if the file does not exist."""
    for k in range(tries):
        try:
            with session.get(f'{BASE_URL}/{rel}', stream=True, timeout=120) as r:
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                with open(dest + '.part', 'wb') as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            os.replace(dest + '.part', dest)
            return dest
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def read_metadata(path):
    """Official metadata rows: dish_id, kcal, mass, fat, carb, protein, then the ingredients (ignored here)."""
    rows = []
    with open(path, newline='') as f:
        for rec in csv.reader(f):
            if len(rec) < 6 or not rec[0].strip().startswith('dish_'):
                continue
            try:
                kcal, mass, fat, carb, prot = (float(v) for v in rec[1:6])
            except ValueError:
                continue
            rows.append(dict(dish_id=rec[0].strip(), kcal=kcal, mass_g=mass, fat_g=fat, carb_g=carb, protein_g=prot))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ step 1: labels
def step_labels():
    """Dish table with labels, official split, impossible labels dropped, session-based validation split."""
    meta = pd.concat([read_metadata(fetch(f'metadata/dish_metadata_cafe{c}.csv')) for c in (1, 2)])
    meta = meta.drop_duplicates('dish_id').set_index('dish_id')
    print(len(meta), 'dishes with labels')

    paths = {s: fetch(f'dish_ids/splits/rgb_{s}_ids.txt') for s in ('train', 'test')}
    if all(paths.values()):
        ids = {s: [l.strip() for l in open(p) if l.strip()] for s, p in paths.items()}
        split_source = 'official Nutrition5k RGB split'
    else:
        print('WARNING: official RGB split lists not found; splitting by recording session instead')
        t = meta.index.str.replace('dish_', '').astype(int).to_numpy()
        order = np.argsort(t)
        sess = np.cumsum(np.r_[0, np.diff(t[order]) > SESSION_GAP_S])
        rng = np.random.default_rng(SEED)
        test_sessions = set(rng.choice(sess.max() + 1, int(0.15 * (sess.max() + 1)), replace=False))
        is_test = np.isin(sess, list(test_sessions))
        ids = {'train': list(meta.index[order][~is_test]), 'test': list(meta.index[order][is_test])}
        split_source = 'recording sessions (official lists not found)'

    df = pd.DataFrame({'dish_id': ids['train'] + ids['test'],
                       'split': ['train'] * len(ids['train']) + ['test'] * len(ids['test'])})
    df = df[df.dish_id.isin(meta.index)].drop_duplicates('dish_id').join(meta, on='dish_id').reset_index(drop=True)

    macros = df.fat_g + df.carb_g + df.protein_g
    bad = (df.mass_g > 2000) | (df.kcal / df.mass_g.clip(lower=1) > 9.1) | (macros > 1.05 * df.mass_g) \
          | (df.mass_g < 5) | (df.kcal <= 0)
    print(f'dropped {int(bad.sum())} dishes with impossible or empty labels:')
    print(df.loc[bad, ['dish_id', 'split', 'kcal', 'mass_g', 'fat_g', 'carb_g', 'protein_g']].round(1).to_string(index=False))
    df = df[~bad].reset_index(drop=True)

    df['t'] = df.dish_id.str.replace('dish_', '').astype(np.int64)
    tr = df[df.split == 'train'].sort_values('t')
    sess = np.cumsum(np.r_[0, np.diff(tr.t.to_numpy()) > SESSION_GAP_S])
    rng = np.random.default_rng(SEED)
    val_sess, n_val = set(), 0
    for s in rng.permutation(sess.max() + 1):
        if n_val >= VAL_FRAC * len(tr):
            break
        val_sess.add(s)
        n_val += int((sess == s).sum())
    df.loc[tr.index[np.isin(sess, list(val_sess))], 'split'] = 'val'

    # Leakage check: test dishes with an identical (mass, kcal) dish in train scanned < 5 min apart
    trv, te = df[df.split != 'test'], df[df.split == 'test']
    key = lambda d: list(zip(d.mass_g.round(0), d.kcal.round(0)))
    train_by_key = {}
    for k, t in zip(key(trv), trv.t):
        train_by_key.setdefault(k, []).append(t)
    near = sum(any(abs(t - t2) < SESSION_GAP_S for t2 in train_by_key.get(k, [])) for k, t in zip(key(te), te.t))
    print(f'\nsplit: {split_source}; dishes per split:', df.split.value_counts().to_dict())
    print(f'leakage check: {near} of {len(te)} test dishes have an identical train dish scanned < 5 min apart')
    df.to_csv(os.path.join(OUT_DIR, 'dishes.csv'), index=False)
    return df, split_source


# ------------------------------------------------------------------------------------------------ step 2/3: frames
def _ffmpeg_flags():
    helptext = subprocess.run(['ffmpeg', '-hide_banner', '-h', 'full'], capture_output=True, text=True).stdout
    vfr = ['-fps_mode', 'vfr'] if '-fps_mode' in helptext else ['-vsync', 'vfr']   # newer ffmpeg renamed the option
    s = FRAME_SHORT_SIDE
    scale = f"scale='if(gt(iw,ih),-2,{s})':'if(gt(iw,ih),{s},-2)'"                  # short side -> FRAME_SHORT_SIDE
    return vfr, scale


def extract_frames(video, out_dir, cam, vfr, scale, k=FRAMES_PER_VIDEO):
    """Keep k evenly spaced frames of a video as out_dir/<cam>_<j>.jpg. Only keyframes are decoded (fast); if the
    video has fewer than k keyframes, every 10th frame is decoded instead. Returns (kept paths, mode, candidates)."""
    tmp = os.path.join(TMP_DIR, os.path.basename(out_dir) + '_' + cam + '_frames')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)

    def run(pre, vf):
        cmd = (['ffmpeg', '-nostdin', '-loglevel', 'error', '-y'] + pre + ['-i', video] + vfr
               + ['-vf', vf, '-q:v', '3', os.path.join(tmp, '%05d.jpg')])
        subprocess.run(cmd, check=False, timeout=900)
        return sorted(glob.glob(os.path.join(tmp, '*.jpg')))

    files, mode = run(['-skip_frame', 'nokey'], scale), 'keyframes'
    if len(files) < k:
        for f in files:
            os.remove(f)
        files, mode = run([], "select='not(mod(n\\,10))'," + scale), 'every 10th frame'
    keep = sorted(set(np.linspace(0, len(files) - 1, k).round().astype(int))) if files else []
    os.makedirs(out_dir, exist_ok=True)
    kept = []
    for j, i in enumerate(keep):
        dst = os.path.join(out_dir, f'{cam}_{j}.jpg')
        os.replace(files[i], dst)
        kept.append(dst)
    shutil.rmtree(tmp, ignore_errors=True)
    return kept, mode, len(files)


def step_probe(df, vfr, scale):
    """Find the side-view videos in the bucket, test extraction on one dish, estimate the download."""
    global TEST_CAMS_PER_DISH, TRAIN_CAMS_PER_DISH
    video_tmpl, size_mb, probe_dish = None, None, None
    for d in df[df.split == 'test'].dish_id.head(8):
        for ext in ('h264', 'mp4'):
            rel = f'imagery/side_angles/{d}/camera_A.{ext}'
            r = session.head(f'{BASE_URL}/{rel}', timeout=30, allow_redirects=True)
            if r.status_code == 200:
                video_tmpl = 'imagery/side_angles/{dish}/camera_{cam}.' + ext
                size_mb = int(r.headers.get('Content-Length', 0)) / 1e6
                probe_dish = d
                break
        if video_tmpl:
            break
    if video_tmpl is None:
        prefix = BASE_URL.split('storage.googleapis.com/')[1]
        bucket, folder = prefix.split('/', 1)
        lst = session.get(f'https://storage.googleapis.com/storage/v1/b/{bucket}/o',
                          params={'prefix': f'{folder}/imagery/side_angles/', 'maxResults': 20}, timeout=60)
        names = [o['name'] for o in lst.json().get('items', [])] if lst.ok else []
        raise RuntimeError('Could not find the side-view videos under the documented names. The bucket lists these '
                           f'files (first 20): {names or lst.text[:300]}. Send this message to fix video_tmpl.')
    print(f'side-view videos found: {video_tmpl}  (camera A of {probe_dish}: {size_mb:.1f} MB)')

    probe = []
    ext = video_tmpl.rsplit('.', 1)[1]
    probe_frames = os.path.join(TMP_DIR, 'probe_frames')
    shutil.rmtree(probe_frames, ignore_errors=True)
    for cam in CAMERAS:
        v = os.path.join(TMP_DIR, f'probe_{cam}.{ext}')
        p = download(video_tmpl.format(dish=probe_dish, cam=cam), v)
        if p is None:
            print(f'camera {cam}: no video for this dish')
            continue
        mb = os.path.getsize(p) / 1e6
        t1 = time.time()
        kept, mode, n = extract_frames(p, probe_frames, cam, vfr, scale)
        probe.append(dict(camera=cam, MB=round(mb, 1), frames_kept=len(kept), mode=mode, candidates=n,
                          extract_s=round(time.time() - t1, 2)))
        os.remove(p)
    probe = pd.DataFrame(probe)
    print(probe.to_string(index=False))

    shots = sorted(glob.glob(os.path.join(probe_frames, '*_0.jpg')))
    if shots:
        fig, axs = plt.subplots(1, len(shots), figsize=(4 * len(shots), 3.2))
        for ax, s in zip(np.atleast_1d(axs), shots):
            ax.imshow(Image.open(s)); ax.set_title('camera ' + os.path.basename(s)[0]); ax.axis('off')
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'probe_cameras.png'), dpi=100); plt.close(fig)

    n_test, n_rest = (df.split == 'test').sum(), (df.split != 'test').sum()
    if MAX_TRAIN_DISHES:
        n_rest = min(n_rest, MAX_TRAIN_DISHES)
    avg_mb = probe.MB.mean()
    slow = (probe['mode'] != 'keyframes').any()
    cpu_s = probe.extract_s.mean() / max(1, (os.cpu_count() or 2) if slow else WORKERS)
    n_videos = n_test * TEST_CAMS_PER_DISH + n_rest * TRAIN_CAMS_PER_DISH
    fits = int(EXTRACT_MINUTES * 60 / max(cpu_s, 0.05))
    print(f'\nplan: {n_videos} videos, about {n_videos * avg_mb / 1e3:.0f} GB to stream '
          f'(roughly {n_videos * avg_mb / 1e3 / 0.1 / 60:.0f}-{n_videos * avg_mb / 1e3 / 0.05 / 60:.0f} min at 50-100 MB/s)')
    if slow and fits < n_videos:
        TEST_CAMS_PER_DISH, TRAIN_CAMS_PER_DISH = 2, 1
        print(f'Videos have too few keyframes, so frames must be fully decoded (about {probe.extract_s.mean():.0f} s each). '
              f'Using fewer cameras per dish: test {TEST_CAMS_PER_DISH}, train {TRAIN_CAMS_PER_DISH}.')
    print(f'extraction stops starting new videos after {EXTRACT_MINUTES} min; re-running continues where it stopped')
    return video_tmpl


def cams_for(dish_id, split):
    n = TEST_CAMS_PER_DISH if split == 'test' else TRAIN_CAMS_PER_DISH
    r = int(dish_id.replace('dish_', '')) % len(CAMERAS)
    return [CAMERAS[(r + j) % len(CAMERAS)] for j in range(n)]


def step_extract(df, video_tmpl, vfr, scale):
    """Stream the side-view videos and keep a few frames of each. Resumes from done.csv."""
    done = set()
    if os.path.exists(DONE_CSV):
        for line in open(DONE_CSV):
            parts = line.strip().split(',')
            if len(parts) == 3:
                done.add((parts[0], parts[1]))
    print(f'already processed: {len(done)} videos')

    order = df.sample(frac=1, random_state=SEED)     # fixed random order: a partial run still has train, val and test
    if MAX_TRAIN_DISHES:
        keep_rest = set(order[order.split != 'test'].dish_id[:MAX_TRAIN_DISHES])
        order = order[(order.split == 'test') | order.dish_id.isin(keep_rest)]
    tasks = [(d, c) for d, s in zip(order.dish_id, order.split) for c in cams_for(d, s) if (d, c) not in done]
    print(f'{len(tasks)} videos to go')
    if not tasks:
        return

    ext = video_tmpl.rsplit('.', 1)[1]

    def work(task):
        d, c = task
        video = os.path.join(TMP_DIR, f'{d}_{c}.{ext}')
        try:
            p = download(video_tmpl.format(dish=d, cam=c), video)
        except Exception as e:
            return d, c, -1, repr(e)                  # network trouble: not marked done, retried next run
        if p is None:
            return d, c, 0, 'missing'
        try:
            kept, mode, _ = extract_frames(p, os.path.join(FRAMES_DIR, d), c, vfr, scale)
        except Exception as e:
            return d, c, -1, repr(e)
        finally:
            if os.path.exists(video):
                os.remove(video)
        return d, c, len(kept), mode

    t0 = time.time()
    deadline = t0 + EXTRACT_MINUTES * 60
    it = iter(tasks)
    running = set()
    counts = dict(ok=0, missing=0, error=0, frames=0)
    errors, n_seen, interrupted = [], 0, False
    done_f = open(DONE_CSV, 'a')
    with ThreadPoolExecutor(WORKERS) as ex:
        def submit_next():
            if time.time() > deadline:
                return False
            t = next(it, None)
            if t is None:
                return False
            running.add(ex.submit(work, t))
            return True

        for _ in range(WORKERS * 2):
            if not submit_next():
                break
        try:
            while running:
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in finished:
                    running.remove(fut)
                    d, c, n, info = fut.result()
                    n_seen += 1
                    if n < 0:
                        counts['error'] += 1
                        errors.append((d, c, info))
                    else:
                        done_f.write(f'{d},{c},{n}\n'); done_f.flush()
                        if n == 0:
                            counts['missing'] += 1
                        else:
                            counts['ok'] += 1
                            counts['frames'] += n
                    submit_next()
                    if n_seen % 250 == 0:
                        el = time.time() - t0
                        left_min = (len(tasks) - n_seen) * el / n_seen / 60
                        print(f'{n_seen}/{len(tasks)} videos | {counts} | {el / 60:.0f} min, about {left_min:.0f} min left')
        except KeyboardInterrupt:
            print('\nCtrl+C: stopping. Waiting for the videos in progress to finish (a few seconds to a minute)...')
            for f in running:
                f.cancel()
            ex.shutdown(wait=True, cancel_futures=True)
            interrupted = True
    done_f.close()

    if interrupted:
        print('Stopped by you. Progress is saved: run the same command again to continue.')
        return
    left = len(tasks) - n_seen
    print(f'\nfinished in {(time.time() - t0) / 60:.0f} min: {counts}')
    if errors:
        print(f'{len(errors)} videos failed (they are retried on the next run), e.g.', errors[:3])
    if left > 0:
        print(f'Stopped at the {EXTRACT_MINUTES}-minute limit with {left} videos left. Training uses what is there; '
              'run the script again later to fetch more.')


def frame_table(df):
    """Table of all extracted frames with their dish labels."""
    rows = [(p, os.path.basename(os.path.dirname(p)), os.path.basename(p)[0])
            for p in glob.glob(os.path.join(FRAMES_DIR, 'dish_*', '*.jpg'))]
    fr = pd.DataFrame(rows, columns=['path', 'dish_id', 'camera'])
    fr = fr.merge(df[['dish_id', 'split'] + TARGETS], on='dish_id').sort_values(['dish_id', 'path']).reset_index(drop=True)
    print(fr.groupby('split').agg(frames=('path', 'size'), dishes=('dish_id', 'nunique')).to_string())
    print('\nframes per camera:\n', fr.groupby(['split', 'camera']).size().unstack(fill_value=0).to_string())
    n_tr, n_te = (fr.split == 'train').sum(), (fr.split == 'test').sum()
    if not (n_tr > 500 and n_te > 100):
        raise RuntimeError('Too few frames to train on: run the download stage again (it resumes) or raise EXTRACT_MINUTES.')

    ex_dish = fr[fr.split == 'test'].groupby('dish_id').camera.nunique().idxmax()
    shots = fr[fr.dish_id == ex_dish].groupby('camera').path.first()
    fig, axs = plt.subplots(1, len(shots), figsize=(3.6 * len(shots), 3.0))
    for ax, (cam, p) in zip(np.atleast_1d(axs), shots.items()):
        ax.imshow(Image.open(p)); ax.set_title(f'camera {cam}', fontsize=10); ax.axis('off')
    lab = df.set_index('dish_id').loc[ex_dish]
    fig.suptitle(f'Nutrition5k side views of one test dish ({lab.mass_g:.0f} g, {lab.kcal:.0f} kcal)', x=0.01, ha='left')
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig_side_views.png'), dpi=150, bbox_inches='tight'); plt.close(fig)
    return fr


# ------------------------------------------------------------------------------------------------ step 4: train
class Frames(torch.utils.data.Dataset):
    """One row per frame: image -> standardised log1p targets."""

    def __init__(self, frames, tf, y_mu, y_sd):
        self.paths = frames.path.tolist()
        self.y = ((np.log1p(frames[TARGETS].to_numpy()) - y_mu) / y_sd).astype(np.float32)
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im.convert('RGB'))
        return x, torch.from_numpy(self.y[i])


def make_tf(train):
    if train:
        return T.Compose([T.RandomResizedCrop(IMG, scale=(0.7, 1.0), ratio=(0.75, 1.333)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.25, 0.25, 0.2, 0.03), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize(RESIZE), T.CenterCrop(IMG), T.ToTensor(), T.Normalize(MEAN, STD)])


def make_loader(frames, train, y_mu, y_sd):
    nw = min(4 if DEVICE == 'cuda' else 2, os.cpu_count() or 2)    # on a CPU the cores are needed for the maths
    return torch.utils.data.DataLoader(Frames(frames, make_tf(train), y_mu, y_sd), batch_size=BATCH, shuffle=train,
                                       num_workers=nw, pin_memory=DEVICE == 'cuda', drop_last=train,
                                       persistent_workers=train and nw > 0)


def build_model(pretrained=True):
    """Must match AngledPortionModel in backend.py (it rebuilds torchvision.models.<arch> with the same head)."""
    w = torchvision.models.get_model_weights(ARCH).DEFAULT if pretrained else None
    m = getattr(torchvision.models, ARCH)(weights=w)
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, len(TARGETS)))
    return m


@torch.no_grad()
def predict_log(model, frames, y_mu, y_sd):
    """Per-frame predictions in log1p units (one row per frame, one column per target)."""
    model.eval()
    out = []
    for x, _ in make_loader(frames, False, y_mu, y_sd):
        with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
            out.append(model(x.to(DEVICE, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out) * y_sd + y_mu


def per_dish(frames, P):
    """Average the per-frame log predictions of each dish."""
    t = frames[['dish_id']].copy()
    t[TARGETS] = P
    return t.groupby('dish_id')[TARGETS].mean()


def median_ape(true, pred):
    return float(np.median(np.abs(pred - true) / true) * 100)


def step_train(df, fr, benchmark=False):
    if FRAMES_TRAIN_PER_VIDEO < 4:           # keep evenly spaced frames of each video for training and validation
        keep = {1: (1,), 2: (0, 2), 3: (0, 1, 3)}[FRAMES_TRAIN_PER_VIDEO]
        j = fr.path.map(lambda q: int(os.path.splitext(os.path.basename(q))[0].split('_')[1]))
        fr = fr[(fr.split == 'test') | j.isin(keep)].reset_index(drop=True)
        print(f'using {FRAMES_TRAIN_PER_VIDEO} frame(s) per video for training/validation: '
              f'{(fr.split == "train").sum()} train, {(fr.split == "val").sum()} val frames')
    fit_dishes = fr[fr.split == 'train'].drop_duplicates('dish_id')
    y_mu = np.log1p(fit_dishes[TARGETS].to_numpy()).mean(0)
    y_sd = np.log1p(fit_dishes[TARGETS].to_numpy()).std(0)

    w = torch.tensor(LOSS_W, device=DEVICE)
    train_dl = make_loader(fr[fr.split == 'train'], True, y_mu, y_sd)
    val_fr = fr[fr.split == 'val']
    model = build_model(pretrained=not INIT).to(DEVICE)
    if INIT:
        obj = torch.load(INIT, map_location=DEVICE, weights_only=False)
        sd = obj['state_dict'] if isinstance(obj, dict) and 'state_dict' in obj else obj
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        print(f'starting from the weights in {INIT}')
    ema = None
    if EMA_DECAY:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(train_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE == 'cuda')
    ckpt = os.path.join(RUNS_DIR, f'angled{TAG}_ckpt.pt')
    best_path = os.path.join(RUNS_DIR, f'angled{TAG}_best.pt')
    run_key = dict(n_train=len(train_dl.dataset), targets=TARGETS, img=IMG, epochs=EPOCHS, batch=BATCH, lr=LR, arch=ARCH,
                   init=os.path.basename(INIT) if INIT else None, ema=EMA_DECAY)

    if benchmark:
        model.train()
        it = iter(train_dl)
        times = []
        for i in range(6):
            t0 = time.time()
            x, y = next(it)
            p = model(x.to(DEVICE))
            loss = (F.smooth_l1_loss(p.float(), y.to(DEVICE), reduction='none') * w).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            times.append(time.time() - t0)
        step_s = float(np.mean(times[2:]))                    # skip the first, slower steps
        n_val_batches = len(val_fr) / BATCH
        per_epoch = (step_s * len(train_dl) + step_s / 3 * n_val_batches) / 60   # forward-only is ~1/3 of a train step
        print(f'\nbenchmark: {step_s:.1f} s per batch of {BATCH}, {len(train_dl)} batches per epoch')
        print(f'estimated time per epoch about {per_epoch:.0f} min (including validation); '
              f'{EPOCHS} epochs would take about {per_epoch * EPOCHS / 60:.1f} h')
        sys.exit(0)

    start, best, history = 0, float('inf'), []
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        if ck.get('run_key') == run_key:
            model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
            scaler.load_state_dict(ck['scaler'])
            if ema is not None and ck.get('ema'):
                ema.load_state_dict(ck['ema'])
            start, best, history = ck['epoch'] + 1, ck['best'], ck['history']
            print(f'resuming after epoch {start} (best validation score so far {best:.1f})')
        else:
            print('a checkpoint from a different run (other frames or settings) exists; starting fresh')

    truth_all = df.set_index('dish_id')

    def val_scores(m):
        """Validation median error and median signed bias (%) of mass and kcal, per dish (frames averaged)."""
        pv = per_dish(val_fr, predict_log(m, val_fr, y_mu, y_sd))
        truth = truth_all.loc[pv.index]
        out = []
        for t in ('mass_g', 'kcal'):
            tr, pr = truth[t].to_numpy(), np.expm1(pv[t].to_numpy())
            out += [median_ape(tr, pr), float(np.median((pr - tr) / tr) * 100)]
        return out                                      # mass error, mass bias, kcal error, kcal bias

    if INIT and start == 0:                             # the starting weights set the score to beat
        m_ape, m_bias, k_ape, k_bias = val_scores(model)
        best = (m_ape + k_ape) / 2
        torch.save(model.state_dict(), best_path)
        print(f'start weights: validation median error mass {m_ape:.1f}%, kcal {k_ape:.1f}% | '
              f'median bias mass {m_bias:+.1f}%, kcal {k_bias:+.1f}% (the score to beat)')

    run_start, stopped = time.time(), None
    try:
        for epoch in range(start, EPOCHS):
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            for x, y in train_dl:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                    p = model(x)
                loss = (F.smooth_l1_loss(p.float(), y, reduction='none') * w).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update(); sched.step()
                if ema is not None:
                    ema.update_parameters(model)
                tot, n = tot + loss.item() * len(x), n + len(x)
            eval_m = ema.module if ema is not None else model
            m_ape, m_bias, k_ape, k_bias = val_scores(eval_m)
            score = (m_ape + k_ape) / 2
            history.append(dict(epoch=epoch + 1, train_loss=tot / n, val_mass_ape=m_ape, val_kcal_ape=k_ape,
                                val_mass_bias=m_bias, val_kcal_bias=k_bias, minutes=(time.time() - t0) / 60))
            flag = ''
            if score < best:
                best, flag = score, '  <- best'
                torch.save(eval_m.state_dict(), best_path)
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict() if ema is not None else None,
                            opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                            epoch=epoch, best=best, history=history, run_key=run_key), ckpt)
            print(f'epoch {epoch + 1}/{EPOCHS}: loss {tot / n:.3f} | validation median error: mass {m_ape:.1f}%, '
                  f'kcal {k_ape:.1f}% | bias mass {m_bias:+.1f}%, kcal {k_bias:+.1f}% | {(time.time() - t0) / 60:.1f} min{flag}')
            ep_s = time.time() - t0
            used = time.time() - run_start
            if epoch + 1 < EPOCHS:
                print(f'   time used this run: {used / 3600:.1f} h; about {ep_s * (EPOCHS - epoch - 1) / 3600:.1f} h left for the planned epochs')
                if MAX_HOURS and used + ep_s * 1.05 > MAX_HOURS * 3600:
                    stopped = f'time limit of {MAX_HOURS} h (next epoch would not fit)'
                    break
    except KeyboardInterrupt:
        stopped = 'Ctrl+C'
    if stopped:
        print(f'\nSTOPPED EARLY by {stopped} after {len(history)} of {EPOCHS} epochs. '
              'Using the best epoch so far for the test and the saved model. Re-run the same command to continue training.')

    if not os.path.exists(best_path):
        sys.exit('No epoch finished, so there is no model yet. Run again (it resumes) or use fewer epochs.')
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, 'training_history.csv'), index=False)
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    print('loaded the best epoch (lowest validation error)')
    if CALIBRATE:                                        # remove the average over/under-prediction measured on VALIDATION dishes
        pv = per_dish(val_fr, predict_log(model, val_fr, y_mu, y_sd))
        true_log = np.log1p(truth_all.loc[pv.index][TARGETS].to_numpy())
        b = np.median(pv[TARGETS].to_numpy() - true_log, axis=0)
        y_mu = y_mu - b
        print('calibration (from validation dishes only): predictions are multiplied by about '
              + ', '.join(f'{t} x{np.exp(-bi):.2f}' for t, bi in zip(TARGETS, b)) + ' (x1.00 = no bias on validation)')
    return model, y_mu, y_sd, history


# ------------------------------------------------------------------------------------------------ step 5: test
def scores(true, pred):
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    ok = np.isfinite(true) & np.isfinite(pred) & (true > 0)      # skip dishes a method could not measure
    true, pred = true[ok], pred[ok]
    e = pred - true
    ape = np.abs(e) / true
    return dict(n=len(true), MAE=float(np.abs(e).mean()), median_APE_pct=float(np.median(ape) * 100),
                within_20_pct=float((ape <= 0.2).mean() * 100), median_bias_pct=float(np.median(e / true) * 100))


def find_v2_csv():
    """Per-dish results of the overhead portion models (v2), for the same-dish comparison. Optional."""
    zp = os.path.join(RUNS_DIR, 'portion_outputs.zip')
    if os.path.exists(zp):
        with zipfile.ZipFile(zp) as zf:
            member = next((n for n in zf.namelist() if n.endswith('portion_results_per_dish.csv')), None)
            if member:
                return pd.read_csv(zf.open(member))
    for p in (os.path.join(RUNS_DIR, 'portion_results_per_dish.csv'),
              str(HERE.parent / 'results' / 'portion_v2_results' / 'portion_results_per_dish.csv'),
              str(HERE / 'results' / 'portion_v2_results' / 'portion_results_per_dish.csv')):
        if os.path.exists(p):
            return pd.read_csv(p)
    return None


def step_test(df, fr, model, y_mu, y_sd, split_source):
    test_fr = fr[fr.split == 'test'].reset_index(drop=True)
    P = predict_log(model, test_fr, y_mu, y_sd)
    pf = test_fr[['path', 'dish_id', 'camera'] + TARGETS].copy()
    for j, t in enumerate(TARGETS):
        pf['pred_' + t] = np.expm1(P[:, j])
    pd_ = np.expm1(per_dish(test_fr, P))
    truth = df.set_index('dish_id').loc[pd_.index]
    train_med = df[df.split == 'train'][TARGETS].median()

    rows = []
    for tgt, unit in (('mass_g', 'g'), ('kcal', 'kcal')):
        rows.append(dict(target=tgt, method='angled model, single photo', unit=unit,
                         **scores(pf[tgt].to_numpy(), pf['pred_' + tgt].to_numpy())))
        rows.append(dict(target=tgt, method='angled model, all frames of the dish averaged', unit=unit,
                         **scores(truth[tgt].to_numpy(), pd_[tgt].to_numpy())))
        rows.append(dict(target=tgt, method='baseline: every dish = train median', unit=unit,
                         **scores(truth[tgt].to_numpy(), np.full(len(truth), train_med[tgt]))))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, 'angled_results_summary.csv'), index=False)
    print(f'Test set: {len(truth)} dishes, {len(pf)} frames ({split_source})\n')
    print(res.round(1).to_string(index=False))

    macro = pd.DataFrame([dict(target=t, MAE_single_photo_g=float(np.abs(pf['pred_' + t] - pf[t]).mean()),
                               MAE_dish_avg_g=float(np.abs(pd_[t] - truth[t]).mean()),
                               MAE_baseline_g=float(np.abs(train_med[t] - truth[t]).mean()))
                          for t in ('fat_g', 'carb_g', 'protein_g')])
    print('\nfat, carbs, protein (mean absolute error, grams):\n', macro.round(1).to_string(index=False))

    cam = pd.DataFrame([dict(camera=c, frames=int((pf.camera == c).sum()),
                             mass_median_APE_pct=median_ape(g.mass_g.to_numpy(), g.pred_mass_g.to_numpy()),
                             kcal_median_APE_pct=median_ape(g.kcal.to_numpy(), g.pred_kcal.to_numpy()))
                        for c, g in pf.groupby('camera')])
    print('\nsingle photo, by camera:\n', cam.round(1).to_string(index=False))

    pf.to_csv(os.path.join(OUT_DIR, 'test_predictions_per_frame.csv'), index=False)
    pd_.add_prefix('pred_').join(truth[TARGETS]).to_csv(os.path.join(OUT_DIR, 'test_predictions_per_dish.csv'))
    macro.to_csv(os.path.join(OUT_DIR, 'angled_results_macros.csv'), index=False)
    cam.to_csv(os.path.join(OUT_DIR, 'angled_results_per_camera.csv'), index=False)

    v2 = find_v2_csv()
    if v2 is None:
        print('\n(portion_results_per_dish.csv of the overhead models was not found, so no comparison with them)')
    else:
        v2 = v2[v2.split == 'test'].set_index('dish_id')
        common = sorted(set(v2.index) & set(pd_.index))
        print(f'\nSame dishes, different photos: {len(common)} dishes are in both test sets')
        if len(common) >= 30:
            t, v, a = truth.loc[common], v2.loc[common], pd_.loc[common]
            pfc = pf[pf.dish_id.isin(common)]
            comp_rows = []
            for tgt in ('mass_g', 'kcal'):
                pre = 'pred_mass_g_' if tgt == 'mass_g' else 'pred_kcal_'
                cands = [('overhead: area model', v[pre + 'groups']),
                         ('overhead: volume from predicted height', v[pre + 'vol_pred']),
                         ('overhead: volume from measured height', v[pre + 'vol_true']),
                         ('angled: single photo', None), ('angled: all frames averaged', a[tgt])]
                for name, pred in cands:
                    if pred is None:
                        s = scores(pfc[tgt].to_numpy(), pfc['pred_' + tgt].to_numpy())
                    else:
                        s = scores(t[tgt].to_numpy(), pred.to_numpy())
                    comp_rows.append(dict(target=tgt, method=name, **s))
            comp = pd.DataFrame(comp_rows)
            comp.to_csv(os.path.join(OUT_DIR, 'comparison_overhead_vs_angled.csv'), index=False)
            print(comp.round(1).to_string(index=False))
        else:
            print('too few shared dishes for a fair comparison')
    return pf, pd_, truth, res, cam


def step_figures(pf, pd_, truth, res, cam, history):
    plain = mticker.FuncFormatter(lambda v, _: f'{v:g}')

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (tgt, label) in zip(axs, (('mass_g', 'grams'), ('kcal', 'kcal'))):
        ax.scatter(pf[tgt], pf['pred_' + tgt], s=5, color=GREY, alpha=0.25, label='single photo', linewidths=0)
        ax.scatter(truth[tgt], pd_[tgt], s=9, color=BLUE, alpha=0.8, label='dish (frames averaged)', linewidths=0)
        lo, hi = max(1, min(truth[tgt].min(), pd_[tgt].min())), max(truth[tgt].max(), pd_[tgt].max()) * 1.1
        ax.plot([lo, hi], [lo, hi], '--', color='#333', lw=1)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            axis.set_major_formatter(plain); axis.set_minor_formatter(mticker.NullFormatter())
        r = res[res.target == tgt].set_index('method')
        ax.set_title(f'{label}: median error {r.loc["angled model, single photo", "median_APE_pct"]:.0f}% (single photo), '
                     f'{r.loc["angled model, all frames of the dish averaged", "median_APE_pct"]:.0f}% (dish)', fontsize=9.5)
        ax.set_xlabel(f'true {label}'); ax.set_ylabel(f'predicted {label}'); ax.grid(alpha=0.25)
    axs[0].legend(loc='upper left', fontsize=8, frameon=False)
    fig.suptitle('Angled-photo model on the Nutrition5k test dishes (log scale; dashed line = perfect)', x=0.01, ha='left')
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig_angled_scatter.png'), dpi=150, bbox_inches='tight'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(cam))
    ax.bar(x - 0.2, cam.mass_median_APE_pct, 0.38, color=BLUE, label='grams')
    ax.bar(x + 0.2, cam.kcal_median_APE_pct, 0.38, color=ORANGE, label='kcal')
    base = res[res.method.str.startswith('baseline')].set_index('target').median_APE_pct
    ax.axhline(base['mass_g'], color=BLUE, ls='--', lw=1, label='baseline (average dish), grams')
    ax.axhline(base['kcal'], color=ORANGE, ls='--', lw=1, label='baseline (average dish), kcal')
    ax.set_xticks(x, [f'camera {c}' for c in cam.camera]); ax.set_ylabel('median error (%)')
    ax.set_ylim(0, 1.15 * max(base.max(), cam[['mass_median_APE_pct', 'kcal_median_APE_pct']].to_numpy().max()))
    ax.legend(fontsize=8, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis='y', alpha=0.25); ax.set_title('Single-photo error by side camera', fontsize=10, loc='left')
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig_angled_per_camera.png'), dpi=150, bbox_inches='tight'); plt.close(fig)

    ex = pf.sample(8, random_state=SEED)
    fig, axs = plt.subplots(2, 4, figsize=(14, 7.6), constrained_layout=True)
    for ax, (_, r) in zip(axs.ravel(), ex.iterrows()):
        ax.imshow(Image.open(r.path)); ax.axis('off')
        ax.set_title(f'camera {r.camera}\ntrue {r.mass_g:.0f} g, {r.kcal:.0f} kcal\n'
                     f'predicted {r.pred_mass_g:.0f} g, {r.pred_kcal:.0f} kcal', fontsize=9)
    fig.suptitle('Random test photos (not seen in training)', x=0.01, ha='left')
    plt.savefig(os.path.join(OUT_DIR, 'fig_angled_examples.png'), dpi=130, bbox_inches='tight'); plt.close(fig)

    h = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(h.epoch, h.val_mass_ape, color=BLUE, marker='o', ms=3, label='grams')
    ax.plot(h.epoch, h.val_kcal_ape, color=ORANGE, marker='o', ms=3, label='kcal')
    ax.set_xlabel('epoch'); ax.set_ylabel('validation median error (%)'); ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False); ax.set_title('Validation error during training', fontsize=10, loc='left')
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig_angled_training.png'), dpi=150, bbox_inches='tight'); plt.close(fig)


# ------------------------------------------------------------------------------------------------ step 6: save
def step_save(df, fr, model, y_mu, y_sd, pf, pd_, truth, res, cam, split_source):
    def pick(target, method):
        return res[(res.target == target) & (res.method == method)].iloc[0]

    single, avg = 'angled model, single photo', 'angled model, all frames of the dish averaged'
    base = 'baseline: every dish = train median'
    test = dict(
        dishes=int(len(truth)), frames=int(len(pf)), split=split_source,
        single_photo=dict(mass_median_ape_pct=round(pick('mass_g', single).median_APE_pct, 1),
                          kcal_median_ape_pct=round(pick('kcal', single).median_APE_pct, 1),
                          mass_mae_g=round(pick('mass_g', single).MAE, 1), kcal_mae=round(pick('kcal', single).MAE, 1)),
        dish_average=dict(mass_median_ape_pct=round(pick('mass_g', avg).median_APE_pct, 1),
                          kcal_median_ape_pct=round(pick('kcal', avg).median_APE_pct, 1),
                          mass_mae_g=round(pick('mass_g', avg).MAE, 1), kcal_mae=round(pick('kcal', avg).MAE, 1)),
        baseline_median=dict(mass_median_ape_pct=round(pick('mass_g', base).median_APE_pct, 1),
                             kcal_median_ape_pct=round(pick('kcal', base).median_APE_pct, 1)),
        per_camera=cam.round(1).to_dict(orient='records'),
    )
    info = dict(model=f'{ARCH} (ImageNet), multi-task regression of log1p values', targets=TARGETS, img=IMG,
                resize=RESIZE, train_dishes=int(fr[fr.split == 'train'].dish_id.nunique()),
                train_frames=int((fr.split == 'train').sum()), frames_per_video_used=FRAMES_TRAIN_PER_VIDEO, epochs=EPOCHS, test=test)
    ck = dict(arch=ARCH, img=IMG, resize=RESIZE, mean=MEAN, std=STD, targets=TARGETS,
              y_mu=y_mu.tolist(), y_sd=y_sd.tolist(), test=test,
              state_dict={k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()})
    pt = os.path.join(OUT_DIR, 'angled_model.pt')
    torch.save(ck, pt)
    json.dump(info, open(os.path.join(OUT_DIR, 'angled_model.json'), 'w'), indent=2)
    print(json.dumps(test, indent=2)[:1500])

    zpath = os.path.join(RUNS_DIR, f'angled_outputs{TAG}.zip')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in glob.glob(os.path.join(OUT_DIR, '*')):
            if not p.endswith('.pt'):
                zf.write(p, os.path.basename(p))
    shutil.copy(pt, os.path.join(RUNS_DIR, f'angled_model{TAG}.pt'))
    shutil.copy(os.path.join(OUT_DIR, 'angled_model.json'), os.path.join(RUNS_DIR, f'angled_model{TAG}.json'))
    print(f'\nsaved in {RUNS_DIR}:\n  angled_model{TAG}.pt   -> copy next to backend.py in app/ (as angled_model.pt)\n'
          f'  angled_model{TAG}.json\n  angled_outputs{TAG}.zip -> tables and figures for the report')


# ------------------------------------------------------------------------------------------------ main
def main():
    global EXTRACT_MINUTES, EPOCHS, MAX_TRAIN_DISHES, MAX_HOURS, ARCH, IMG, RESIZE, FRAMES_TRAIN_PER_VIDEO
    global INIT, EMA_DECAY, CALIBRATE, TAG, LR, OUT_DIR
    ap = argparse.ArgumentParser(description='Train the angled-photo whole-plate model (local version).')
    ap.add_argument('--stage', choices=['all', 'download', 'train'], default='all',
                    help='download = fetch frames only; train = use frames already on disk; all = both (default)')
    ap.add_argument('--quick', action='store_true', help='trial run: 400 train dishes, 3 epochs, 10 minute download')
    ap.add_argument('--allow-cpu', action='store_true', help='train even without a GPU (very slow)')
    ap.add_argument('--epochs', type=int, help='number of training epochs (default 12)')
    ap.add_argument('--max-hours', type=float, help='stop training after the epoch that would pass this many hours, '
                    'then still test and save the best epoch so far')
    ap.add_argument('--arch', choices=['resnet50', 'resnet34', 'resnet18'], help='network (default resnet50)')
    ap.add_argument('--img', type=int, help='crop size in pixels (default 256)')
    ap.add_argument('--frames-per-video', type=int, choices=[1, 2, 3, 4], help='frames per video used for training (default 4)')
    ap.add_argument('--init', help='start from these weights (e.g. foodcal_runs\\angled_best.pt) instead of ImageNet')
    ap.add_argument('--lr', type=float, help='peak learning rate (default 3e-4; ~5e-5 for fine-tuning)')
    ap.add_argument('--ema', type=float, help='moving-average decay for the weights, e.g. 0.995')
    ap.add_argument('--tag', default='', help='suffix for this run\'s files so the first run is not overwritten, e.g. ft')
    ap.add_argument('--calibrate', action='store_true', help='remove the validation bias from the predictions')
    ap.add_argument('--benchmark', action='store_true', help='time a few training steps, print the estimate, and exit')
    args = ap.parse_args()
    if args.quick:
        MAX_TRAIN_DISHES, EPOCHS, EXTRACT_MINUTES = 400, 3, 10
    if args.epochs:
        EPOCHS = args.epochs
    MAX_HOURS = args.max_hours
    INIT, EMA_DECAY, CALIBRATE = args.init, args.ema, args.calibrate
    TAG = ('_' + args.tag.lstrip('_')) if args.tag else ''
    OUT_DIR = os.path.join(RUNS_DIR, 'angled_outputs' + TAG)
    if args.lr:
        LR = args.lr
    if INIT and not os.path.exists(INIT):
        sys.exit(f'--init file not found: {INIT}')
    if args.arch:
        ARCH = args.arch
    if args.img:
        IMG = args.img
        RESIZE = int(round(IMG * 1.125))
    if args.frames_per_video:
        FRAMES_TRAIN_PER_VIDEO = args.frames_per_video

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    for d in (RUNS_DIR, DATA_DIR, FRAMES_DIR, TMP_DIR, OUT_DIR):
        os.makedirs(d, exist_ok=True)
    print('torch', torch.__version__, '| device:', DEVICE, '| folder:', RUNS_DIR)
    print(f'model: {ARCH}, {IMG}px, {FRAMES_TRAIN_PER_VIDEO} frame(s) per video, {EPOCHS} epochs, lr {LR}'
          + (f', start from {INIT}' if INIT else '') + (f', ema {EMA_DECAY}' if EMA_DECAY else '')
          + (', calibrate' if CALIBRATE else '') + (f', files tagged {TAG}' if TAG else ''))

    df, split_source = step_labels()

    if args.stage in ('all', 'download'):
        if not shutil.which('ffmpeg'):
            sys.exit('ffmpeg is not on PATH. Windows: winget install Gyan.FFmpeg, then restart VS Code. '
                     'Mac: brew install ffmpeg.')
        vfr, scale = _ffmpeg_flags()
        video_tmpl = step_probe(df, vfr, scale)
        step_extract(df, video_tmpl, vfr, scale)
        if args.stage == 'download':
            print('\nDownload stage done. Run again with --stage train (or without --stage) to train.')
            return

    fr = frame_table(df)
    if DEVICE == 'cpu' and not args.allow_cpu:
        sys.exit('\nNo GPU found, so training stops here. The frames are saved in '
                 f'{FRAMES_DIR}. Run on a PC with an NVIDIA GPU (install the CUDA build of PyTorch), '
                 'or add --allow-cpu for a tiny trial.')
    model, y_mu, y_sd, history = step_train(df, fr, benchmark=args.benchmark)
    pf, pd_, truth, res, cam = step_test(df, fr, model, y_mu, y_sd, split_source)
    step_figures(pf, pd_, truth, res, cam, history)
    step_save(df, fr, model, y_mu, y_sd, pf, pd_, truth, res, cam, split_source)


if __name__ == '__main__':          # required on Windows: DataLoader workers re-import this file
    main()
