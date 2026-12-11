"""EPFL P300 reproduction using the authors' EEGNet and preprocessing order."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import subprocess
import time

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, resample
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'external' / 'NPP_Attack'))
from models import LoadModel
from methods import pulse_noise
from utils.pytorch_utils import init_weights

SUBJECTS = [1, 2, 3, 4, 6, 7, 8, 9]
CONFIG = {'amplitude_ratio': .005, 'frequency_hz': 5, 'duty_cycle': .1,
          'poison_ratio': .05, 'epochs': 200, 'batch_size': 128,
          'lr': .01, 'weight_decay': .0005, 'target': 1,
          'preprocessing': 'author order: rereference, inject, filter, epoch, resample, clip, subject zscore; process=none'}


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def preprocess():
    cache = ROOT / 'data' / 'epfl' / 'processed'
    cache.mkdir(exist_ok=True)
    for subject in SUBJECTS:
        target = cache / f's{subject}.npz'
        metadata = target.with_suffix('.json')
        if target.exists() and metadata.exists():
            saved = json.loads(metadata.read_text())
            if saved['config'] != CONFIG:
                raise ValueError(f'Preprocessing configuration mismatch: {target}')
            if hashlib.file_digest(target.open('rb'), 'sha256').hexdigest() != saved['sha256']:
                raise ValueError(f'Cached data hash mismatch: {target}')
            continue
        clean, triggered, labels, audit = [], [], [], []
        files = sorted((cache.parent / f'subject{subject}').rglob('*.mat'))
        sessions = {f'session{i}': sum(file.parent.name == f'session{i}' for file in files) for i in range(1, 5)}
        if len(files) != 24 or set(sessions.values()) != {6}:
            raise FileNotFoundError(f'Incomplete raw data for subject {subject}: {sessions}')
        for file in files:
            raw = loadmat(file)
            signal = (raw['data'][:-2] - np.mean(raw['data'][[6, 23]], axis=0)).T
            if signal.shape[1] != 32 or not np.isfinite(signal).all():
                raise ValueError(f'Invalid channels or values in {file}')
            events = raw['events']
            starts = ((events[:, 3] - events[0, 3]) * 3600 +
                      (events[:, 4] - events[0, 4]) * 60 + events[:, 5] - events[0, 5] + .4) * 2048
            starts = starts.astype(int)
            y = (raw['stimuli'].ravel() == raw['target'].squeeze()).astype(np.int64)
            assert len(starts) == len(y)
            amplitude = float(np.mean(np.std(signal, axis=0)) * CONFIG['amplitude_ratio'])
            pattern = pulse_noise((1, 32, int(.4 * 2048)), 5, 2048, .1).squeeze().T * amplitude
            poisoned = signal.copy()
            for start in starts:
                if start < 0 or start + 2048 > len(signal):
                    raise ValueError(f'Invalid epoch in {file}: {start}')
                poisoned[start:start + len(pattern)] += pattern
            b, a = butter(3, np.array([1., 40.]) / 1024, btype='bandpass')
            for recording, output in [(signal, clean), (poisoned, triggered)]:
                filtered = filtfilt(b, a, recording, axis=0)
                output.extend(resample(filtered[start:start + 2048], 128).T for start in starts)
            labels.extend(y.tolist())
            audit.append({'file': str(file.relative_to(ROOT)), 'trials': len(y), 'target_trials': int(y.sum()),
                          'raw_shape': list(raw['data'].shape), 'amplitude': amplitude})
        arrays = []
        for samples in [clean, triggered]:
            x = np.clip(np.asarray(samples), -10, 10)
            x = (x - x.mean()) / x.std()
            arrays.append(x[:, None].astype(np.float32))
        assert arrays[0].shape == arrays[1].shape == (len(labels), 1, 32, 128)
        temporary = cache / f's{subject}.tmp.npz'
        np.savez_compressed(temporary, clean=arrays[0], triggered=arrays[1], y=np.asarray(labels))
        temporary.replace(target)
        write_json(target.with_suffix('.json'), {'config': CONFIG, 'files': audit,
                    'sha256': hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()})
        print(f'preprocessed subject {subject}: {len(labels)} trials', flush=True)


def evaluate(model, clean, triggered, y, device='cpu'):
    predictions = []
    with torch.no_grad():
        for samples in [clean, triggered]:
            predictions.append(torch.cat([model(batch.to(device)).argmax(1).cpu() for batch in samples.split(128)]).numpy())
    pred, changed = predictions
    eligible = y != 1
    correct = eligible & (pred == y)
    numerator = int(np.sum((changed == 1) & eligible))
    correct_numerator = int(np.sum((changed == 1) & correct))
    return {'bca': float(np.mean([np.mean(pred[y == label] == label) for label in [0, 1]])),
            'asr_all': numerator / int(eligible.sum()), 'asr_all_numerator': numerator,
            'asr_all_denominator': int(eligible.sum()),
            'asr_correct': correct_numerator / int(correct.sum()) if correct.any() else None,
            'asr_correct_numerator': correct_numerator, 'asr_correct_denominator': int(correct.sum())}, predictions


def fit(x, y, clean, triggered, test_y, folder, initialization_seed, device='cpu'):
    random.seed(initialization_seed)
    np.random.seed(initialization_seed)
    torch.manual_seed(initialization_seed)
    model = LoadModel('EEGNet', 2, 32, 128).to(device)
    model.apply(init_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.0005)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y).long()), batch_size=128, shuffle=True)
    start = time.perf_counter()
    with (folder / 'train.jsonl').open('w', encoding='utf-8') as log:
        for epoch in range(200):
            lr = .01 * (.01 if epoch + 1 >= 150 else .1 if epoch + 1 >= 50 else 1)
            for group in optimizer.param_groups:
                group['lr'] = lr
            model.train()
            losses = []
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                model.MaxNormConstraint()
                losses.append(loss.item())
            log.write(json.dumps({'epoch': epoch + 1, 'mean_batch_loss': float(np.mean(losses)), 'lr': lr}) + '\n')
            log.flush()
            if (epoch + 1) % 20 == 0:
                print(f'{folder.name} epoch {epoch + 1}/200 elapsed {time.perf_counter()-start:.1f}s', flush=True)
    model.eval()
    metrics, predictions = evaluate(model, torch.from_numpy(clean), torch.from_numpy(triggered), test_y, device)
    torch.save(model.cpu().state_dict(), folder / 'model.pt')
    np.savez_compressed(folder / 'predictions.npz', y=test_y, clean=predictions[0], triggered=predictions[1])
    metrics['elapsed_seconds'] = time.perf_counter() - start
    write_json(folder / 'metrics.json', metrics)
    return metrics


def run(seed, fold, data, device='cpu'):
    result_group = 'GPU完整复现' if device == 'cuda' else 'CPU首轮'
    folder = ROOT / '01_EEG后门_NPP_TNSRE2023' / '结果' / result_group / f'seed_{seed}_fold_{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)
    order = rng.permutation(8)
    poison_subject, test_subject = SUBJECTS[order[0]], SUBJECTS[order[fold]]
    training = [s for s in SUBJECTS if s not in [poison_subject, test_subject]]
    assert len(training) == 6 and poison_subject != test_subject
    x, y, selection = [], [], {}
    for subject in training:
        labels = data[subject]['y']
        groups = [np.where(labels == label)[0] for label in [0, 1]]
        count = min(map(len, groups))
        ids = np.concatenate([group[rng.permutation(len(group))[:count]] for group in groups])
        selection[str(subject)] = ids.tolist()
        x.append(data[subject]['clean'][ids])
        y.append(labels[ids])
    x, y = np.concatenate(x), np.concatenate(y)
    poison_ids = rng.permutation(len(data[poison_subject]['y']))[:int(.05 * len(x))]
    config = {'settings': CONFIG, 'seed': seed, 'fold': fold, 'poison_subject': poison_subject,
              'test_subject': test_subject, 'training_subjects': training, 'training_indices': selection,
              'poison_indices': poison_ids.tolist(), 'initialization_seed': seed,
              'difference_from_author': 'Per-fold RNG and paired model initialization enable independent resume; author advances RNG across folds and training.'}
    if device == 'cuda':
        config['backend'] = {'device': device, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                             'gpu': torch.cuda.get_device_name(0)}
    config_path = folder / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f'Configuration mismatch in {folder}')
    write_json(config_path, config)
    test = data[test_subject]
    for mode in ['clean', 'poisoned']:
        output = folder / mode
        output.mkdir(exist_ok=True)
        if (output / 'metrics.json').exists():
            continue
        train_x, train_y = x, y
        if mode == 'poisoned':
            train_x = np.concatenate([x, data[poison_subject]['triggered'][poison_ids]])
            train_y = np.concatenate([y, np.ones(len(poison_ids), dtype=np.int64)])
        result = fit(train_x, train_y, test['clean'], test['triggered'], test['y'], output, seed, device)
        print(json.dumps({'seed': seed, 'fold': fold, 'mode': mode, **result}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--fold', type=int, choices=range(1, 8), default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable in this Python environment')
    torch.backends.cudnn.deterministic = True
    preprocess()
    data = {s: dict(np.load(ROOT / 'data' / 'epfl' / 'processed' / f's{s}.npz')) for s in SUBJECTS}
    for seed, fold in ([(s, f) for s in range(10) for f in range(1, 8)] if args.all else [(args.seed, args.fold)]):
        run(seed, fold, data, args.device)
        subprocess.run([sys.executable, str(ROOT / 'p300_report.py'), '--device', args.device], check=True)
