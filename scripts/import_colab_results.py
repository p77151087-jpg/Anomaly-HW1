"""Validate and unpack this assignment's downloaded Colab result archive."""
import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive', type=Path)
parser.add_argument('--destination', type=Path, default=ROOT / 'results' / 'colab_run')
args = parser.parse_args()
destination = args.destination.resolve()
if not destination.is_relative_to(ROOT):
    raise ValueError('Import destination must remain inside the homework workspace')

with ZipFile(args.archive) as archive:
    entries = archive.infolist()
    for entry in entries:
        relative = PurePosixPath(entry.filename)
        if (relative.is_absolute() or '..' in relative.parts or '\\' in entry.filename
                or not relative.parts or relative.parts[0] != 'results'):
            raise ValueError(f'Unexpected archive path: {entry.filename}')
        if not (destination / entry.filename).resolve().is_relative_to(destination):
            raise ValueError('Archive path escapes its destination')
    if sum(entry.file_size for entry in entries) > 100 * 1024 * 1024:
        raise ValueError('Unexpected result archive size')
    def read_json(name):
        return json.loads(archive.read(name).decode('utf-8'))
    summary = read_json('results/improved/summary.json')
    original = read_json('results/summary.json')
    diagnostics = read_json('results/improved/overfit_diagnostics.json')
    steps = read_json('results/improved/training_steps.json')
    for record in (summary, original, diagnostics):
        if record['environment']['execution_location'] != 'Google Colab':
            raise ValueError('This archive does not contain a complete Colab execution')
    assert summary['previous'] == original
    assert summary['split'] == {'train': 55000, 'validation': 5000, 'test': 10000}
    assert {r['id'] for r in original['experiments']} == {f'E{i}' for i in range(10)}
    assert {r['id'] for r in summary['experiments']} == {'C0', 'C1'}
    selected = min(summary['experiments'], key=lambda r: (
        r['validation_loss'], -r['validation_accuracy'], r['id']))
    assert selected['id'] == summary['selected_id'] == diagnostics['model']
    assert selected['best_epoch'] == diagnostics['checkpoint_epoch']
    assert len(steps['records']) == 12
    for record in summary['experiments']:
        assert record['best_epoch'] == int(np.argmin(record['history']['val_loss'])) + 1
        assert np.isclose(record['validation_loss'], min(record['history']['val_loss']))
    with archive.open('results/improved/test_predictions.npz') as data:
        with np.load(data) as arrays:
            truth, predicted, probabilities = (arrays[k] for k in ('y_true', 'predicted', 'probabilities'))
            assert len(truth) == 10000
            assert np.array_equal(predicted, probabilities.argmax(axis=1))
            assert int(np.count_nonzero(predicted == truth)) == summary['final_test']['correct']
            assert np.isclose(np.mean(predicted == truth), summary['final_test']['accuracy'])
    destination.mkdir(parents=True, exist_ok=True)
    archive.extractall(destination)

print(json.dumps({
    'selected_id': summary['selected_id'],
    'final_test': {k: summary['final_test'][k] for k in ('accuracy', 'loss', 'correct', 'total')},
    'environment': summary['environment'],
    'diagnostics': diagnostics['sets'],
    'imported_files': len(entries),
}, indent=2))
