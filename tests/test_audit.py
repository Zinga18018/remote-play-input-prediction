import shutil

import pytest

from remoteplay.audit import audit
from remoteplay.benchmark import benchmark
from remoteplay.synthetic import generate


def test_audit_reports_timing(tmp_path):
    generate(tmp_path, 3, 2)
    result = audit(tmp_path)
    assert result['total_windows'] == 177
    assert all(r['median_interval_ms'] == 25 for r in result['sessions'])


def test_duplicate_sessions_rejected(tmp_path):
    generate(tmp_path, 3, 2)
    shutil.copyfile(tmp_path / 'toy_00.npz', tmp_path / 'copy.npz')
    with pytest.raises(ValueError, match='Duplicate'):
        audit(tmp_path)


def test_benchmark_creates_comparison(tmp_path):
    data = tmp_path / 'data'
    generate(data, 3, 2)
    out = tmp_path / 'out'
    result = benchmark(data, out, epochs=1, device='cpu', models=('history',))
    assert result['history']['samples'] == 59
    assert (out / 'comparison.md').exists()
    assert (out / 'dataset_audit.json').exists()
    with pytest.raises(FileExistsError):
        benchmark(data, out, epochs=1)
