"""Smoke test of the public tree: every entry's command line builds, and each model fits and predicts on a few synthetic
samples (tests/smoke_<entry>.py). No data is downloaded and nothing is scored.

    python tests/smoke_test.py
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
ENTRIES = sorted(p.name for p in (ROOT/'src/clockrace_neurobench').iterdir() if p.is_dir() and not p.name.startswith('_'))


def main():
    done = {}
    with tempfile.TemporaryDirectory() as tmp:
        for e in ENTRIES:
            path = ROOT/'tests'/f'smoke_{e}.py'
            assert path.exists(), f'no smoke test for {e}'
            spec = importlib.util.spec_from_file_location(f'smoke_{e}', path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sub = Path(tmp)/e
            sub.mkdir()
            done[e] = mod.smoke(sub)
    print(done)


if __name__ == '__main__':
    main()
