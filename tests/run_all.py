"""Minimal test runner used when pytest is unavailable: executes every ``test_*`` function of the given modules."""
import importlib
import sys
import time
import traceback
import unittest

mods = sys.argv[1:] or ["tests.test_functional"]
failed = 0
for m in mods:
    mod = importlib.import_module(m)
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        t0 = time.time()
        try:
            getattr(mod, name)()
            print(f"PASS {m}.{name} ({time.time() - t0:.2f}s)")
        except unittest.SkipTest as exc:
            print(f"SKIP {m}.{name} ({exc})")
        except Exception:
            failed += 1
            print(f"FAIL {m}.{name}")
            traceback.print_exc()
sys.exit(1 if failed else 0)
