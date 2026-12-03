"""Combine the pool and apply the in-sample and validation gates. No cloud run is started here."""
import sys, importlib.util
sys.path.insert(0, "/root/workspace/KumoriAlpha2")
m = importlib.util.spec_from_file_location("c", __file__.replace("build_only.py", "campaign.py")); c = importlib.util.module_from_spec(m); m.loader.exec_module(c)
from kumori.spec import spec_from_dict
from kumori.store import Store
from kumori import compose
import time
spec = spec_from_dict(c.SETTINGS, __file__.rsplit("/", 1)[0], c.custom_constraints)
store = Store(spec.workdir / "kumori.db", spec)
compose.build(spec, store, lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True))
