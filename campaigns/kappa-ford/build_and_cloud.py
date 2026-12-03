"""Combine the pool, apply the in-sample and validation gates, and (only when run/CLOUD_OK
exists) send combinations that passed to the QuantConnect cloud test."""
import sys, time, importlib.util
sys.path.insert(0, "/root/workspace/KumoriAlpha2")
here = __file__.rsplit("/", 1)[0]
m = importlib.util.spec_from_file_location("c", here + "/campaign.py"); c = importlib.util.module_from_spec(m); m.loader.exec_module(c)
from kumori.spec import spec_from_dict
from kumori.store import Store
from kumori import compose
log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
spec = spec_from_dict(c.SETTINGS, here, c.custom_constraints)
store = Store(spec.workdir / "kumori.db", spec)
try:
    compose.build(spec, store, log)
except Exception as ex:
    log(f"build failed: {ex}")
if (spec.workdir / "CLOUD_OK").exists():
    try:
        compose.run_cloud(spec, store, log)
    except Exception as ex:
        log(f"cloud run failed: {ex}")
else:
    log("cloud runs are on hold (no run/CLOUD_OK file); combinations that passed validation stay queued")
