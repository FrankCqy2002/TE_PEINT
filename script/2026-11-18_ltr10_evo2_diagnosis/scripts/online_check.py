"""Verify the uploaded W&B marker with fresh reads despite server/cache lag."""
import json
import time

from context import save_json


def require_online(log):
    """Reuse a valid check, or confirm the exact previously uploaded marker.

    The historical helper reuses an API object during readback; a newly created
    API object avoids retaining a stale run summary. This never substitutes an
    offline run and never prints credentials.
    """
    import wandb
    try:
        log.require_verified()
        return
    except (RuntimeError, ValueError):
        pass
    path = log.output / "wandb_preflight.json"
    receipt = json.loads(path.read_text()) if path.exists() else {}
    if (not receipt.get("marker") or receipt.get("base_url") != log.base_url
            or receipt.get("project") != log.project
            or time.time() - receipt.get("checked_unix", 0) > 3600):
        receipt = log.preflight()
    for attempt in range(12):
        if receipt.get("marker"):
            api = wandb.Api(overrides={"base_url": log.base_url}, timeout=30)
            remote = api.run(receipt["run_path"])
            if remote.summary.get("preflight_marker") == receipt["marker"]:
                receipt.update(status="passed", online_verified=True,
                               entity=remote.entity, refreshed_readback_unix=time.time())
                receipt.pop("error_type", None)
                receipt.pop("reason", None)
                save_json(path, receipt)
                log.require_verified()
                return
        time.sleep(5)
    raise RuntimeError("Online W&B marker could not be independently verified")
