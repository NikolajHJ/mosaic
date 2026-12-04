"""Protenix weights for new benchmarks and explicit historical replays."""
BASE = "protenix_base_default_v1.0.0"
TINY = "protenix_tiny_default_v0.5.0"
BASE_WEIGHTS = {
    BASE + ".eqx": "25a3bbdc9fc490b69836d81276387d4227d542ed7304e0438411e90d9a1f170c",
    BASE + ".skeleton.pkl": "2c19fe27119b74abaf4f2f847e938afcdb1f2dc2ae28b1ba0a31dc2ae5bd0d8d",
}


def assets_for(alias, historical):
    if alias == TINY:
        return dict(historical)
    if alias != BASE:
        raise ValueError(f"Unsupported Protenix model: {alias}")
    return {k: v for k, v in historical.items() if not k.startswith(TINY)} | BASE_WEIGHTS


def verify_base(native, reference):
    expected = dict(reference, model_digest=native["model_digest"], model=dict(
        reference["model"], model_alias=BASE, model_eqx_sha256=BASE_WEIGHTS[BASE+".eqx"],
        model_skeleton_sha256=BASE_WEIGHTS[BASE+".skeleton.pkl"]))
    if native != expected or native["model_digest"] == reference["model_digest"]:
        raise ValueError("Expected only a change from Tiny to the pinned Base weights")
