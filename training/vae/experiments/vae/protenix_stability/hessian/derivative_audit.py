"""Check finite differences over several scales at fixed Base Newton centers."""

import os
import numpy as np
import torch

from .argmax_blend import decode, NO_REPAIR, evaluate_point, read_state, write_json, file_sha256


def experiment(out, model, scorer, mask, design, manifest):
    dest = out / "derivatives"
    rows = []
    hs = (0.000125, 0.0005, 0.0025, 0.01, 0.05, 0.5)

    def score(z):
        point = z.astype(np.float32)
        ev = evaluate_point(
            model, scorer, torch.from_numpy(point[None]), mask, design, 0, target_bundle=NO_REPAIR
        )
        return float(ev["binding"]), ev["gradient"].flatten().numpy().astype(float)

    write_json(
        dest / "contract.json",
        dict(native=scorer.identity, manifest=manifest, job=os.environ["LSB_JOBID"], offsets=hs),
    )
    for seed in (17, 18, 29):
        d = out / f"paired-{seed}"
        assert read_state(d / "contract.json")["native"] == scorer.identity
        assert read_state(d / "contract.json")["active_slots"] == list(range(25))
        rng = np.random.default_rng(911 + seed)
        v = rng.normal(size=256)
        v /= np.linalg.norm(v)
        for step in (0, 6, 12):
            path = d / ("founder.json" if step == 0 else f"newton/step-{step:04d}.json")
            r = read_state(path)
            z = np.array(r["latent"])
            loss, g = score(z)
            other, grad = score(z)
            value = scorer.value(decode(model, mask, z))
            assert abs(loss - r["contact"]) < 2e-5
            row = dict(
                seed=seed,
                step=step,
                source=file_sha256(path),
                center=loss,
                norm=float(np.linalg.norm(g)),
                scalar_error=value - loss,
                repeat_loss=other - loss,
                repeat_g=float(np.linalg.norm(g - grad)),
                directions={},
            )
            for name, u in [("steepest", -g / np.linalg.norm(g)), ("random", v)]:
                samples = []
                for h in hs:
                    plus, gp = score(z + h * u)
                    minus, gm = score(z - h * u)
                    move = (z + h * u).astype(np.float32).astype(float) - (z - h * u).astype(
                        np.float32
                    ).astype(float)
                    width = float(move @ u)
                    slope = (plus - minus) / width
                    samples.append(
                        dict(
                            h=h,
                            plus=plus,
                            minus=minus,
                            slope=slope,
                            predicted_slope=float(g @ move / width),
                            curvature_gradient=float(u @ (gp - gm) / width),
                            curvature_loss=(plus + minus - 2 * loss) / (width / 2) ** 2,
                        )
                    )
                row["directions"][name] = samples
            rows.append(row)
            write_json(dest / "samples.json", rows)
            print(seed, step, loss, flush=True)
    return dict(centers=len(rows), gradient_calls=26 * len(rows), scalar_calls=len(rows))
