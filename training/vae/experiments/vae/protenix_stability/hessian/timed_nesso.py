"""Use the archived Nesso worker with a loss-only and a batched probe path."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from latentmol.graph_policy import graph_from_decoder
from experiments.vae.protenix_stability.ensemble_replay import founder_record, nesso_worker


class TimedNesso:
    def __init__(self, model, z, active, runtime, plan, work, reference_norm):
        config = json.loads(plan.read_bytes())
        assets = Path(config["assets_dir"])
        for name, expected in config["asset_sha256"].items():
            with (assets / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Nesso asset differs from archive: {name}")
        self.active = active
        self.left, self.right = np.triu_indices(int(active.sum()), 1)
        self.factor = 1.
        self.shutdown_status = None
        point = torch.from_numpy(z[None]).requires_grad_()
        self.worker = nesso_worker(runtime)(config["seed"], None, work, assets,
                                             schema_founder=founder_record(model, point, active))
        try:
            graph = graph_from_decoder(model.decode(point), model.spec, temperature=1., fixed_active=active)
            value, _ = self(graph)
            gradient, = torch.autograd.grad(value, point)
            norm = float(gradient.norm())
            if not math.isfinite(norm) or norm <= 0 or (reference_norm is not None and
                                                        (not math.isfinite(reference_norm) or reference_norm <= 0)):
                raise FloatingPointError("Calibration needs positive finite latent gradient norms")
            self.factor = reference_norm / norm if reference_norm is not None else 1.
            self.founder_gradient = gradient.detach().flatten().numpy().copy() * self.factor
            self.identity = dict(self.worker.identity, loss_multiplier=self.factor,
                                 nesso_founder_gradient_norm=norm, protenix_founder_gradient_norm=reference_norm)
        except BaseException:
            self.worker.close()
            raise

    def _features(self, graph):
        a = self.active
        bonds = graph.bonds[0, a][:, a]
        return graph.atoms[0, a, 1:], graph.charges[0, a], bonds[self.left, self.right]

    def __call__(self, graph):
        inputs = self._features(graph)
        value, gradients = self.worker.schema_gradient(*(a.detach().numpy() for a in inputs))
        # The value is the native scalar. The zero-valued terms attach its exact VJP.
        result = inputs[0].new_tensor(value)
        for array, grad in zip(inputs, gradients, strict=True):
            result = result + ((array - array.detach()) * torch.as_tensor(grad, dtype=array.dtype)).sum()
        return result * self.factor, {}

    def value(self, graph):
        inputs = self._features(graph)
        scores, = self.worker._request("batch_loss", **{
            name: [array.detach().tolist()] for name, array in zip(("atom", "charge", "bond"), inputs, strict=True)
        })
        return scores[0] * self.factor

    def _rpc(self, request):
        batch = request["batch"]
        bonds = np.asarray(batch["bonds"], dtype=np.float32)
        values, da, dq, db = self.worker._request("batch_gradient", atom=batch["atoms"],
            charge=batch["charges"], bond=bonds[:, self.left, self.right].tolist())
        # Unordered native derivatives already include both orientations.
        matrix = np.zeros_like(bonds)
        matrix[:, self.left, self.right] = db
        return dict(losses=(np.asarray(values)*self.factor).tolist(),
                    gradients={name: (np.asarray(grad)*self.factor).tolist()
                               for name, grad in zip(("atoms", "charges", "bonds"), (da, dq, matrix), strict=True)})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.worker.__exit__(*exc)
        self.shutdown_status = "graceful" if self.worker.audit else "terminated"
