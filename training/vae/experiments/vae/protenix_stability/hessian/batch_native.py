"""Native worker with a batched probability VJP request."""
import sys

import numpy as np

from latentmol.guidance import mosaic_protenix_worker as base


class BatchedServer(base.NativeServer):
    def __init__(self, request):
        super().__init__(request)
        import equinox as eqx
        import jax

        self._batch = eqx.filter_jit(jax.vmap(self._evaluate, in_axes=(None, None, None, 0, 0, 0)))

        @eqx.filter_jit
        def score(model, context, key, a, c, b):
            return self._batch(model, context, key, a, c, b)[0]

        self._score = score

    def evaluate(self, request):
        if "batch" not in request:
            return super().evaluate(request)
        import jax.numpy as jnp

        arrays = request["batch"]
        names = ("atoms", "charges", "bonds")
        a, c, b = (np.asarray(arrays[k], dtype=np.float32) for k in names)
        width = len(a)
        n = self.context.n_atoms
        expected = [(width,n,len(self.atomic_numbers)), (width,n,len(self.formal_charges)), (width,n,n,5)]
        if not 2 <= width <= 4 or any(v.shape != shape or not np.isfinite(v).all()
                                     or (v < 0).any() or not np.allclose(v.sum(-1), 1, atol=2e-5, rtol=2e-5)
                                     for v, shape in zip((a,c,b), expected)):
            raise ValueError("Invalid native probe batch")
        if (not np.allclose(b, b.swapaxes(1,2), atol=1e-6, rtol=0)
                or not np.allclose(b[:,np.arange(n),np.arange(n),0], 1, atol=1e-6, rtol=0)):
            raise ValueError("Invalid native probe bonds")
        args = (self.model, self.context, self.key, *(jnp.asarray(x) for x in (a, c, b)))
        if request.get("value_only"):
            loss, (_, finite) = self._score(*args)
            if not np.asarray(finite).all() or not np.isfinite(np.asarray(loss)).all():
                raise FloatingPointError("Nonfinite batched loss")
            return dict(losses=np.asarray(loss).tolist())
        (loss, (aux, finite)), gradients = self._batch(*args)
        loss = np.asarray(loss)
        gradients = [np.asarray(g) for g in gradients]
        if not np.asarray(finite).all() or not np.isfinite(loss).all() or any(not np.isfinite(g).all() for g in gradients):
            raise FloatingPointError("Nonfinite batched loss, trunk or probability derivative")
        return dict(losses=loss.tolist(), gradients={k:g.tolist() for k,g in zip(names,gradients)},
                    aux={name:np.asarray(values).tolist() for name,values in aux.items()})


class BatchedScalarServer(BatchedServer):
    """Use the same vectorized JAX path for an ordinary one-graph RPC."""
    width = 2

    def evaluate(self, request):
        if "batch" in request:
            return super().evaluate(request)
        duplicated = {name: [values] * self.width for name, values in request["arrays"].items()}
        result = super().evaluate({"batch": duplicated, "value_only": request.get("value_only", False)})
        if request.get("value_only"):
            return dict(loss=result["losses"][0])
        return dict(loss=result["losses"][0],
                    gradients={name: values[0] for name, values in result["gradients"].items()},
                    aux={name: values[0] for name, values in result["aux"].items()})


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--batched-scalar"], ["--batched-scalar-four"]):
        raise ValueError("Unknown native batch mode")
    if sys.argv[1:] == ["--batched-scalar-four"]:
        BatchedScalarServer.width = 4
    base.NativeServer = BatchedScalarServer if sys.argv[1:] else BatchedServer
    base.main()
