"""Base adapter for the immutable November Tiny runtime. Serial GPU execution."""
import sys
from pathlib import Path

import numpy as np
from .batch_native import base, BatchedScalarServer
from .model_assets import BASE, TINY, assets_for


class BaseServer(BatchedScalarServer):
    def __init__(self, request):
        # Override only this worker's weight manifest before the legacy loader
        # authenticates and deserializes the model. Never edit the old source.
        sys.path.insert(0, str(Path(request["config"]["mosaic_source"]).resolve()))
        from mosaic.small_molecule import features, protenix
        if features.MODEL_ALIAS != TINY or features.ASSET_REVISION != "81a257b61a82a17c41a7c20638460c04c29d97ad":
            raise ValueError("Unexpected legacy loader")
        assets = assets_for(BASE, features.ASSET_SHA256)
        for module in (features, protenix):
            module.MODEL_ALIAS = BASE
            module.ASSET_SHA256 = assets
        super().__init__(request)
        import equinox as eqx
        import jax

        @eqx.filter_jit
        def value(model, context, key, a, c, b):
            return self._evaluate(model, context, key, a, c, b)[0]

        def serial(fn):
            def run(model, context, key, *arrays):
                results = []
                # Scalar RPCs and partial batches have repeated padding.
                for i, graph in enumerate(zip(*map(np.asarray, arrays))):
                    if i and all(np.array_equal(x, y) for x, y in zip(graph, last)):
                        results.append(results[-1])
                    else:
                        result = fn(model, context, key, *map(jax.numpy.asarray, graph))
                        results.append(jax.device_get(result))
                    last = graph
                return jax.tree_util.tree_map(lambda *xs: np.stack(xs), *results)
            return run

        self._batch, self._score = serial(self._evaluate), serial(value)


if __name__ == "__main__":
    base.NativeServer = BaseServer
    base.main()
