"""Optional loss-aware FedAvg aggregation research baseline."""
from __future__ import annotations

import numpy as np
from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
from flwr.server.strategy import FedAvg


class LossAwareFedAvg(FedAvg):
    """FedAvg variant that mildly discounts clients reporting higher train loss.

    This is an experimental heuristic, not a privacy or fairness guarantee.
    It is intentionally bounded so sample size remains the dominant factor.
    """
    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}
        if failures and not self.accept_failures:
            return None, {}

        raw_weights = []
        client_arrays = []
        for _, fit_res in results:
            arrays = parameters_to_ndarrays(fit_res.parameters)
            loss = max(float(fit_res.metrics.get("train_loss", 1.0)), 1e-6)
            # Bounded quality multiplier in [0.5, 1.0].
            quality = float(np.clip(1.0 / (1.0 + loss), 0.5, 1.0))
            raw_weights.append(float(fit_res.num_examples) * quality)
            client_arrays.append(arrays)

        weights = np.asarray(raw_weights, dtype=np.float64)
        weights /= weights.sum()
        aggregated = []
        for layer_id in range(len(client_arrays[0])):
            layer = np.zeros_like(client_arrays[0][layer_id], dtype=np.float64)
            for weight, arrays in zip(weights, client_arrays):
                layer += weight * arrays[layer_id].astype(np.float64)
            aggregated.append(layer.astype(client_arrays[0][layer_id].dtype))
        return ndarrays_to_parameters(aggregated), {
            "loss_aware_clients": float(len(results))
        }
