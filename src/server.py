"""Run Flower simulations for FedAvg, FedProx, or loss-aware FedAvg."""
from __future__ import annotations

import argparse
import random
import numpy as np
import torch
import flwr as fl
from flwr.server.strategy import FedAvg, FedProx
from medmnist import INFO

from src.data import load_pathmnist, partition_indices, make_loader
from src.client import PathMNISTClient
from src.model import PathMNISTCNN
from src.strategy import LossAwareFedAvg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["fedavg", "fedprox", "lossaware"],
                        default="fedavg")
    parser.add_argument("--partition", choices=["iid", "noniid"], default="iid")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    x_train, y_train, x_test, y_test = load_pathmnist()
    client_parts = partition_indices(y_train, args.clients, args.partition,
                                     args.seed, args.alpha)
    test_indices = np.arange(len(y_test))
    test_loader = make_loader(x_test, y_test, test_indices,
                              args.batch_size, shuffle=False)
    proximal_mu = args.mu if args.strategy == "fedprox" else 0.0

    def client_fn(cid: str):
        client_id = int(cid)
        train_loader = make_loader(x_train, y_train, client_parts[client_id],
                                   args.batch_size, shuffle=True)
        return PathMNISTClient(train_loader, test_loader, args.local_epochs,
                               args.lr, proximal_mu).to_client()

    initial_model = PathMNISTCNN()
    initial_parameters = fl.common.ndarrays_to_parameters([
        value.detach().cpu().numpy() for value in initial_model.state_dict().values()
    ])

    common = dict(
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=args.clients, min_evaluate_clients=args.clients,
        min_available_clients=args.clients,
        initial_parameters=initial_parameters,
        evaluate_metrics_aggregation_fn=lambda metrics: {
            "accuracy": sum(n * m["accuracy"] for n, m in metrics) /
                        max(sum(n for n, _ in metrics), 1)
        },
    )
    if args.strategy == "fedprox":
        strategy = FedProx(proximal_mu=args.mu, **common)
    elif args.strategy == "lossaware":
        strategy = LossAwareFedAvg(**common)
    else:
        strategy = FedAvg(**common)

    print(f"Starting {args.strategy} | partition={args.partition} | "
          f"clients={args.clients} | rounds={args.rounds}")
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )


if __name__ == "__main__":
    main()
