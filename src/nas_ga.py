import random
import torch
import torch.nn as nn
import torch.optim as optim
import csv
from models import CNNFromSpec
from train_eval import train_full
from utils import measure_model_complexity


def dominates(m1, m2):
    # True nếu m1 dominates m2 (cao acc >=, flops/mem <=)
    better = False
    for i in range(3):
        if i == 0:  # acc
            if m1[i] < m2[i]:
                return False
            if m1[i] > m2[i]:
                better = True
        else:  # flops, mem: càng nhỏ càng tốt
            if m1[i] > m2[i]:
                return False
            if m1[i] < m2[i]:
                better = True
    return better


def get_pareto(models):
    pareto = []
    for i, m1 in enumerate(models):
        dominated = False
        for j, m2 in enumerate(models):
            if i != j and dominates(m2[1], m1[1]):
                dominated = True
                break
        if not dominated:
            pareto.append(m1)
    return pareto


def ga_search(
    train_loader, valid_loader, device, num_classes,
    population_size=6, generations=4, max_layers=3,
    action_space=None, verbose=True, use_depthwise=False, dropout=0.0,
    block_types=["basic", "shuffle", "se", "att"], evolve_space=True,
    save_pareto_csv="pareto_ga.csv",
    proxy_epochs=5,
    baseline_flops=1e9,
    baseline_mem=1e7
):
    # block_types mới
    if action_space is None:
        action_space = {
            "channels": [8, 16, 24, 32, 48, 64],
            "kernel": [3, 5],
            "pool": [0, 1],
            "block_type": block_types,
        }

    def random_arch():
        return [
            (
                random.choice(action_space["channels"]),
                random.choice(action_space["kernel"]),
                random.choice(action_space["pool"]),
                random.choice(action_space["block_type"]),
            )
            for _ in range(max_layers)
        ]

    population = [random_arch() for _ in range(population_size)]
    all_models = []

    for gen in range(generations):
        scored = []
        if verbose:
            print(f"\nGA generation {gen+1}/{generations}")
        for idx, spec in enumerate(population):
            model = CNNFromSpec(
                spec, num_classes=num_classes,
                use_depthwise=use_depthwise, dropout=dropout
            ).to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=1e-3)

            acc, prec, rec, f1 = train_full(
                model, train_loader, valid_loader,
                criterion, optimizer, device,
                epochs=proxy_epochs
            )

            flops, params, mem = measure_model_complexity(
                model, input_size=(3, 128, 128), device=device
            )

            # fitness mới: acc cao, FLOPs/mem thấp
            flops_norm = flops / baseline_flops
            mem_norm = mem / baseline_mem
            fitness = acc - 0.3 * flops_norm - 0.3 * mem_norm

            scored.append(
                (
                    fitness,
                    (acc, flops, mem),
                    spec,
                    (acc, prec, rec, f1),
                    flops,
                    params,
                    mem,
                )
            )
            if verbose:
                print(
                    f"  Ind {idx+1}: fitness={fitness:.6e} acc={acc:.4f} "
                    f"spec={spec} flops={flops:.2f} params={params}"
                )

        all_models += scored

        # Evolving search space
        if evolve_space and gen < generations - 1:
            channel_scores = {c: 0 for c in action_space["channels"]}
            kernel_scores = {k: 0 for k in action_space["kernel"]}
            block_scores = {b: 0 for b in action_space["block_type"]}
            for fit, _, spec, *_ in scored:
                for c, k, _, b in spec:
                    channel_scores[c] += fit
                    kernel_scores[k] += fit
                    block_scores[b] += fit
            if len(channel_scores) > 1:
                worst_c = min(channel_scores, key=channel_scores.get)
                action_space["channels"].remove(worst_c)
            if len(kernel_scores) > 1:
                worst_k = min(kernel_scores, key=kernel_scores.get)
                action_space["kernel"].remove(worst_k)
            if len(block_scores) > 1:
                worst_b = min(block_scores, key=block_scores.get)
                action_space["block_type"].remove(worst_b)

        scored.sort(key=lambda x: x[0], reverse=True)
        parents = [scored[0][2], scored[1][2]]
        next_pop = parents.copy()
        while len(next_pop) < population_size:
            p1, p2 = random.sample(parents, 2)
            cut = random.randint(1, max_layers - 1)
            child = p1[:cut] + p2[cut:]
            if random.random() < 0.25:
                idx = random.randint(0, max_layers - 1)
                child[idx] = (
                    random.choice(action_space["channels"]),
                    random.choice(action_space["kernel"]),
                    random.choice(action_space["pool"]),
                    random.choice(action_space["block_type"]),
                )
            next_pop.append(child)
        population = next_pop

    # Pareto front
    pareto = get_pareto(
        [
            (fit, (acc, flops, mem), spec, m, flops, params, mem)
            for fit, (acc, flops, mem), spec, m, flops, params, mem in all_models
        ]
    )
    with open(save_pareto_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["acc", "flops", "mem", "spec"])
        for _, (acc, flops, mem), spec, *_ in pareto:
            writer.writerow([acc, flops, mem, str(spec)])
    print(f"\nPareto front ({len(pareto)} models) saved to {save_pareto_csv}")
    if verbose:
        print("Pareto front:")
        for _, (acc, flops, mem), spec, *_ in pareto:
            print(f"acc={acc:.4f} flops={flops:.2f} mem={mem} spec={spec}")

    # Chọn best theo acc nhưng thỏa FLOPs ≤ 0.7 baseline
    candidates = [m for m in pareto if m[1][1] <= 0.7 * baseline_flops]
    if not candidates:
        candidates = pareto
    best = max(candidates, key=lambda x: x[1][0])

    best_arch, best_metrics, best_flops, best_params, best_mem = (
        best[2],
        best[3],
        best[4],
        best[5],
        best[6],
    )
    return best_arch, best_metrics, best_flops, best_params, best_mem
