import random
import torch
import torch.nn as nn
import torch.optim as optim
import csv
from models import CNNFromSpec
from train_eval import train_full
from utils import measure_model_complexity


def dominates(m1, m2):
    """
    m1: (acc, flops, mem), m2: (acc, flops, mem).
    True nếu m1 dominates m2 (acc >=, flops/mem <=, ít nhất một tốt hơn).
    """
    better = False
    for i in range(3):
        if i == 0:  # acc
            if m1[i] < m2[i]:
                return False
            if m1[i] > m2[i]:
                better = True
        else:       # flops, mem: càng nhỏ càng tốt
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


def q_learning_search(
    train_loader, valid_loader, device, num_classes,
    num_episodes=8, max_layers=3, action_space=None,
    verbose=True, use_depthwise=False, dropout=0.0,
    block_types=["basic", "shuffle", "se", "att"],
    save_pareto_csv="pareto_q.csv",
    proxy_epochs=5,
    baseline_flops=1e9,
    baseline_mem=1e7
):
    """
    Q-learning NAS với reward đa mục tiêu (accuracy, FLOPs, memory).
    - proxy_epochs: số epoch train nhanh mỗi candidate
    - baseline_flops, baseline_mem: dùng để chuẩn hóa FLOPs/memory
    """

    if action_space is None:
        action_space = {
            "channels": [8, 16, 24, 32, 48, 64],
            "kernel": [3, 5],
            "pool": [0, 1],
            "block_type": block_types,
        }

    q_table = {}
    all_models = []

    for ep in range(num_episodes):
        # random kiến trúc mới
        spec = [
            (
                random.choice(action_space["channels"]),
                random.choice(action_space["kernel"]),
                random.choice(action_space["pool"]),
                random.choice(action_space["block_type"]),
            )
            for _ in range(max_layers)
        ]
        key = str(spec)
        q_table.setdefault(key, 0.0)

        model = CNNFromSpec(
            spec,
            num_classes=num_classes,
            use_depthwise=use_depthwise,
            dropout=dropout,
        ).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        acc, prec, rec, f1 = train_full(
            model,
            train_loader,
            valid_loader,
            criterion,
            optimizer,
            device,
            epochs=proxy_epochs,
        )

        flops, params, mem = measure_model_complexity(
            model, input_size=(3, 128, 128), device=device
        )

        # chuẩn hóa FLOPs/memory theo baseline
        flops_norm = flops / baseline_flops
        mem_norm = mem / baseline_mem

        # reward: acc cao, FLOPs/mem thấp
        reward = acc - 0.3 * flops_norm - 0.3 * mem_norm

        # cập nhật Q-table
        lr_q = 0.2
        q_table[key] = q_table.get(key, 0.0) + lr_q * (
            reward - q_table.get(key, 0.0)
        )

        all_models.append(
            (
                reward,
                (acc, flops, mem),
                spec,
                (acc, prec, rec, f1),
                flops,
                params,
                mem,
            )
        )

        if verbose:
            print(f"[Q ep {ep+1}/{num_episodes}] spec={spec}")
            print(f"   acc={acc:.4f}, f1={f1:.4f}")
            print(f"   flops={flops:.2f}, params={params}, mem_bytes={mem}")
            print(f"   reward={reward:.6e}, q={q_table[key]:.6e}")

    # Pareto front
    pareto = get_pareto(all_models)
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
