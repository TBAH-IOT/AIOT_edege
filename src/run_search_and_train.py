import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import csv
from data import make_loaders
from models import CNNFromSpec, get_resnet50, get_mobilenet_v2
from nas_qlearning import q_learning_search
from nas_ga import ga_search
from train_eval import train_full, evaluate, LabelSmoothingCrossEntropy
from utils import measure_model_complexity, measure_inference_time
from distill import distill_train
import torchvision.models as tv
import torch.nn.utils.prune as prune
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

def save_checkpoint(model, optimizer, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, path)
    print(f"[Checkpoint] Saved to {path}")

def load_checkpoint(model, optimizer, path, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"[Checkpoint] Loaded from {path}, resuming from epoch {checkpoint['epoch']+1}")
    return checkpoint['epoch']

def do_prune(model, amount=0.2):
    print(f"Pruning {amount*100:.1f}% weights in Conv2d/Linear...")
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            prune.l1_unstructured(module, 'weight', amount=amount)
            prune.remove(module, 'weight')

def do_qat(model, train_loader, valid_loader, device, epochs=3):
    print("Starting Quantization-Aware Training (QAT)...")
    model.train()  # THÊM DÒNG NÀY trước prepare_qat
    model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
    torch.quantization.prepare_qat(model, inplace=True)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    train_full(model, train_loader, valid_loader, criterion, optimizer, device, epochs=epochs)
    model.eval()
    torch.quantization.convert(model, inplace=True)
    return model

def train_baseline(train_loader, valid_loader, test_loader, num_classes, device, variant="resnet50", epochs=8,
                   lr=1e-3, use_amp=False, label_smoothing=0.0, dynamic_lr=None):
    if variant == "resnet18":
        try:
            model = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1)
        except Exception:
            model = tv.resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif variant == "mobilenet_v2":
        model = get_mobilenet_v2(num_classes=num_classes, pretrained=True)
    else:
        model = get_resnet50(num_classes=num_classes, pretrained=True)

    model = model.to(device)
    criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing) if label_smoothing > 0.0 else nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = None
    if dynamic_lr == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif dynamic_lr == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2)

    train_full(model, train_loader, valid_loader, criterion, optimizer, device, epochs=epochs,
               use_amp=use_amp, scheduler=scheduler)

    test_metrics = evaluate(model, test_loader, device)
    flops, params, mem = measure_model_complexity(model, input_size=(3,128,128), device=device)
    infer_time = measure_inference_time(model, test_loader, device=device)
    return model, test_metrics, (flops, params, mem, infer_time)

def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, valid_loader, test_loader, num_classes, class_names = make_loaders(
        args.data_root, img_size=args.img_size, batch_size=args.batch_size,
        valid_split=args.valid_split, test_split=args.test_split
    )

    if num_classes is None:
        raise RuntimeError("num_classes detection failed.")

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # --- Train baseline teacher M ---
    baseline_model, baseline_metrics, baseline_complex = train_baseline(
        train_loader, valid_loader, test_loader, num_classes, device,
        variant=args.resnet_variant, epochs=args.resnet_epochs,
        use_amp=args.use_amp, label_smoothing=args.label_smoothing, dynamic_lr=args.dynamic_lr
    )
    print("Baseline test metrics:", baseline_metrics)
    print("Baseline complexity:", baseline_complex)
    teacher_flops, teacher_params, teacher_mem = baseline_complex[:3]
    flops_budget = 0.7 * float(teacher_flops)
    print(f"[INFO] Teacher FLOPs = {teacher_flops:.2f}, Budget = {flops_budget:.2f}")

    if args.do_prune:
        do_prune(baseline_model, amount=args.prune_amount)
        baseline_metrics = evaluate(baseline_model, test_loader, device)
        baseline_complex = measure_model_complexity(baseline_model, input_size=(3,args.img_size,args.img_size), device=device) + (measure_inference_time(baseline_model, test_loader, device=device),)

    # --- Q-learning NAS -> M1 ---
    best_q_spec, best_q_metrics, q_flops, q_params, q_mem = q_learning_search(
        train_loader, valid_loader, device, num_classes,
        num_episodes=args.q_episodes, max_layers=args.max_layers,
        use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout,
        proxy_epochs=args.proxy_epochs, baseline_flops=teacher_flops, baseline_mem=teacher_mem
    )

    m1_ckpt_path = os.path.join(checkpoint_dir, "m1.pth")
    m1 = CNNFromSpec(best_q_spec, num_classes=num_classes, use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout).to(device)
    optimizer = optim.Adam(m1.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    start_epoch = 0
    if os.path.exists(m1_ckpt_path):
        start_epoch = load_checkpoint(m1, optimizer, m1_ckpt_path, device)
    for epoch in range(start_epoch, args.final_epochs):
        train_full(m1, train_loader, valid_loader, criterion, optimizer, device, epochs=1,
                   use_amp=args.use_amp, early_stopping=args.early_stopping, patience=args.patience, grad_accum_steps=args.grad_accum_steps)
        save_checkpoint(m1, optimizer, epoch, m1_ckpt_path)
    if args.do_prune:
        do_prune(m1, amount=args.prune_amount)
    if args.do_qat:
        m1 = do_qat(m1, train_loader, valid_loader, device, epochs=args.qat_epochs)
    m1_metrics = evaluate(m1, test_loader, device)
    m1_flops, m1_params, m1_mem = measure_model_complexity(m1, input_size=(3,args.img_size,args.img_size), device=device)
    m1_infer = measure_inference_time(m1, test_loader, device=device)
    print("M1 metrics:", m1_metrics)

    # --- KD training M1' ---
    m1p_metrics = m1p_flops = m1p_params = m1p_mem = m1p_infer = None
    if args.do_kd:
        m1p_ckpt_path = os.path.join(checkpoint_dir, "m1p_kd.pth")
        print("\nStarting KD: teacher=baseline_model, student=M1")
        student = CNNFromSpec(best_q_spec, num_classes=num_classes, use_depthwise=args.nas_use_depthwise,
                              dropout=args.nas_dropout).to(device)
        optimizer = optim.Adam(student.parameters(), lr=1e-3)
        start_epoch = 0
        if os.path.exists(m1p_ckpt_path):
            start_epoch = load_checkpoint(student, optimizer, m1p_ckpt_path, device)
        for epoch in range(start_epoch, args.kd_epochs):
            student = distill_train(
                baseline_model, student, train_loader, valid_loader, device,
                epochs=1, lr=1e-3, T=args.kd_T, alpha=args.kd_alpha,
                teacher_ensemble=[baseline_model, m1] if args.teacher_ensemble else None
            )
            save_checkpoint(student, optimizer, epoch, m1p_ckpt_path)
        m1p_metrics = evaluate(student, test_loader, device)
        m1p_flops, m1p_params, m1p_mem = measure_model_complexity(student, input_size=(3, args.img_size, args.img_size),
                                                                  device=device)
        m1p_infer = measure_inference_time(student, test_loader, device=device)

    # --- GA NAS -> M2 ---
    best_g_spec, best_g_metrics, g_flops, g_params, g_mem = ga_search(
        train_loader, valid_loader, device, num_classes,
        population_size=args.ga_pop, generations=args.ga_gens, max_layers=args.max_layers,
        use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout,
        proxy_epochs=args.proxy_epochs, baseline_flops=teacher_flops, baseline_mem=teacher_mem
    )

    m2_ckpt_path = os.path.join(checkpoint_dir, "m2.pth")
    m2 = CNNFromSpec(best_g_spec, num_classes=num_classes, use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout).to(device)
    optimizer = optim.Adam(m2.parameters(), lr=1e-3)
    start_epoch = 0
    if os.path.exists(m2_ckpt_path):
        start_epoch = load_checkpoint(m2, optimizer, m2_ckpt_path, device)
    for epoch in range(start_epoch, args.final_epochs):
        train_full(m2, train_loader, valid_loader, criterion, optimizer, device, epochs=1,
                   use_amp=args.use_amp, early_stopping=args.early_stopping, patience=args.patience, grad_accum_steps=args.grad_accum_steps)
        save_checkpoint(m2, optimizer, epoch, m2_ckpt_path)
    if args.do_prune:
        do_prune(m2, amount=args.prune_amount)
    if args.do_qat:
        m2 = do_qat(m2, train_loader, valid_loader, device, epochs=args.qat_epochs)
    m2_metrics = evaluate(m2, test_loader, device)
    m2_flops, m2_params, m2_mem = measure_model_complexity(m2, input_size=(3,args.img_size,args.img_size), device=device)
    m2_infer = measure_inference_time(m2, test_loader, device=device)
    print("M2 metrics:", m2_metrics)

    # --- KD training M2' ---
    m2p_metrics = m2p_flops = m2p_params = m2p_mem = m2p_infer = None
    if args.do_kd:
        m2p_ckpt_path = os.path.join(checkpoint_dir, "m2p_kd.pth")
        print("\nStarting KD: teacher=baseline_model, student=M2")
        student = CNNFromSpec(best_g_spec, num_classes=num_classes, use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout).to(device)
        optimizer = optim.Adam(student.parameters(), lr=1e-3)
        start_epoch = 0
        if os.path.exists(m2p_ckpt_path):
            start_epoch = load_checkpoint(student, optimizer, m2p_ckpt_path, device)
        for epoch in range(start_epoch, args.kd_epochs):
            student = distill_train(
                baseline_model, student, train_loader, valid_loader, device,
                epochs=1, lr=1e-3, T=args.kd_T, alpha=args.kd_alpha,
                teacher_ensemble=[baseline_model, m1, m2] if args.teacher_ensemble else None
            )
            save_checkpoint(student, optimizer, epoch, m2p_ckpt_path)
        m2p_metrics = evaluate(student, test_loader, device)
        m2p_flops, m2p_params, m2p_mem = measure_model_complexity(student, input_size=(3,args.img_size,args.img_size), device=device)
        m2p_infer = measure_inference_time(student, test_loader, device=device)

    # --- Save final summary ---
    header = ["model","acc","prec","rec","f1","params","flops","mem_bytes","infer_time(s/sample)"]
    rows = []
    rows.append(["M (baseline)"] + [f"{x:.4f}" for x in baseline_metrics] + [str(baseline_complex[1]), f"{baseline_complex[0]:.2f}", str(baseline_complex[2]), f"{baseline_complex[3]:.6f}"])
    rows.append(["M1 (QNAS)"] + [f"{x:.4f}" for x in m1_metrics] + [str(m1_params), f"{m1_flops:.2f}", str(m1_mem), f"{m1_infer:.6f}"])
    if m1p_metrics is not None:
        rows.append(["M1' (QNAS+KD)"] + [f"{x:.4f}" for x in m1p_metrics] + [str(m1p_params), f"{m1p_flops:.2f}", str(m1p_mem), f"{m1p_infer:.6f}"])
    rows.append(["M2 (GA)"] + [f"{x:.4f}" for x in m2_metrics] + [str(m2_params), f"{m2_flops:.2f}", str(m2_mem), f"{m2_infer:.6f}"])
    if m2p_metrics is not None:
        rows.append(["M2' (GA+KD)"] + [f"{x:.4f}" for x in m2p_metrics] + [str(m2p_params), f"{m2p_flops:.2f}", str(m2p_mem), f"{m2p_infer:.6f}"])

    print("\n=== FINAL RESULTS ===")
    print("\t".join(header))
    for r in rows:
        print("\t".join(r))

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in rows:
            writer.writerow(r)
    print(f"\nSaved summary to {args.output_csv}")

    print("\nArchitectures:")
    print("Baseline:", args.resnet_variant)
    print("M1 (QNAS) spec:", best_q_spec)
    if m1p_metrics is not None:
        print("M1' là M1 (QNAS) huấn luyện lại bằng KD (same spec as M1)")
    print("M2 (GA) spec:", best_g_spec)
    if args.do_kd:
        print("M2' is distilled M2 (same spec as M2, trained with KD)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="../Data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--valid_split", type=float, default=0.125)
    parser.add_argument("--test_split", type=float, default=0.125)
    parser.add_argument("--q_episodes", type=int, default=20)
    parser.add_argument("--ga_pop", type=int, default=8)
    parser.add_argument("--ga_gens", type=int, default=6)
    parser.add_argument("--max_layers", type=int, default=3)
    parser.add_argument("--proxy_epochs", type=int, default=5)
    parser.add_argument("--nas_use_depthwise", action="store_true")
    parser.add_argument("--nas_dropout", type=float, default=0.1)
    parser.add_argument("--resnet_variant", type=str, default="resnet50", choices=["resnet18","resnet50","mobilenet_v2"])
    parser.add_argument("--resnet_epochs", type=int, default=50)
    parser.add_argument("--final_epochs", type=int, default=60)
    parser.add_argument("--do_kd", action="store_true")
    parser.add_argument("--kd_T", type=float, default=3.0)
    parser.add_argument("--kd_alpha", type=float, default=0.6)
    parser.add_argument("--kd_epochs", type=int, default=80)
    parser.add_argument("--kd_use_val_for_teacher", action="store_true")
    parser.add_argument("--output_csv", type=str, default="results_summary.csv")
    parser.add_argument("--early_stopping", action="store_true")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--dynamic_lr", type=str, default="cosine", choices=[None, "cosine", "plateau"])
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--do_prune", action="store_true")
    parser.add_argument("--prune_amount", type=float, default=0.2)
    parser.add_argument("--do_qat", action="store_true")
    parser.add_argument("--qat_epochs", type=int, default=3)
    parser.add_argument("--teacher_ensemble", action="store_true")
    args = parser.parse_args()
    main(args)