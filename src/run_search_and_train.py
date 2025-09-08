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
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

def do_prune(model, amount=0.2):
    print(f"Pruning {amount*100:.1f}% weights in Conv2d/Linear...")
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            prune.l1_unstructured(module, 'weight', amount=amount)
            prune.remove(module, 'weight')

def do_qat(model, train_loader, valid_loader, device, epochs=3):
    print("Starting Quantization-Aware Training (QAT)...")
    model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
    torch.quantization.prepare_qat(model, inplace=True)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    train_full(model, train_loader, valid_loader, criterion, optimizer, device, epochs=epochs)
    model.eval()
    torch.quantization.convert(model, inplace=True)
    return model

def train_baseline(
    train_loader, valid_loader, test_loader, num_classes, device, variant="resnet50", epochs=8,
    lr=1e-3, use_amp=False, label_smoothing=0.0, dynamic_lr=None
):
    """
    Train baseline model. Uses pretrained ImageNet weights by default for ResNet50/MobileNet.
    For resnet18 we try to use torchvision weights if available, otherwise pretrained=True fallback.
    """
    if variant == "resnet18":
        try:
            model = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1)
        except Exception:
            model = tv.resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif variant == "mobilenet_v2":
        model = get_mobilenet_v2(num_classes=num_classes, pretrained=True)
    else:
        # Use helper (get_resnet50) which supports pretrained=True
        model = get_resnet50(num_classes=num_classes, pretrained=True)

    model = model.to(device)

    if label_smoothing > 0.0:
        criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = None
    if dynamic_lr == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif dynamic_lr == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2)

    train_full(
        model, train_loader, valid_loader, criterion, optimizer, device, epochs=epochs,
        use_amp=use_amp, scheduler=scheduler
    )

    test_metrics = evaluate(model, test_loader, device)
    # use actual image size here when computing complexity (caller uses args.img_size)
    # caller will typically pass correct input_size; here use a conservative default  (3, img, img)
    # but since we don't have args here, caller will recompute if needed.
    flops, params, mem = measure_model_complexity(model, input_size=(3,128,128), device=device)
    infer_time = measure_inference_time(model, test_loader, device=device)
    return model, test_metrics, (flops, params, mem, infer_time)

def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, valid_loader, test_loader, num_classes, class_names = make_loaders(
        args.data_root, img_size=args.img_size, batch_size=args.batch_size, valid_split=args.valid_split, test_split=args.test_split
    )

    if num_classes is None:
        raise RuntimeError("num_classes detection failed.")

    # Baseline M (teacher)
    baseline_model, baseline_metrics, baseline_complex = train_baseline(
        train_loader, valid_loader, test_loader, num_classes, device, variant=args.resnet_variant, epochs=args.resnet_epochs,
        use_amp=args.use_amp, label_smoothing=args.label_smoothing, dynamic_lr=args.dynamic_lr
    )
    print("Baseline test metrics:", baseline_metrics)
    print("Baseline complexity:", baseline_complex)

    # compute teacher flops & memory using actual input size
    teacher_flops, teacher_params, teacher_mem = None, None, None
    try:
        teacher_flops, teacher_params, teacher_mem = measure_model_complexity(
            baseline_model, input_size=(3, args.img_size, args.img_size), device=device
        )
    except Exception:
        # fallback if function returns different shape
        teacher_flops = baseline_complex[0]
        teacher_params = baseline_complex[1]
        teacher_mem = baseline_complex[2]
    flops_budget = 0.7 * float(teacher_flops)
    print(f"[INFO] Teacher FLOPs = {teacher_flops:.2f}, Budget = {flops_budget:.2f}")

    # Prune baseline (nếu bật)
    if args.do_prune:
        do_prune(baseline_model, amount=args.prune_amount)
        print("Evaluate pruned baseline...")
        baseline_metrics = evaluate(baseline_model, test_loader, device)
        baseline_complex = measure_model_complexity(baseline_model, input_size=(3,args.img_size,args.img_size), device=device) + (measure_inference_time(baseline_model, test_loader, device=device),)

    # Q-learning NAS -> M1
    best_q_spec, best_q_metrics, q_flops, q_params, q_mem = q_learning_search(
        train_loader, valid_loader, device, num_classes,
        num_episodes=args.q_episodes, max_layers=args.max_layers,
        use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout,
        proxy_epochs=args.proxy_epochs, baseline_flops=teacher_flops, baseline_mem=teacher_mem
    )

    full_train_loader, _, _, _, _ = make_loaders(args.data_root, img_size=args.img_size, batch_size=args.batch_size, valid_split=0.0, test_split=args.test_split)
    m1 = CNNFromSpec(best_q_spec, num_classes=num_classes, use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout).to(device)
    optimizer = optim.Adam(m1.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    train_full(
        m1, full_train_loader, valid_loader, criterion, optimizer, device, epochs=args.final_epochs,
        use_amp=args.use_amp, early_stopping=args.early_stopping, patience=args.patience,
        grad_accum_steps=args.grad_accum_steps
    )
    if args.do_prune:
        do_prune(m1, amount=args.prune_amount)
    if args.do_qat:
        m1 = do_qat(m1, full_train_loader, valid_loader, device, epochs=args.qat_epochs)
    m1_metrics = evaluate(m1, test_loader, device)
    m1_flops, m1_params, m1_mem = measure_model_complexity(m1, input_size=(3,args.img_size,args.img_size), device=device)
    m1_infer = measure_inference_time(m1, test_loader, device=device)
    print("M1 metrics:", m1_metrics)

    # GA NAS -> M2
    best_g_spec, best_g_metrics, g_flops, g_params, g_mem = ga_search(
        train_loader, valid_loader, device, num_classes,
        population_size=args.ga_pop, generations=args.ga_gens, max_layers=args.max_layers,
        use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout,
        proxy_epochs=args.proxy_epochs, baseline_flops=teacher_flops, baseline_mem=teacher_mem
    )
    m2 = CNNFromSpec(best_g_spec, num_classes=num_classes, use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout).to(device)
    optimizer = optim.Adam(m2.parameters(), lr=1e-3)
    train_full(
        m2, full_train_loader, valid_loader, criterion, optimizer, device, epochs=args.final_epochs,
        use_amp=args.use_amp, early_stopping=args.early_stopping, patience=args.patience,
        grad_accum_steps=args.grad_accum_steps
    )
    if args.do_prune:
        do_prune(m2, amount=args.prune_amount)
    if args.do_qat:
        m2 = do_qat(m2, full_train_loader, valid_loader, device, epochs=args.qat_epochs)
    m2_metrics = evaluate(m2, test_loader, device)
    m2_flops, m2_params, m2_mem = measure_model_complexity(m2, input_size=(3,args.img_size,args.img_size), device=device)
    m2_infer = measure_inference_time(m2, test_loader, device=device)
    print("M2 metrics:", m2_metrics)

    m2p_metrics = None
    m2p_flops = m2p_params = m2p_mem = None
    m2p_infer = None
    if args.do_kd:
        print("\nStarting KD: teacher=baseline_model, student=M2")
        # Hỗ trợ ensemble teacher nếu truyền danh sách models
        if args.teacher_ensemble:
            teacher_list = [baseline_model, m1, m2]
        else:
            teacher_list = None
        student = CNNFromSpec(best_g_spec, num_classes=num_classes, use_depthwise=args.nas_use_depthwise, dropout=args.nas_dropout).to(device)
        student = distill_train(
            baseline_model, student, full_train_loader, valid_loader, device,
            epochs=args.kd_epochs, lr=1e-3, T=args.kd_T, alpha=args.kd_alpha,
            teacher_ensemble=teacher_list if args.teacher_ensemble else None
        )
        m2p_metrics = evaluate(student, test_loader, device)
        m2p_flops, m2p_params, m2p_mem = measure_model_complexity(student, input_size=(3,args.img_size,args.img_size), device=device)
        m2p_infer = measure_inference_time(student, test_loader, device=device)

    header = ["model","acc","prec","rec","f1","params","flops","mem_bytes","infer_time(s/sample)"]
    rows = []
    rows.append(["M (baseline)"] + [f"{x:.4f}" for x in baseline_metrics] + [str(baseline_complex[1]), f"{baseline_complex[0]:.2f}", str(baseline_complex[2]), f"{baseline_complex[3]:.6f}"])
    rows.append(["M1 (QNAS)"] + [f"{x:.4f}" for x in m1_metrics] + [str(m1_params), f"{m1_flops:.2f}", str(m1_mem), f"{m1_infer:.6f}"])
    rows.append(["M2 (GA)"] + [f"{x:.4f}" for x in m2_metrics] + [str(m2_params), f"{m2_flops:.2f}", str(m2_mem), f"{m2_infer:.6f}"])
    if m2p_metrics is not None:
        rows.append(["M2' (GA+KD)"] + [f"{x:.4f}" for x in m2p_metrics] + [str(m2p_params), f"{m2p_flops:.2f}", str(m2p_mem), f"{m2p_infer:.6f}"])

    print("\n=== FINAL RESULTS ===")
    print("\t".join(header))
    for r in rows:
        print("\t".join(r))

    out_csv = args.output_csv
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in rows:
            writer.writerow(r)
    print(f"\nSaved summary to {out_csv}")

    print("\nArchitectures:")
    print("Baseline:", args.resnet_variant)
    print("M1 (QNAS) spec:", best_q_spec)
    print("M2 (GA) spec:", best_g_spec)
    if args.do_kd:
        print("M2' is distilled M2 (same spec as M2, trained with KD)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="../Data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--valid_split", type=float, default=0.125)
    parser.add_argument("--test_split", type=float, default=0.125)
    parser.add_argument("--q_episodes", type=int, default=20)
    parser.add_argument("--ga_pop", type=int, default=8)
    parser.add_argument("--ga_gens", type=int, default=6)
    parser.add_argument("--max_layers", type=int, default=3)
    parser.add_argument("--proxy_epochs", type=int, default=5)
    parser.add_argument("--nas_use_depthwise", action="store_true", help="Dùng depthwise separable convolution trong NAS")
    parser.add_argument("--nas_dropout", type=float, default=0.1, help="Dropout rate cho các NAS model")
    parser.add_argument("--resnet_variant", type=str, default="resnet50", choices=["resnet18","resnet50","mobilenet_v2"])
    parser.add_argument("--resnet_epochs", type=int, default=100)   # Teacher ResNet train lâu hơn → >95% acc
    parser.add_argument("--final_epochs", type=int, default=80)     # Student KD retrain lâu hơn
    parser.add_argument("--do_kd", action="store_true")
    parser.add_argument("--kd_T", type=float, default=3.0)          # nhiệt độ KD
    parser.add_argument("--kd_alpha", type=float, default=0.6)      # trọng số KD loss
    parser.add_argument("--kd_epochs", type=int, default=80)        # số epoch KD
    parser.add_argument("--kd_use_val_for_teacher", action="store_true")
    parser.add_argument("--output_csv", type=str, default="results_summary.csv")
    # Tối ưu hóa thuật toán & huấn luyện
    parser.add_argument("--early_stopping", action="store_true")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--dynamic_lr", type=str, default="cosine", choices=[None, "cosine", "plateau"])
    parser.add_argument("--use_amp", action="store_true", help="Enable automatic mixed precision")
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    # Pruning, quantization
    parser.add_argument("--do_prune", action="store_true")
    parser.add_argument("--prune_amount", type=float, default=0.2)
    parser.add_argument("--do_qat", action="store_true")
    parser.add_argument("--qat_epochs", type=int, default=3)
    # Distillation advanced
    parser.add_argument("--teacher_ensemble", action="store_true")
    args = parser.parse_args()
    main(args)
