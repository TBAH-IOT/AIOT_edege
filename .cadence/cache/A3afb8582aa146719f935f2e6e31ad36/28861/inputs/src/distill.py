import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from train_eval import evaluate

def distill_train(
    teacher, student, train_loader, valid_loader, device,
    epochs=5, lr=1e-3, T=4.0, alpha=0.5, verbose=True,
    teacher_ensemble=None, use_amp=False
):
    """
    Knowledge Distillation training.
    Loss = alpha * CE(student, labels) + (1-alpha) * T^2 * KLDiv(student||teacher)
    Nếu shape output teacher và student không khớp, sẽ tự động xử lý (cắt, pad) để tiếp tục train.
    """
    student = student.to(device)
    opt = optim.Adam(student.parameters(), lr=lr)
    ce = torch.nn.CrossEntropyLoss()
    kl = torch.nn.KLDivLoss(reduction="batchmean")

    # Chuẩn hóa teacher
    if teacher_ensemble is not None:
        teacher_ensemble = [t.eval().to(device) for t in teacher_ensemble]
    else:
        teacher = teacher.to(device)
        teacher.eval()

    # ==== KIỂM TRA SHAPE & TỰ ĐỘNG XỬ LÝ ====
    xb, _ = next(iter(train_loader))
    xb = xb.to(device)
    with torch.no_grad():
        s_logits = student(xb)
        if teacher_ensemble is not None:
            for idx, t in enumerate(teacher_ensemble):
                t_logits = t(xb)
                if t_logits.shape != s_logits.shape:
                    print(f"[WARNING] Teacher ensemble model {idx} output shape {t_logits.shape} != student {s_logits.shape}. Sẽ tự động xử lý shape cho KD.")
        else:
            t_logits = teacher(xb)
            if t_logits.shape != s_logits.shape:
                print(f"[WARNING] Teacher output shape {t_logits.shape} != student {s_logits.shape}. Sẽ tự động xử lý shape cho KD.")

    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == "cuda" else None

    best_acc, best_state = 0.0, None

    for epoch in range(epochs):
        student.train()
        running = 0.0
        for xb, yb in tqdm(train_loader, desc=f"KD epoch {epoch+1}/{epochs}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()

            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                s_logits = student(xb)
                with torch.no_grad():
                    if teacher_ensemble is not None:
                        logits = [t(xb) / T for t in teacher_ensemble]
                        # Tự động xử lý shape: cắt/pad từng teacher cho khớp student
                        adjusted_logits = []
                        for idx, t_log in enumerate(logits):
                            if t_log.shape[1] > s_logits.shape[1]:
                                # Cắt bớt class thừa
                                t_log = t_log[:, :s_logits.shape[1]]
                            elif t_log.shape[1] < s_logits.shape[1]:
                                # Pad thêm class thiếu với -inf (để softmax gần 0)
                                pad_size = s_logits.shape[1] - t_log.shape[1]
                                pad = torch.full((t_log.shape[0], pad_size), float('-inf'), device=t_log.device, dtype=t_log.dtype)
                                t_log = torch.cat([t_log, pad], dim=1)
                            adjusted_logits.append(t_log)
                        t_logits = sum(adjusted_logits) / len(adjusted_logits)
                        t_probs = F.softmax(t_logits, dim=1)
                    else:
                        t_logits = teacher(xb) / T
                        # Tự động xử lý shape: cắt/pad cho khớp student
                        if t_logits.shape[1] > s_logits.shape[1]:
                            t_logits = t_logits[:, :s_logits.shape[1]]
                        elif t_logits.shape[1] < s_logits.shape[1]:
                            pad_size = s_logits.shape[1] - t_logits.shape[1]
                            pad = torch.full((t_logits.shape[0], pad_size), float('-inf'), device=t_logits.device, dtype=t_logits.dtype)
                            t_logits = torch.cat([t_logits, pad], dim=1)
                        t_probs = F.softmax(t_logits, dim=1)

                # Loss CE luôn đúng shape vì yb theo student
                loss_ce = ce(s_logits, yb)
                # KD: logit teacher đã cắt/pad cho khớp student
                loss_kd = kl(F.log_softmax(s_logits / T, dim=1), t_probs) * (T * T)
                loss = alpha * loss_ce + (1.0 - alpha) * loss_kd

            if scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            running += loss.item()

        if verbose:
            print(f"[KD] epoch {epoch+1}/{epochs} avg_loss={running/len(train_loader):.4f}")

        if valid_loader is not None:
            val_metrics = evaluate(student, valid_loader, device)
            if verbose:
                print(f"  Valid metrics: Acc={val_metrics[0]:.4f} Prec={val_metrics[1]:.4f} Rec={val_metrics[2]:.4f} F1={val_metrics[3]:.4f}")
            if val_metrics[0] > best_acc:
                best_acc = val_metrics[0]
                best_state = student.state_dict()

    if best_state is not None:
        student.load_state_dict(best_state)

    return student