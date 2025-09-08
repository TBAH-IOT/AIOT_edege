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
    """
    student = student.to(device)
    opt = optim.Adam(student.parameters(), lr=lr)
    ce = torch.nn.CrossEntropyLoss()
    kl = torch.nn.KLDivLoss(reduction="batchmean")

    # chuẩn hóa teacher
    if teacher_ensemble is not None:
        teacher_ensemble = [t.eval().to(device) for t in teacher_ensemble]
    else:
        teacher = teacher.to(device)
        teacher.eval()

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
                        t_logits = sum(logits) / len(logits)
                        t_probs = F.softmax(t_logits, dim=1)
                    else:
                        t_logits = teacher(xb) / T
                        t_probs = F.softmax(t_logits, dim=1)

                loss_ce = ce(s_logits, yb)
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
