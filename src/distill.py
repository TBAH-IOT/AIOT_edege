import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from train_eval import evaluate

def distill_train(
    teacher, student, train_loader, valid_loader, device,
    epochs=5, lr=1e-3, T=4.0, alpha=0.5, verbose=True,
    teacher_ensemble=None
):
    """
    Distill teacher -> student. Nếu teacher_ensemble là list, sẽ lấy softmax trung bình của nhiều teacher.
    Loss = alpha * CE(student, labels) + (1-alpha) * T^2 * KLDiv(softmax_teacher/T || log_softmax_student/T)
    """
    student = student.to(device)
    opt = optim.Adam(student.parameters(), lr=lr)
    ce = torch.nn.CrossEntropyLoss()
    kl = torch.nn.KLDivLoss(reduction="batchmean")
    if teacher_ensemble is not None:
        teacher_ensemble = [t.eval().to(device) for t in teacher_ensemble]
    else:
        teacher = teacher.to(device)
        teacher.eval()

    for epoch in range(epochs):
        student.train()
        running = 0.0
        for xb, yb in tqdm(train_loader, desc=f"KD epoch {epoch+1}/{epochs}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            s_logits = student(xb)
            with torch.no_grad():
                if teacher_ensemble is not None:
                    logits = [t(xb) for t in teacher_ensemble]
                    t_logits = sum(F.softmax(l/T, dim=1) for l in logits) / len(logits)
                else:
                    t_logits = F.softmax(teacher(xb)/T, dim=1)
            loss_ce = ce(s_logits, yb)
            if teacher_ensemble is not None:
                loss_kd = kl(F.log_softmax(s_logits / T, dim=1), t_logits) * (T * T)
            else:
                loss_kd = kl(F.log_softmax(s_logits / T, dim=1), t_logits) * (T * T)
            loss = alpha * loss_ce + (1.0 - alpha) * loss_kd
            loss.backward()
            opt.step()
            running += loss.item()
        if verbose:
            print(f"[KD] epoch {epoch+1}/{epochs} avg_loss={running/len(train_loader):.4f}")
        if valid_loader is not None:
            val_metrics = evaluate(student, valid_loader, device)
            if verbose:
                print(f"  Valid metrics: Acc={val_metrics[0]:.4f} Prec={val_metrics[1]:.4f} Rec={val_metrics[2]:.4f} F1={val_metrics[3]:.4f}")

    return student