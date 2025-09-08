import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np

def mixup_data(x, y, alpha=1.0, device='cpu'):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0.:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def cutmix_data(x, y, alpha=1.0, device='cpu'):
    '''Returns cutmix inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.
    batch_size, _, h, w = x.size()
    index = torch.randperm(batch_size).to(device)
    # bounding box
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)
    cx = np.random.randint(w)
    cy = np.random.randint(h)
    bbx1 = np.clip(cx - cut_w // 2, 0, w)
    bby1 = np.clip(cy - cut_h // 2, 0, h)
    bbx2 = np.clip(cx + cut_w // 2, 0, w)
    bby2 = np.clip(cy + cut_h // 2, 0, h)
    x_cut = x.clone()
    x_cut[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
    y_a, y_b = y, y[index]
    return x_cut, y_a, y_b, lam

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n = pred.size(1)
        log_preds = nn.functional.log_softmax(pred, dim=1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_preds)
            true_dist.fill_(self.smoothing / (n - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), 1 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * log_preds, dim=1))

def train_full(
    model, train_loader, valid_loader, criterion, optimizer, device, epochs=5,
    early_stopping=False, patience=7, monitor='f1', min_delta=1e-4,
    grad_accum_steps=1, scheduler=None,
    use_mixup=False, mixup_alpha=0.4,
    use_cutmix=False, cutmix_alpha=1.0,
    use_amp=False
):
    model = model.to(device)
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == 'cuda' else None

    best_metric = -float('inf')
    stop_counter = 0
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        count = 0
        optimizer.zero_grad()
        for i, (xb, yb) in enumerate(train_loader):
            xb, yb = xb.to(device), yb.to(device)
            if use_mixup:
                xb, y_a, y_b, lam = mixup_data(xb, yb, alpha=mixup_alpha, device=device)
            elif use_cutmix:
                xb, y_a, y_b, lam = cutmix_data(xb, yb, alpha=cutmix_alpha, device=device)
            else:
                y_a = y_b = yb
                lam = 1.0

            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                out = model(xb)
                if use_mixup or use_cutmix:
                    loss = lam * criterion(out, y_a) + (1 - lam) * criterion(out, y_b)
                else:
                    loss = criterion(out, yb)

            if scaler:
                scaler.scale(loss).backward()
                if (i+1) % grad_accum_steps == 0 or (i+1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                loss.backward()
                if (i+1) % grad_accum_steps == 0 or (i+1) == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad()
            total_loss += loss.item()
            count += 1

        avg_loss = total_loss / max(1, count)
        acc, prec, rec, f1 = evaluate(model, valid_loader, device)
        history.append((acc, prec, rec, f1))
        print(f"[train_full] epoch {epoch+1}/{epochs} loss={avg_loss:.4f} valid_acc={acc:.4f} valid_f1={f1:.4f}")

        # LR scheduler
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(f1)
            else:
                scheduler.step()

        # Early stopping
        metric_map = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1}
        current_metric = metric_map.get(monitor, f1)
        if early_stopping:
            if current_metric > best_metric + min_delta:
                best_metric = current_metric
                stop_counter = 0
            else:
                stop_counter += 1
                if stop_counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch+1}!")
                    break
    return acc, prec, rec, f1

def evaluate(model, loader, device):
    model = model.to(device)
    model.eval()
    preds = []
    labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            pred = out.argmax(1).cpu().numpy()
            preds.extend(pred)
            labels.extend(yb.cpu().numpy())
    if len(labels) == 0:
        return 0.0, 0.0, 0.0, 0.0
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="macro", zero_division=0)
    rec = recall_score(labels, preds, average="macro", zero_division=0)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return acc, prec, rec, f1