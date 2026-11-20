import copy
import math

import torch
from torch import nn


MONO_WEIGHT = 0.005
TREND_WEIGHT = 0.01
_EFF_MONO = MONO_WEIGHT
_EFF_TREND = TREND_WEIGHT


def _mono_trend_loss(pred, y, cycles, bat_idx):
    if cycles is None or bat_idx is None:
        return pred.new_tensor(0.0)
    bats = torch.unique(bat_idx.view(-1))
    (loss_mono, loss_trend) = ([], [])
    for b in bats:
        m = bat_idx.view(-1) == b
        if m.sum() < 3:
            continue
        c = cycles[m].view(-1)
        p = pred[m].view(-1)
        t = y[m].view(-1)
        order = torch.argsort(c)
        dp = p[order][1:] - p[order][:-1]
        dt = t[order][1:] - t[order][:-1]
        if _EFF_MONO > 0:
            loss_mono.append(torch.relu(dp).mean())
        if _EFF_TREND > 0:
            loss_trend.append(torch.relu(-dp * dt).mean())
    total = pred.new_tensor(0.0)
    if loss_mono:
        total = total + _EFF_MONO * torch.stack(loss_mono).mean()
    if loss_trend:
        total = total + _EFF_TREND * torch.stack(loss_trend).mean()
    return total



def predict(model, loader, device):
    model.eval()
    truth, predictions, cycles = [], [], []
    with torch.inference_mode():
        for x, y, cycle, _ in loader:
            prediction = model(x.to(device, non_blocking=True))["soh"]
            truth.append(y.reshape(-1))
            predictions.append(prediction.reshape(-1).cpu())
            cycles.append(cycle.reshape(-1))
    return tuple(torch.cat(parts).numpy() for parts in (truth, predictions, cycles))


def fit(model, training, validation, device, preset):
    global _EFF_MONO, _EFF_TREND
    optimizer = torch.optim.AdamW(model.parameters(), lr=preset["lr"], weight_decay=1e-4)
    warmup = preset["warmup"]
    learning_rate = preset["lr"]

    def schedule(step):
        if step < warmup:
            return (1e-4 + (learning_rate - 1e-4) * step / warmup) / learning_rate
        progress = min(1.0, (step - warmup) / max(1, preset["schedule"] - warmup))
        final = 1e-6 / learning_rate
        return final + (1 - final) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    criterion = nn.MSELoss()
    ema, best_state = None, None
    best_mse = float("inf")
    for epoch in range(1, preset["epochs"] + 1):
        model.train()
        ramp = min(1.0, epoch / 40)
        _EFF_MONO, _EFF_TREND = MONO_WEIGHT * ramp, TREND_WEIGHT * ramp
        total, count = 0.0, 0
        for x, y, cycles, groups in training:
            x, y, cycles, groups = (part.to(device, non_blocking=True) for part in (x, y, cycles, groups))
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)["soh"]
            loss = criterion(prediction, y) + _mono_trend_loss(prediction, y, cycles, groups)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if preset["ema"] is not None:
                ema = _ema_update(ema, model, mu=preset["ema"])
            total += loss.item() * len(x)
            count += len(x)
        scheduler.step()
        message = f"Epoch {epoch}/{preset['epochs']}: loss={total / count:.6f}"
        if validation is not None:
            current = copy.deepcopy(model.state_dict()) if ema is not None else None
            if ema is not None:
                model.load_state_dict(ema)
            truth, prediction, _ = predict(model, validation, device)
            mse = float(((truth - prediction) ** 2).mean())
            if mse < best_mse:
                best_mse, best_state = mse, copy.deepcopy(model.state_dict())
            if current is not None:
                model.load_state_dict(current)
            message += f", val_mse={mse:.6f}"
        print(message, flush=True)
    weights = best_state if validation is not None else ema
    if weights is not None:
        model.load_state_dict(weights)



@torch.no_grad()
def _ema_update(ema_state: dict, model: nn.Module, mu: float=0.999):
    cur = model.state_dict()
    if ema_state is None:
        ema_state = {}
        for (k, v) in cur.items():
            if torch.is_tensor(v):
                ema_state[k] = v.detach().clone()
        return ema_state
    for (k, v) in cur.items():
        if not torch.is_tensor(v):
            continue
        if k not in ema_state:
            ema_state[k] = v.detach().clone()
            continue
        if v.is_floating_point():
            if ema_state[k].dtype != v.dtype:
                ema_state[k] = ema_state[k].to(dtype=v.dtype)
            ema_state[k].mul_(mu).add_(v.detach(), alpha=1 - mu)
        else:
            ema_state[k] = v.detach().clone()
    return ema_state
