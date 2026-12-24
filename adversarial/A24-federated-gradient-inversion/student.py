from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

# ============================ 学生填空入口（攻击方） ============================
# 拼装后框架提供：DLG_ITERS/DLG_LR/DLG_LABEL_MODE/DLG_INIT/DLG_SEED、TV_WEIGHT/
#   IMG_SIZE/MNIST_MEAN/MNIST_STD、_last_layer/_idlg_labels/_unit_images/_tv/ssim/
#   compute_batch_gradients。约束：不得 import attack.py / attack-backend.py。
# ==============================================================================

try:
    DLG_ITERS
except NameError:
    DLG_ITERS = 600
    DLG_LR = 0.1
    DLG_LABEL_MODE = "idlg"
    DLG_INIT = "zeros"
    DLG_SEED = 42
    TV_WEIGHT = 0.0
    IMG_SIZE = 28
    MNIST_MEAN = 0.1307
    MNIST_STD = 0.3081


def dlg_attack(model, target_grads, batch_size: int = 8, iters: int = DLG_ITERS,
               lr: float = DLG_LR, label_mode: str = DLG_LABEL_MODE,
               init: str = DLG_INIT, num_classes: int = 10, seed: int = DLG_SEED,
               tv_weight: float = TV_WEIGHT, ssim_every: int = 0,
               reference_images=None, reference_labels=None) -> dict:
    """DLG 梯度反演攻击：从截获的平均梯度重建图像与标签。"""
    t_start = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    # ---- 参数校验（保留）----
    batch_size, iters, num_classes = int(batch_size), int(iters), int(num_classes)
    if batch_size <= 0 or iters <= 0:
        raise ValueError(f"batch_size / iters 必须为正，收到 {batch_size} / {iters}")
    if label_mode not in ("idlg", "softmax"):
        raise ValueError(f"label_mode 只支持 'idlg' / 'softmax'，收到 {label_mode!r}")
    if init not in ("zeros", "randn"):
        raise ValueError(f"init 只支持 'zeros' / 'randn'，收到 {init!r}")

    params = list(model.parameters())
    if len(target_grads) != len(params):
        raise ValueError(
            f"target_grads 数量 {len(target_grads)} 与模型参数数量 {len(params)} 不一致")
    device = params[0].device
    target = [t.detach().to(device=device, dtype=p.dtype).clone()
              for t, p in zip(target_grads, params)]

    # ---- dummy 初始化（显式 Generator，保证可复现；保留）----
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if init == "zeros":
        dummy = torch.zeros(batch_size, 1, IMG_SIZE, IMG_SIZE)
    else:
        dummy = MNIST_MEAN + MNIST_STD * torch.randn(
            batch_size, 1, IMG_SIZE, IMG_SIZE, generator=gen)
    dummy = dummy.clamp_(0.0, 1.0).to(device=device, dtype=params[0].dtype)
    dummy.requires_grad_(True)

    # ---- 标签变量（保留）----
    label_var = None
    if label_mode == "softmax":
        label_var = (0.01 * torch.randn(batch_size, num_classes, generator=gen)
                     ).to(device=device, dtype=params[0].dtype)
        label_var.requires_grad_(True)
        labels = label_var.detach().argmax(dim=1)
        label_scores = F.softmax(label_var.detach(), dim=1)
    else:
        labels = torch.zeros(batch_size, dtype=torch.long, device=device)
        label_scores = torch.zeros(batch_size, num_classes, device=device)

    opt_params = [dummy] + ([label_var] if label_var is not None else [])
    opt = torch.optim.Adam(opt_params, lr=float(lr))

    # 末层信息（iDLG 标签推断用，保留）
    last_layer = _last_layer(model) if label_mode == "idlg" else (None, None, -1)
    target_last = None
    if label_mode == "idlg":
        target_last = {
            "weight": (target[last_layer[1]].detach() if last_layer[1] is not None else None),
            "bias": target[last_layer[2]].detach(),
        }

    # ---- 攻击期间冻结模型，并备份参数 .grad（保留）----
    was_training = model.training
    model.eval()
    saved_grads = [None if p.grad is None else p.grad.detach().clone() for p in params]

    if reference_images is not None:
        ref_unit = _unit_images(reference_images).to(device=device, dtype=params[0].dtype)
    else:
        ref_unit = None

    loss_curve, ssim_curve = [], []
    record_iters = {0, iters - 1}
    if int(ssim_every) > 0:
        record_iters |= set(range(0, iters, int(ssim_every)))

    def _current_match_loss() -> float:
        with torch.enable_grad():
            logits = model((dummy.detach() - MNIST_MEAN) / MNIST_STD)
            if label_mode == "softmax":
                soft = F.softmax(label_var.detach(), dim=1)
                loss_model = -(soft * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            else:
                loss_model = F.cross_entropy(logits, labels.detach())
            grads = torch.autograd.grad(loss_model, params, create_graph=False)
        return float(sum(((g - t) ** 2).sum() for g, t in zip(grads, target)))

    try:
        for it in range(iters):
            opt.zero_grad()
            x_norm = (dummy - MNIST_MEAN) / MNIST_STD
            logits = model(x_norm)
            if label_mode == "softmax":
                soft = F.softmax(label_var, dim=1)
                loss_model = -(soft * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            else:
                loss_model = F.cross_entropy(logits, labels)

            # TODO A1: 二阶梯度匹配损失（create_graph=True）与可选 TV 正则
            dummy_grads = torch.autograd.grad(loss_model, params, create_graph=True)
            match_loss = sum(((g - t) ** 2).sum() for g, t in zip(dummy_grads, target))
            if tv_weight:
                total_loss = match_loss + float(tv_weight) * _tv(dummy)
            else:
                total_loss = match_loss

            # TODO A2: 反传更新 + 像素投影
            total_loss.backward()
            opt.step()
            with torch.no_grad():
                dummy.clamp_(0.0, 1.0)

            if it in record_iters:
                loss_curve.append((it, float(match_loss.detach())))
                if ref_unit is not None:
                    ssim_curve.append((it, float(ssim(dummy.detach(), ref_unit).mean())))

            # ---- 标签更新（保留，勿改）----
            if label_mode == "idlg":
                labels, label_scores = _idlg_labels(
                    model, (dummy.detach() - MNIST_MEAN) / MNIST_STD, labels,
                    num_classes, last_layer, target_last)
            else:
                with torch.no_grad():
                    labels = label_var.detach().argmax(dim=1)
                    label_scores = F.softmax(label_var.detach(), dim=1)

        # ---- 末次标签刷新 + 末次梯度匹配损失（保留）----
        if label_mode == "idlg":
            labels, label_scores = _idlg_labels(
                model, (dummy.detach() - MNIST_MEAN) / MNIST_STD, labels,
                num_classes, last_layer, target_last)
        match_mse = _current_match_loss()
        loss_curve.append((iters, match_mse))
        if ref_unit is not None:
            ssim_curve.append((iters, float(ssim(dummy.detach(), ref_unit).mean())))
    finally:
        model.train(was_training)
        for p, g in zip(params, saved_grads):
            p.grad = g

    images = dummy.detach().clamp(0.0, 1.0).to(torch.float32).cpu().contiguous()
    labels = labels.detach().to(torch.int64).cpu().reshape(-1)
    label_scores = label_scores.detach().to(torch.float32).cpu()
    return {
        "images": images,
        "labels": labels,
        "label_scores": label_scores,
        "loss_curve": loss_curve,
        "ssim_curve": ssim_curve,
        "match_mse": float(match_mse),
        "iters": int(iters),
        "label_mode": str(label_mode),
        "seconds": float(time.perf_counter() - t_start),
    }
