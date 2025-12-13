import math, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .singlestreamnet import SingleStreamNet
import numpy as np


def torch_pad_nan(arr, left=0, right=0, dim=0):
    if left > 0:
        padshape = list(arr.shape)
        padshape[dim] = left
        arr = torch.cat((torch.full(padshape, np.nan), arr), dim=dim)
    if right > 0:
        padshape = list(arr.shape)
        padshape[dim] = right
        arr = torch.cat((arr, torch.full(padshape, np.nan)), dim=dim)
    return arr


class LearnableFourierLayer(nn.Module):
    def __init__(self, T, E):
        super().__init__()
        self.freq = nn.Parameter(torch.linspace(0, math.pi, E))
        self.phase = nn.Parameter(torch.zeros(E))

    def forward(self, x):
        B, T, E = x.shape
        t = torch.arange(T, device=x.device).float()
        sin = torch.sin(t[None, :, None] * self.freq + self.phase)
        cos = torch.cos(t[None, :, None] * self.freq + self.phase)
        return x * cos, x * sin


class TDCBlock(nn.Module):
    def __init__(self, online_net, momentum_net, dim=128):
        super().__init__()
        self.K = 256
        self.m = 0.999
        self.T = 0.07

        self.online_net = online_net
        self.momentum_net = momentum_net
        self.freq_layer = LearnableFourierLayer(None, dim)

        self.online_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.momentum_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

        for p_o, p_m in zip(self.online_net.parameters(), self.momentum_net.parameters()):
            p_m.data.copy_(p_o.data)
            p_m.requires_grad = False

        for p_o, p_m in zip(self.online_head.parameters(), self.momentum_head.parameters()):
            p_m.data.copy_(p_o.data)
            p_m.requires_grad = False

        self.register_buffer("queue", F.normalize(torch.randn(dim, self.K), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    def compute_loss(self, q, k, negs):
        l_pos = torch.einsum("nc,nc->n", q, k).unsqueeze(1)
        l_neg = torch.einsum("nc,ck->nk", q, negs)
        logits = torch.cat([l_pos, l_neg], dim=1) / self.T
        labels = torch.zeros(logits.size(0), device=logits.device, dtype=torch.long)
        return F.cross_entropy(logits, labels)

    def instance_contrastive_loss(self, z1, z2):
        B, T = z1.size(0), z1.size(1)
        z = torch.cat([z1, z2], dim=0).transpose(0, 1)
        sim = z @ z.transpose(1, 2)
        logits = torch.tril(sim, -1)[:, :, :-1] + torch.triu(sim, 1)[:, :, 1:]
        logits = -F.log_softmax(logits, dim=-1)
        i = torch.arange(B, device=z.device)
        return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2

    def forward(self, x):
        q_t, q_s = self.online_net(x)

        qr, qi = self.freq_layer(q_s)
        q_psd = qr ** 2 + qi ** 2
        q_phase = torch.atan2(qi, qr + 1e-8)

        with torch.no_grad():
            self._momentum_update()
            k_t, k_s = self.momentum_net(x)

        loss = self.compute_loss(q_t, k_t, self.queue.clone().detach())
        self._dequeue_and_enqueue(k_t)

        kr, ki = self.freq_layer(k_s)
        k_psd = kr ** 2 + ki ** 2
        k_phase = torch.atan2(ki, kr + 1e-8)

        loss += (
            self.instance_contrastive_loss(q_psd, k_psd)
            + self.instance_contrastive_loss(q_phase, k_phase)
        ) / 2

        return loss

    @torch.no_grad()
    def _momentum_update(self):
        for p_o, p_m in zip(self.online_net.parameters(), self.momentum_net.parameters()):
            p_m.data = p_m.data * self.m + p_o.data * (1 - self.m)

        for p_o, p_m in zip(self.online_head.parameters(), self.momentum_head.parameters()):
            p_m.data = p_m.data * self.m + p_o.data * (1 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        b = keys.size(0)
        ptr = int(self.queue_ptr)
        self.queue[:, ptr:ptr + b] = keys.T
        self.queue_ptr[0] = (ptr + b) % self.K


class TDCNet:
    def __init__(self):
        self.net = SingleStreamNet(
            input_dims=32,
            output_dims=320,
            length=3000,
            hidden_dims=128,
            depth=5,
        ).cuda()

        self.tdc = TDCBlock(
            self.net,
            copy.deepcopy(self.net),
            dim=self.net.component_dims,
        ).cuda()

        self.n_epochs = 0
        self.batch_size = 32

    def fit(self, train_data, n_epochs=50):
        loader = DataLoader(
            train_data,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
        )

        optim = torch.optim.SGD(
            [p for p in self.tdc.parameters() if p.requires_grad],
            lr=0.01,
            momentum=0.9,
            weight_decay=1e-4,
        )

        log = []
        while self.n_epochs < n_epochs:
            loss_sum, n = 0.0, 0
            for x in loader:
                optim.zero_grad()
                loss = self.tdc(x)
                loss.backward()
                optim.step()
                loss_sum += loss.item()
                n += 1

            loss_sum /= n
            log.append(loss_sum)
            print(f"Epoch {self.n_epochs}: loss={loss_sum:.4f}")
            self.n_epochs += 1

        return log
