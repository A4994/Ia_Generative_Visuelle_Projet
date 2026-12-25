"""CVAE, GAN conditionnel et générateur conditionné par masque."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import spectral_norm
from .data import *

def n_down(size): return int(math.log2(size // 4))        # nb de convolutions stride 2 pour atteindre 4x4

def widths(size, ch=64): return [min(ch * 2 ** i, ch * 8) for i in range(n_down(size))]

class CVAE(nn.Module):
    def __init__(self, C, K, zdim, size, ch=None):
        super().__init__(); ch = ch or GEN_CH
        self.K, self.zdim = K, zdim
        chs = widths(size, ch); enc = []; cin = C + K
        for c in chs: enc += [nn.Conv2d(cin, c, 4, 2, 1), nn.BatchNorm2d(c), nn.LeakyReLU(0.2, True)]; cin = c
        self.enc = nn.Sequential(*enc); self.c_last = cin
        self.fc_mu = nn.Linear(cin * 16, zdim); self.fc_lv = nn.Linear(cin * 16, zdim)
        self.fc_dec = nn.Linear(zdim + K, cin * 16)
        dec = [nn.BatchNorm2d(cin), nn.ReLU(True)]
        for c in chs[::-1][1:]: dec += [nn.ConvTranspose2d(cin, c, 4, 2, 1), nn.BatchNorm2d(c), nn.ReLU(True)]; cin = c
        dec += [nn.ConvTranspose2d(cin, C, 4, 2, 1), nn.Tanh()]
        self.dec = nn.Sequential(*dec)
    def encode(self, x, y):
        oh = F.one_hot(y, self.K).float()[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
        h = self.enc(torch.cat([x, oh], 1)).flatten(1)
        return self.fc_mu(h), self.fc_lv(h).clamp(-10, 10)
    def decode(self, z, y):
        h = self.fc_dec(torch.cat([z, F.one_hot(y, self.K).float()], 1)).view(len(z), self.c_last, 4, 4)
        return self.dec(h)
    def forward(self, x, y):
        mu, lv = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.decode(z, y), mu, lv

class Gen(nn.Module):
    def __init__(self, C, K, zdim, size, ch=None, emb=64):
        super().__init__(); ch = ch or GEN_CH
        chs = widths(size, ch)[::-1]; self.c0 = chs[0]
        self.emb = nn.Embedding(K, emb); self.fc = nn.Linear(zdim + emb, self.c0 * 16)
        net = [nn.BatchNorm2d(self.c0), nn.ReLU(True)]; cin = self.c0
        for c in chs[1:]: net += [nn.ConvTranspose2d(cin, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True)]; cin = c
        net += [nn.ConvTranspose2d(cin, C, 4, 2, 1), nn.Tanh()]
        self.net = nn.Sequential(*net)
    def forward(self, z, y):
        return self.net(self.fc(torch.cat([z, self.emb(y)], 1)).view(len(z), self.c0, 4, 4))

class Disc(nn.Module):
    def __init__(self, C, K, size, ch=None):
        super().__init__(); ch = ch or GEN_CH
        chs = widths(size, ch); layers = []; cin = C
        for c in chs: layers += [spectral_norm(nn.Conv2d(cin, c, 4, 2, 1)), nn.LeakyReLU(0.2, True)]; cin = c
        self.body = nn.Sequential(*layers)
        self.lin = spectral_norm(nn.Linear(cin, 1)); self.emb = spectral_norm(nn.Embedding(K, cin))
    def forward(self, x, y):
        h = self.body(x).sum((2, 3))
        return self.lin(h).squeeze(1) + (self.emb(y) * h).sum(1)

class MaskGen(nn.Module):
    def __init__(self, C, K, nz=8, ch=32):
        super().__init__(); self.K, self.nz = K, nz; cin = 1 + K + nz
        down = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, True))
        up   = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.d1, self.d2, self.d3, self.d4 = down(cin, ch), down(ch, ch * 2), down(ch * 2, ch * 4), down(ch * 4, ch * 8)
        self.u1, self.u2, self.u3 = up(ch * 8, ch * 4), up(ch * 8, ch * 2), up(ch * 4, ch)
        self.out = nn.Sequential(nn.ConvTranspose2d(ch * 2, C, 4, 2, 1), nn.Tanh())
    def forward(self, mask, y, z=None):
        B, _, H, W = mask.shape
        oh = F.one_hot(y, self.K).float()[:, :, None, None].expand(-1, -1, H, W)
        if z is None: z = torch.randn(B, self.nz, device=mask.device)
        x = torch.cat([mask, oh, z[:, :, None, None].expand(-1, -1, H, W)], 1)
        d1 = self.d1(x); d2 = self.d2(d1); d3 = self.d3(d2); d4 = self.d4(d3)
        u1 = self.u1(d4); u2 = self.u2(torch.cat([u1, d3], 1)); u3 = self.u3(torch.cat([u2, d2], 1))
        return self.out(torch.cat([u3, d1], 1))

class PatchD(nn.Module):
    def __init__(self, C, K, ch=64):
        super().__init__()
        self.net = nn.Sequential(spectral_norm(nn.Conv2d(C + 1 + K, ch, 4, 2, 1)), nn.LeakyReLU(0.2, True),
                                 spectral_norm(nn.Conv2d(ch, ch * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True),
                                 spectral_norm(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)), nn.LeakyReLU(0.2, True),
                                 spectral_norm(nn.Conv2d(ch * 4, 1, 3, 1, 1)))
    def forward(self, x): return self.net(x)
