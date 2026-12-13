
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

#Complex-valued building blocks
class CLinear(nn.Module):
    def __init__(self, d_in, d_out, bias=True):
        super().__init__()
        s = 1.0 / math.sqrt(2 * d_in)
        self.Wr = nn.Parameter(torch.randn(d_out, d_in) * s)
        self.Wi = nn.Parameter(torch.randn(d_out, d_in) * s)
        self.b = nn.Parameter(torch.zeros(d_out, 2)) if bias else None

    def forward(self, z):
        r = F.linear(z.real, self.Wr) - F.linear(z.imag, self.Wi)
        i = F.linear(z.real, self.Wi) + F.linear(z.imag, self.Wr)
        if self.b is not None:
            r, i = r + self.b[:, 0], i + self.b[:, 1]
        return torch.complex(r, i)

class ModReLU(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, z):
        m = z.abs()
        return z * F.relu(m + self.b) / (m + 1e-6)

class CNorm(nn.Module):
    def forward(self, z):
        z = z - z.mean(-1, keepdim=True)
        return z / (z.abs().pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()

class CAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (CLinear(d, d) for _ in range(4))

    def forward(self, z):
        B, T, _ = z.shape
        split = lambda t: t.view(B, T, self.h, self.dh).transpose(1, 2)
        q, k, v = split(self.q(z)), split(self.k(z)), split(self.v(z))
        w = (torch.einsum("bhid,bhjd->bhij", q, k.conj()).real / math.sqrt(self.dh)).softmax(-1)
        out = torch.complex(w @ v.real, w @ v.imag)
        return self.o(out.transpose(1, 2).reshape(B, T, -1))

class CBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = CNorm(), CNorm()
        self.attn = CAttention(d, heads)
        self.ffn = nn.Sequential(CLinear(d, 2 * d), ModReLU(2 * d), CLinear(2 * d, d))

    def forward(self, z):
        z = z + self.attn(self.n1(z))
        return z + self.ffn(self.n2(z))

#Encoder
class ComplexEncoder(nn.Module):
    def __init__(self, n_ant, d, layers, heads, ctx):
        super().__init__()
        self.inp = CLinear(n_ant + 1, d)
        self.pos = nn.Parameter(torch.randn(n_ant, d, 2) * 0.02)
        self.blocks = nn.ModuleList(CBlock(d, heads) for _ in range(layers))
        self.pool_q = nn.Parameter(torch.randn(d, 2) * 0.02)
        self.head = nn.Sequential(nn.Linear(2 * d + 1, ctx), nn.GELU(), nn.Linear(ctx, ctx))

    def forward(self, x, log_power):
        x = x / x.abs().pow(2).sum(-1, keepdim=True).sqrt()       
        R = x.unsqueeze(-1) * x.conj().unsqueeze(-2)           
        tok = torch.cat([x.unsqueeze(-1), R], dim=-1)               
        h = self.inp(tok) + torch.view_as_complex(self.pos)
        for blk in self.blocks:
            h = blk(h)
        q = torch.view_as_complex(self.pool_q)                        
        w = torch.einsum("btd,d->bt", h, q.conj()).real.softmax(-1)
        g = torch.einsum("bt,btd->bd", w.to(h.dtype), h)
        return self.head(torch.cat([g.real, g.imag, log_power[:, None]], -1))

#Diffusion angle denoiser
def alpha_sigma(tau):
    return torch.cos(0.5 * math.pi * tau), torch.sin(0.5 * math.pi * tau)

class TimeEmb(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.register_buffer("f", torch.exp(torch.linspace(0, math.log(200.0), dim // 2)))

    def forward(self, t):
        a = t[..., None] * self.f
        return torch.cat([a.sin(), a.cos()], -1)

class AngleDenoiser(nn.Module):
    def __init__(self, cond_dim, h, layers, heads):
        super().__init__()
        self.inp, self.temb = nn.Linear(1, h), TimeEmb(64)
        self.cmap = nn.Sequential(nn.Linear(cond_dim + 64, h), nn.SiLU(), nn.Linear(h, 2 * h))
        enc = nn.TransformerEncoderLayer(h, heads, 2 * h, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Linear(h, 1)

    def forward(self, u_t, tau, cond):
        scale, shift = self.cmap(torch.cat([cond, self.temb(tau)], -1)).chunk(2, -1)
        x = self.inp(u_t[..., None]) * (1 + scale[:, None]) + shift[:, None]
        return self.out(self.body(x)).squeeze(-1)

def angle_diffusion_loss(den, cond, u0):
    tau = torch.rand(u0.size(0), device=u0.device)
    al, si = (t[:, None] for t in alpha_sigma(tau))
    eps = torch.randn_like(u0)
    return F.mse_loss(den(al * u0 + si * eps, tau, cond), al * eps - si * u0)

@torch.no_grad()
def ddim_sample(den, cond, K, steps):
    z = torch.randn(cond.size(0), K, device=cond.device)
    taus = torch.linspace(1, 0, steps + 1, device=cond.device)
    for t0, t1 in zip(taus[:-1], taus[1:]):
        v = den(z, t0.expand(z.size(0)), cond)
        al, si = alpha_sigma(t0)
        x0, eps = al * z - si * v, si * z + al * v
        al1, si1 = alpha_sigma(t1)
        z = al1 * x0 + si1 * eps
    return z

#Model
class JointDoAModel(nn.Module):
    def __init__(self, n_ant=16, n_src=4, ctx=128):
        super().__init__()
        self.n_ant, self.n_src = n_ant, n_src
        self.enc_noisy = ComplexEncoder(n_ant, d=64, layers=2, heads=2, ctx=ctx)
        self.enc_clean = ComplexEncoder(n_ant, d=32, layers=1, heads=2, ctx=ctx)
        self.flow = MeanFlowNet(xdim=2 * n_ant, cond_dim=ctx)
        self.den = AngleDenoiser(cond_dim=2 * ctx, h=32, layers=1, heads=2)

    def training_loss(self, x, x_clean, log_power, u0, p_teacher=0.5):
        c_noisy = self.enc_noisy(x, log_power)
        flow_loss = self.flow.loss(x_clean, c_noisy)
        x_hat = self.flow.sample(c_noisy)
        
        use_true = (torch.rand(x.size(0), 1, device=x.device) < p_teacher)
        x_cond = torch.where(use_true, x_clean, x_hat)
        c_clean = self.enc_clean(x_cond, log_power)
        ang_loss = angle_diffusion_loss(self.den, torch.cat([c_noisy, c_clean], -1), u0)
        return flow_loss + ang_loss

    @torch.no_grad()
    def predict(self, x, log_power, n_signal_draws=4, n_angle_draws=8, steps=10):
        B = x.size(0)
        c_noisy = self.enc_noisy(x, log_power).repeat_interleave(n_signal_draws, 0)
        x_hat = self.flow.sample(c_noisy)
        c_clean = self.enc_clean(x_hat, log_power.repeat_interleave(n_signal_draws, 0))
        cond = torch.cat([c_noisy, c_clean], -1).repeat_interleave(n_angle_draws, 0)
        u = ddim_sample(self.den, cond, self.n_src, steps).clamp(-0.999, 0.999)
        theta = torch.asin(u).sort(-1).values.view(B, -1, self.n_src)
        return theta.median(1).values, theta        

#MeanFlow
class MeanFlowNet(nn.Module):
    def __init__(self, xdim, cond_dim, h=64):
        super().__init__()
        self.xdim = xdim
        self.temb = TimeEmb(64)
        self.net = nn.Sequential(nn.Linear(xdim + cond_dim + 128, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, xdim))
    def u(self, z, t, r, c):
        return self.net(torch.cat([z, c, self.temb(t), self.temb(r)], -1))

    def loss(self, x_clean, c):
        x = torch.view_as_real(x_clean).flatten(-2)                
        B, dev = x.size(0), x.device
        a, b = torch.rand(B, device=dev), torch.rand(B, device=dev)
        t, r = torch.maximum(a, b), torch.minimum(a, b)        
        eps = torch.randn_like(x)
        z_t = (1 - t[:, None]) * x + t[:, None] * eps
        v = eps - x
        u, dudt = torch.func.jvp(
            self.u, (z_t, t, r, c),
            (v, torch.ones_like(t), torch.zeros_like(r), torch.zeros_like(c)))
        u_tgt = (v - (t - r)[:, None] * dudt).detach()            
        return ((u - u_tgt) ** 2).sum(-1).mean()

    def sample(self, c):
        z1 = torch.randn(c.size(0), self.xdim, device=c.device)
        one, zero = torch.ones(c.size(0), device=c.device), torch.zeros(c.size(0), device=c.device)
        out = z1 - self.u(z1, one, zero, c)                         
        return torch.view_as_complex(out.view(-1, self.xdim // 2, 2).contiguous())
