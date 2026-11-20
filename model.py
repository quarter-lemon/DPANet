import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _triple


class ChebyKANLinear(nn.Module):

    def __init__(self, input_dim, output_dim, degree):
        super(ChebyKANLinear, self).__init__()
        self.inputdim = input_dim
        self.outdim = output_dim
        self.degree = degree
        self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1 / (input_dim * (degree + 1)))
        self.register_buffer('arange', torch.arange(0, degree + 1, 1))

    def forward(self, x):
        (b, c_in) = x.shape
        x = x.view((b, c_in, 1)).expand(-1, -1, self.degree + 1)
        x = torch.tanh(x)
        x = torch.tanh(x)
        x = torch.acos(x)
        x = x * self.arange
        x = x.cos()
        y = torch.einsum('bid,iod->bo', x, self.cheby_coeffs)
        y = y.view(-1, self.outdim)
        return y


class ResidualIN1D(nn.Module):

    def __init__(self, num_features: int, eps: float=1e-05, init_rho: float=0.15):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.rho = nn.Parameter(torch.full((num_features,), float(init_rho)))

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=1, keepdim=True)
        x_in = (x - mu) / var.add(self.eps).sqrt()
        rho = torch.sigmoid(self.rho).view(1, 1, -1)
        y_in = self.gamma.view(1, 1, -1) * x_in + self.beta.view(1, 1, -1)
        return rho * y_in + (1.0 - rho) * x


class BasicConv(nn.Module):

    def __init__(self, c_in, c_out, kernel_size, degree, stride=1, padding=0, dilation=1, groups=1, act=False, bn=False, bias=False, dropout=0.0):
        super(BasicConv, self).__init__()
        self.out_channels = c_out
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm1d(c_out) if bn else None
        self.act = nn.GELU() if act else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if self.bn is not None:
            x = self.bn(x)
        x = self.conv(x.transpose(-1, -2)).transpose(-1, -2)
        if self.act is not None:
            x = self.act(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x


class LN(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        return self.ln(x)


class ResidualGate(nn.Module):

    def __init__(self, init=0.0):
        super().__init__()
        self.g = nn.Parameter(torch.tensor(float(init)))

    def forward(self, x, fx):
        return x + torch.sigmoid(self.g) * fx


class MLP(nn.Module):

    def __init__(self, d, hidden, dropout=0.0, act='silu'):
        super().__init__()
        activation = nn.GELU() if act == 'gelu' else nn.SiLU()
        self.net = nn.Sequential(nn.Linear(d, hidden), activation, nn.Dropout(dropout), nn.Linear(hidden, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class PositionalEmbedding(nn.Module):

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term_even = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        div_term_odd = torch.exp(torch.arange(1, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term_even)
        pe[:, 1::2] = torch.cos(position * div_term_odd)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):

    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model, kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class DataEmbedding(nn.Module):

    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()
        self.token_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.token_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class Embedding(nn.Module):

    def __init__(self, patch_length=24, stride=12):
        super(Embedding, self).__init__()
        self.p = patch_length
        self.s = stride
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=patch_length, kernel_size=patch_length, stride=stride, padding=0)

    def forward(self, x):
        (B, L, M) = x.shape
        x = x.reshape(B * M, L, 1)
        x = x.permute(0, 2, 1)
        x_pad = F.pad(x, pad=(0, self.p - self.s), mode='replicate')
        x_emb = self.conv1d(x_pad)
        x_emb = x_emb.permute(0, 2, 1).unsqueeze(-1)
        x_emb = x_emb.reshape(B, x_emb.shape[1], -1, M)
        x_emb_odd = x_emb[:, :, 0::2, :]
        x_emb_even = x_emb[:, :, 1::2, :]
        x_emb = torch.stack([x_emb_odd, x_emb_even], axis=2)
        return x_emb


class TimesBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, num_period=4):
        super(TimesBlock, self).__init__()
        kernel_size = kernel_size
        stride = _triple(stride)
        padding = _triple(padding)
        dilation = _triple(dilation)
        assert stride[0] == 1
        assert padding[0] == 0
        assert dilation[0] == 1
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.num_period = num_period
        self.Wi = nn.Parameter(torch.Tensor(1, out_channels, in_channels, kernel_size[1], kernel_size[2]))
        nn.init.kaiming_uniform_(self.Wi, a=math.sqrt(5))
        self.patch_wise_pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        self.period_conv = nn.Conv1d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.bn_relu = nn.Sequential(nn.BatchNorm1d(in_channels), nn.ReLU(inplace=False))
        self.sequence_wise_pool = nn.AdaptiveAvgPool1d(1)
        self.alpha_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        if self.bias is not None:
            (fan_in, _) = nn.init._calculate_fan_in_and_fan_out(self.Wi)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        (b, c, t, h, w) = x.size()
        res = x
        peri_pool = self.patch_wise_pool(x).view(b, c, t)
        peri_pool = self.period_conv(peri_pool)
        peri_pool = self.bn_relu(peri_pool)
        pooled = peri_pool
        pooled = self.sequence_wise_pool(pooled)
        alpha = self.alpha_conv(pooled).view(b, self.out_channels, 1, 1, 1)
        W_dynamic = self.Wi * (torch.tanh(alpha) + 1.0)
        x = x.view(b, c, t, h * w)
        W_dynamic = W_dynamic.view(b * self.out_channels, c, self.kernel_size[1], self.kernel_size[2])
        output = F.conv2d(x, weight=W_dynamic, stride=self.stride[1:], padding=self.padding[1:], dilation=self.dilation[1:], groups=self.groups)
        output = F.conv_transpose2d(output, weight=W_dynamic, stride=self.stride[1:], padding=self.padding[1:], dilation=self.dilation[1:], groups=self.groups)
        output = output.view(b, self.out_channels, t, h, w)
        output = output + res
        return output


class TDK(nn.Module):

    def __init__(self, c_in: int, seq_len: int, layers: int=2, patch_length: int=6, stride: int=3, dropout: float=0.0):
        super().__init__()
        assert patch_length % 2 == 0, 'patch_length 必须是偶数，否则 odd/even stack 会 shape 对不上'
        self.c_in = c_in
        self.seq_len = seq_len
        self.layers = layers
        self.enc_embedding = DataEmbedding(c_in=c_in, d_model=c_in, dropout=dropout)
        self.thd_reshape = Embedding(patch_length=patch_length, stride=stride)
        self.blocks = nn.ModuleList([TimesBlock(in_channels=c_in, out_channels=c_in, kernel_size=(1, 3, 3)) for _ in range(layers)])
        self.time_proj = nn.Linear(seq_len * 2, seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (B, L, Fd) = x.shape
        assert L == self.seq_len, f'TDK 期望 L={self.seq_len}, 但拿到 L={L}'
        assert Fd == self.c_in, f'TDK 期望 F={self.c_in}, 但拿到 F={Fd}'
        z = self.enc_embedding(x)
        z = self.thd_reshape(z)
        z = z.permute(0, 4, 1, 2, 3)
        for blk in self.blocks:
            z = blk(z)
        z = z.contiguous().view(B, -1, Fd)
        z = self.time_proj(z.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        return z


class ChebyKANLayer(nn.Module):

    def __init__(self, in_features, out_features, order):
        super().__init__()
        self.fc1 = ChebyKANLinear(in_features, out_features, order)

    def forward(self, x):
        (B, N, C) = x.shape
        x = self.fc1(x.reshape(B * N, C))
        x = x.reshape(B, N, -1).contiguous()
        return x


class Multi_KAN(nn.Module):

    def __init__(self, d_model, seq_len, order, dropout: float=0.0):
        super().__init__()
        self.channel_mixer = nn.Sequential(ChebyKANLayer(d_model, d_model, order))
        self.conv = BasicConv(d_model, d_model, kernel_size=3, degree=order, groups=d_model, dropout=dropout)
        self.conv_gate = nn.Parameter(torch.tensor(-2.0))
        self.branch_dropout = float(dropout)

    def forward(self, x):
        x1 = self.channel_mixer(x)
        x2 = self.conv(x)
        if self.branch_dropout > 0:
            x2 = F.dropout(x2, p=self.branch_dropout, training=self.training)
        g = torch.sigmoid(self.conv_gate)
        return x1 + g * x2


class SpecDecomp(nn.Module):

    def __init__(self, configs):
        super(SpecDecomp, self).__init__()
        self.configs = configs

    def forward(self, level_list):
        level_list_reverse = level_list.copy()
        level_list_reverse.reverse()
        out_low = level_list_reverse[0]
        out_high = level_list_reverse[1]
        out_level_list = [out_low]
        for i in range(len(level_list_reverse) - 1):
            out_high_res = self.frequency_interpolation(out_low.transpose(1, 2), self.configs.seq_len // self.configs.down_sampling_window ** (self.configs.down_sampling_layers - i), self.configs.seq_len // self.configs.down_sampling_window ** (self.configs.down_sampling_layers - i - 1)).transpose(1, 2)
            out_high_left = out_high - out_high_res
            out_low = out_high
            if i + 2 <= len(level_list_reverse) - 1:
                out_high = level_list_reverse[i + 2]
            out_level_list.append(out_high_left)
        out_level_list.reverse()
        return out_level_list

    def frequency_interpolation(self, x, seq_len, target_len):
        X = torch.fft.rfft(x, n=seq_len, dim=2)
        K_src = X.size(-1)
        K_tgt = target_len // 2 + 1
        K = min(K_src, K_tgt)
        Y = torch.zeros(x.size(0), x.size(1), K_tgt, dtype=X.dtype, device=X.device)
        Y[..., :K] = X[..., :K]
        y = torch.fft.irfft(Y, n=target_len, dim=2)
        scale = float(target_len) / float(seq_len)
        return y * scale


class SpecMixing(nn.Module):

    def __init__(self, configs):
        super(SpecMixing, self).__init__()
        dropout = float(getattr(configs, 'dropout', 0.0))
        self.configs = configs
        self.interp_gate = nn.Parameter(torch.tensor(-1.0))
        self.interp_dropout = dropout
        self.front_block = Multi_KAN(configs.d_model, self.configs.seq_len // self.configs.down_sampling_window ** self.configs.down_sampling_layers, order=configs.begin_order, dropout=dropout)
        self.front_blocks = torch.nn.ModuleList([Multi_KAN(configs.d_model, self.configs.seq_len // self.configs.down_sampling_window ** (self.configs.down_sampling_layers - i - 1), order=i + configs.begin_order + 1, dropout=dropout) for i in range(configs.down_sampling_layers)])

    def forward(self, level_list):
        level_list_reverse = level_list.copy()
        level_list_reverse.reverse()
        out_low = level_list_reverse[0]
        out_high = level_list_reverse[1]
        out_low = self.front_block(out_low)
        out_level_list = [out_low]
        for i in range(len(level_list_reverse) - 1):
            out_high = self.front_blocks[i](out_high)
            out_high_res = self.frequency_interpolation(out_low.transpose(1, 2), self.configs.seq_len // self.configs.down_sampling_window ** (self.configs.down_sampling_layers - i), self.configs.seq_len // self.configs.down_sampling_window ** (self.configs.down_sampling_layers - i - 1)).transpose(1, 2)
            if self.interp_dropout > 0:
                out_high_res = F.dropout(out_high_res, p=self.interp_dropout, training=self.training)
            alpha = torch.sigmoid(self.interp_gate)
            out_high = out_high + alpha * out_high_res
            out_low = out_high
            if i + 2 <= len(level_list_reverse) - 1:
                out_high = level_list_reverse[i + 2]
            out_level_list.append(out_low)
        out_level_list.reverse()
        return out_level_list

    def frequency_interpolation(self, x, seq_len, target_len):
        X = torch.fft.rfft(x, n=seq_len, dim=2)
        K_src = X.size(-1)
        K_tgt = target_len // 2 + 1
        K = min(K_src, K_tgt)
        Y = torch.zeros(x.size(0), x.size(1), K_tgt, dtype=X.dtype, device=X.device)
        Y[..., :K] = X[..., :K]
        y = torch.fft.irfft(Y, n=target_len, dim=2)
        scale = float(target_len) / float(seq_len)
        return y * scale


class _SDMConfigs:

    def __init__(self, seq_len: int, d_model: int, down_sampling_window: int=3, down_sampling_layers: int=1, begin_order: int=2):
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.down_sampling_window = int(down_sampling_window)
        self.down_sampling_layers = int(down_sampling_layers)
        self.begin_order = int(begin_order)


class SMB(nn.Module):

    def __init__(self, F_dim: int, seq_len: int, down_sampling_window: int=3, down_sampling_layers: int=1, begin_order: int=2, e_layers: int=1):
        super().__init__()
        assert down_sampling_window >= 2
        assert down_sampling_layers >= 1
        self.F_dim = int(F_dim)
        self.seq_len = int(seq_len)
        self.win = int(down_sampling_window)
        self.layers = int(down_sampling_layers)
        self.e_layers = int(e_layers)
        self.configs = _SDMConfigs(seq_len=self.seq_len, d_model=self.F_dim, down_sampling_window=self.win, down_sampling_layers=self.layers, begin_order=begin_order)
        self.decomp_blocks = nn.ModuleList([SpecDecomp(self.configs) for _ in range(self.e_layers)])
        self.mix_blocks = nn.ModuleList([SpecMixing(self.configs) for _ in range(self.e_layers)])
        self.aa_down = AntiAliasDownsample1d(channels=self.F_dim, win=self.win)

    @staticmethod
    def _pad_to_multiple(x_bfl: torch.Tensor, multiple: int) -> torch.Tensor:
        (B, Fd, L) = x_bfl.shape
        r = L % multiple
        if r == 0:
            return x_bfl
        pad = multiple - r
        last = x_bfl[:, :, -1:].expand(B, Fd, pad)
        return torch.cat([x_bfl, last], dim=-1)

    def _hierarchical_preprocess(self, x: torch.Tensor):
        (B, L, Fd) = x.shape
        assert Fd == self.F_dim
        if L < self.seq_len:
            pad = x[:, -1:, :].repeat(1, self.seq_len - L, 1)
            x = torch.cat([x, pad], dim=1)
        elif L > self.seq_len:
            x = x[:, -self.seq_len:, :]
        levels = [x]
        cur = x
        for _ in range(self.layers):
            cur = self.aa_down(cur)
            levels.append(cur)
        return levels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        level_list = self._hierarchical_preprocess(x)
        for (d_blk, m_blk) in zip(self.decomp_blocks, self.mix_blocks):
            freq_list = d_blk(level_list)
            level_list = m_blk(freq_list)
        out = level_list[0]
        if out.size(1) > self.seq_len:
            out = out[:, -self.seq_len:, :]
        elif out.size(1) < self.seq_len:
            pad = out[:, -1:, :].repeat(1, self.seq_len - out.size(1), 1)
            out = torch.cat([out, pad], dim=1)
        return out


def _kaiser_sinc_kernel(cutoff, taps=8, beta=8.6, device='cpu', dtype=torch.float32):
    n = torch.arange(taps, device=device, dtype=dtype) - (taps - 1) / 2
    h = torch.where(n == 0, torch.tensor(1.0, device=device, dtype=dtype), torch.sin(2 * torch.pi * cutoff * n) / (torch.pi * n))
    from torch.special import i0
    m = torch.arange(taps, device=device, dtype=dtype)
    w = i0(beta * torch.sqrt(1 - (2 * m / (taps - 1) - 1) ** 2)) / i0(torch.tensor(beta))
    return (h * w).to(dtype)


class AntiAliasDownsample1d(torch.nn.Module):

    def __init__(self, channels: int, win: int):
        super().__init__()
        self.win = int(win)
        taps = 8
        cutoff = 1.0 / win * 0.9
        k = _kaiser_sinc_kernel(cutoff, taps=taps, beta=8.6)
        k = (k / k.sum()).view(1, 1, -1).repeat(channels, 1, 1)
        self.register_buffer('kernel', k, persistent=False)
        self.pad = taps // 2

    def forward(self, x_blf: torch.Tensor) -> torch.Tensor:
        (B, L, Fd) = x_blf.shape
        expect = L // self.win
        z = x_blf.transpose(1, 2).contiguous()
        z = F.conv1d(F.pad(z, (self.pad, self.pad), mode='replicate'), self.kernel, stride=self.win, groups=Fd)
        y = z.transpose(1, 2).contiguous()
        if y.size(1) > expect:
            y = y[:, :expect, :]
        return y


class SDM(nn.Module):

    def __init__(self, feature_dim: int, seq_len: int, down_sampling_window: int=3, down_sampling_layers: int=1, begin_order: int=2, e_layers: int=1, dropout: float=0.1, rank: int=4, use_lowrank_mixer: bool=True):
        super().__init__()
        self.F = int(feature_dim)
        self.L = int(seq_len)
        self.use_lowrank_mixer = bool(use_lowrank_mixer)
        self.shared = SMB(F_dim=1, seq_len=self.L, down_sampling_window=down_sampling_window, down_sampling_layers=down_sampling_layers, begin_order=begin_order, e_layers=e_layers)
        self.film_s = nn.Parameter(torch.zeros(1, 1, self.F))
        self.film_b = nn.Parameter(torch.zeros(1, 1, self.F))
        if self.use_lowrank_mixer:
            self.ln = nn.LayerNorm(self.F)
            self.W1 = nn.Linear(self.F, rank, bias=False)
            self.W2 = nn.Linear(rank, self.F, bias=False)
            nn.init.zeros_(self.W1.weight)
            nn.init.zeros_(self.W2.weight)
            self.drop = nn.Dropout(dropout)
            self.mix_logit = nn.Parameter(torch.tensor(-6.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (B, L, F) = x.shape
        assert F == self.F
        z = x.permute(0, 2, 1).contiguous().view(B * F, L, 1)
        y = self.shared(z)
        y = y.view(B, F, L).permute(0, 2, 1).contiguous()
        y = y * (1.0 + self.film_s) + self.film_b
        if self.use_lowrank_mixer:
            g = torch.sigmoid(self.mix_logit)
            m = self.W2(self.W1(self.ln(y)))
            y = y + g * self.drop(m)
        return y


class BranchFeatureAttn(nn.Module):

    def __init__(self, in_dim: int, d_model: int=64, num_heads: int=2, dropout: float=0.1):
        super().__init__()
        self.F = in_dim
        self.d = d_model
        self.h = num_heads
        assert d_model % num_heads == 0
        self.dh = d_model // num_heads
        self.emb = nn.Parameter(torch.randn(in_dim, d_model) * 0.02)
        self.token_embed = nn.Sequential(nn.Linear(1, d_model // 4), nn.GELU(), nn.Linear(d_model // 4, d_model))
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, self.dh, bias=False)
        self.w_v = nn.Linear(d_model, self.dh, bias=False)
        self.res1 = ResidualGate(init=0.0)
        self.res2 = ResidualGate(init=0.0)
        self.ln_tok = LN(d_model)
        self.ln_out = LN(in_dim)
        self.out_proj = nn.Linear(d_model, 1)
        self.mlp = MLP(in_dim, hidden=in_dim, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.balance_logit = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (B, L, Fd) = x.shape
        assert Fd == self.F, 'Feature dim changed.'
        xt = x.reshape(B * L, Fd, 1)
        tokens = self.ln_tok(self.token_embed(xt))
        q_in = self.ln_tok(tokens)
        q = self.w_q(q_in).view(B * L, Fd, self.h, self.dh)
        k = self.w_k(q_in)
        v = self.w_v(q_in)
        k_t = k.transpose(1, 2)
        scale = self.dh ** (-0.5)
        outs = []
        for head in range(self.h):
            qh = q[:, :, head, :]
            attn = torch.softmax(torch.bmm(qh, k_t) * scale, dim=-1)
            oh = torch.bmm(attn, v)
            outs.append(oh)
        z = torch.cat(outs, dim=-1)
        z = self.res1(tokens, self.drop(z))
        out = self.out_proj(z).squeeze(-1).view(B, L, Fd)
        out = self.res2(out, self.drop(self.mlp(self.ln_out(out))))
        return 0.5 * out + 0.5 * x


class PADM(nn.Module):

    def __init__(self, F: int, token_len: int=5, num_tokens: int=3, d_token: int=128, dropout: float=0.1, ffn_dim=None, num_heads: int=4):
        super().__init__()
        self.F = F
        self.token_len = token_len
        self.num_tokens = num_tokens
        self.L = token_len * num_tokens
        self.in_ln = nn.LayerNorm(F)
        self.token_proj = nn.Sequential(nn.Linear(F, d_token), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_token, d_token))
        self.pos = nn.Parameter(torch.zeros(1, num_tokens, d_token))
        self.attn_ln = nn.LayerNorm(d_token)
        self.attn = nn.MultiheadAttention(embed_dim=d_token, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.attn_res = ResidualGate(init=-3.0)
        self.ffn_ln = nn.LayerNorm(d_token)
        ffn_dim = 4 * d_token if ffn_dim is None else ffn_dim
        self.ffn = nn.Sequential(nn.Linear(d_token, ffn_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(ffn_dim, d_token), nn.Dropout(dropout))
        self.ffn_res = ResidualGate(init=-3.0)
        self.in_pool = nn.Linear(F, 1)
        self.token_pool_mix_logit = nn.Parameter(torch.tensor(-3.0))
        self.pool_q = nn.Parameter(torch.zeros(1, 1, d_token))
        self.pool_ln = nn.LayerNorm(d_token)
        self.last_skip_logit = nn.Parameter(torch.tensor(-3.0))
        self.out = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, F))
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, d_token) * 0.02)
        self.agg_query = nn.Parameter(torch.randn(1, 1, d_token))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        (B, L, Fd) = y.shape
        assert Fd == self.F, f'F mismatch: got {Fd}, expected {self.F}'
        if L < self.L:
            pad = y[:, -1:, :].repeat(1, self.L - L, 1)
            y = torch.cat([y, pad], dim=1)
        elif L > self.L:
            y = y[:, -self.L:, :]
        yt = y.view(B, self.num_tokens, self.token_len, Fd)
        z = self.in_ln(yt)
        tok_mean = z.mean(dim=2)
        w = torch.softmax(self.in_pool(z).squeeze(-1), dim=-1)
        tok_weighted = (w.unsqueeze(-1) * z).sum(dim=2)
        beta = torch.sigmoid(self.token_pool_mix_logit)
        tok_in = (1.0 - beta) * tok_mean + beta * tok_weighted
        tok = self.token_proj(tok_in) + self.pos
        q = self.attn_ln(tok)
        (attn_out, _) = self.attn(q, q, q, need_weights=False)
        tok = self.attn_res(tok, attn_out)
        tok2 = self.ffn(self.ffn_ln(tok))
        tok = self.ffn_res(tok, tok2)
        t = self.pool_ln(tok)
        q = self.pool_q.expand(B, -1, -1)
        attn = torch.softmax((q * t).sum(-1), dim=-1)
        h = (attn.unsqueeze(-1) * tok).sum(dim=1)
        feat = self.out(h)
        last = y[:, -1, :]
        g = torch.sigmoid(self.last_skip_logit)
        feat = feat + g * last
        return feat


class BranchTimeFreq(nn.Module):

    def __init__(self, F: int, L: int, dropout: float=0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.sdm = SDM(feature_dim=F, seq_len=L, down_sampling_window=3, down_sampling_layers=1, begin_order=2, e_layers=1, dropout=dropout, rank=4, use_lowrank_mixer=True)
        self.sdm_inject_logit = nn.Parameter(torch.tensor(-6.0))
        self.tdk = TDK(c_in=F, seq_len=L, layers=1, patch_length=6, stride=3, dropout=dropout)
        self.tdk_inject_logit = nn.Parameter(torch.tensor(-6.0))

    def forward(self, x):
        time = torch.sigmoid(self.tdk_inject_logit) * self.drop(self.tdk(x))
        frequency = torch.sigmoid(self.sdm_inject_logit) * self.drop(self.sdm(x))
        return x + time + frequency


class DPANet(nn.Module):

    def __init__(self, in_dim: int):
        super().__init__()
        self.feat_branch = BranchFeatureAttn(in_dim, d_model=64, num_heads=2, dropout=0.0)
        self.time_branch = BranchTimeFreq(F=in_dim, L=15, dropout=0.0)
        self.fusion_gate = nn.Sequential(nn.Linear(in_dim * 2, in_dim), nn.Sigmoid())
        self.input_align = ResidualIN1D(num_features=in_dim)
        self.tiny_padm = PADM(F=in_dim, token_len=5, num_tokens=3, d_token=128, dropout=0.1, ffn_dim=512, num_heads=4)
        self.last_skip_logit = nn.Parameter(torch.tensor(-3.0))
        self.head_soh = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.input_skip_logit = nn.Parameter(torch.tensor(-2.2))

    def forward(self, x):
        x = self.input_align(x)
        yt = self.time_branch(x)
        yf = self.feat_branch(x)
        gate = self.fusion_gate(torch.cat([yt, yf], dim=-1))
        y = gate * yt + (1.0 - gate) * yf
        feat = self.tiny_padm(y)
        feat = feat + torch.sigmoid(self.last_skip_logit) * y[:, -1, :]
        feat = feat + torch.sigmoid(self.input_skip_logit) * x[:, -1, :]
        return {'soh': self.head_soh(feat)}
