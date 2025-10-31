# train_kvr.py — KV Retrieval
# --------------------------------------------------------------------------------
# 本脚本训练一个带 RoPE 的自回归 Transformer，在合成的键值检索（K/V Retrieval）任务上学习：
#   输入形如：k1->v1|k2->v2|...|?Q=A\n
#   其中问答部分 "?Q=" 之后的 answer A 是监督区间（token 级），其他 token 的 loss 被屏蔽。
# 特性：
#   - 分布式训练（DDP，NCCL）
#   - RoPE（Rotary Positional Embedding）
#   - 预热 + 余弦学习率（warmup + cosine LR）
#   - tiktoken 的 GPT-2 BPE 分词（vocab_size=50257）
#   - 数据按 token 长度 L 固定；不足 L 时用噪声文本填充后截断
# 评测：
#   - seq_em：答案全段完全匹配（Exact Match）
#   - char_acc：仅在有标签位置（监督区间）统计的token 级准确率
# --------------------------------------------------------------------------------

import os, math, random, argparse, logging
from datetime import datetime
from typing import Optional, Tuple, List, Dict
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import tiktoken
from torch.nn.attention import sdpa_kernel, SDPBackend
AMP_DTYPE = torch.bfloat16
torch.backends.cuda.matmul.fp32_precision = "tf32"
torch.backends.cudnn.conv.fp32_precision = "tf32"

# ---------------- Args ----------------
def get_args():
    """命令行参数。分组说明见各注释。"""
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 实验设置（训练步数、batch、优化器超参）
    p.add_argument('--max-iters', type=int, default=50000)
    p.add_argument('--warmup-iters', type=int, default=2000)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--min-lr', type=float, default=2e-5)
    p.add_argument('--weight-decay', type=float, default=0.1)

    # I/O（日志/模型/结果存放）
    p.add_argument('--runs-base-dir', type=str, default='runs')
    p.add_argument('--log-file', type=str, default='training_log.txt')
    p.add_argument('--model-file', type=str, default='transformer_kvr.pth')
    p.add_argument('--results-file', type=str, default='prediction_results.txt')

    # 模型结构（nanoGPT 风格 + RoPE）
    p.add_argument('--context-length', type=int, default=1024, help='最大序列长度（token）')
    p.add_argument('--num-heads', type=int, default=1, help='注意力头数')
    p.add_argument('--head-dim', type=int, default=128, help='单头维度（D_head）')
    p.add_argument('--num-layers', type=int, default=8, help='Transformer 层数')
    p.add_argument('--d-model', type=int, default=None, help='若为 None 则使用 num_heads*head_dim；如需与常见嵌入维（例如 768）对齐，可显式指定')
    p.add_argument('--rope-theta', type=float, default=10000.0, help='RoPE 角频率基数 theta')

    # 数据规模（合成流式数据）
    p.add_argument('--num-train', type=int, default=1_000_000)
    p.add_argument('--num-val', type=int, default=2000)
    p.add_argument('--num-test', type=int, default=2000)

    # 随机字符串生成字符表（仅决定原始文本字符；最终 token 仍由 GPT-2 BPE 决定）
    p.add_argument('--charset', type=str, default='abcdefghijklmnopqrstuvwxyz0123456789',
                help='用于随机字符串的字符表（将自动追加 - > ? = | 和 \\n 以构造结构片段）')
    p.add_argument('--key-min', type=int, default=4)
    p.add_argument('--key-max', type=int, default=12)
    p.add_argument('--val-min', type=int, default=4)
    p.add_argument('--val-max', type=int, default=16)

    # 其他
    p.add_argument('--seed', type=int, default=1337)

    # DataLoader
    p.add_argument('--workers', type=int, default=2, help='数据加载进程数')
    return p.parse_args()

# ---------------- DDP helpers ----------------
def init_dist():
    """
    初始化分布式：当环境变量包含 RANK/WORLD_SIZE（及 LOCAL_RANK）时，启用 DDP（NCCL）。
    返回：
    ddp: 是否启用 DDP（bool）
    rank: 全局 rank（int）
    world: 全局进程数（int）
    local_rank: 本机设备序号（int）
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        dist.init_process_group(backend='nccl', init_method='env://')
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        ddp = True
    else:
        rank, world, local_rank, ddp = 0, 1, 0, False
    return ddp, rank, world, local_rank

def barrier():
    """DDP 同步屏障（若未初始化分布式则空操作）。"""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

def is_main(rank): 
    """是否主进程（rank==0）。"""
    return rank == 0

def bcast_from_rank0(obj, rank):
    """
    从 rank0 广播 Python 对象（用于 run_dir 等非张量元信息）。
    未初始化分布式时直接返回原对象。
    """
    if dist.is_available() and dist.is_initialized():
        obj_list = [obj] if is_main(rank) else [None]
        dist.broadcast_object_list(obj_list, src=0)
        return obj_list[0]
    return obj

# ---------------- Logging / Run dir ----------------
def setup_logging(path, enable=True):
    """
    简单日志配置：当 enable=True 时把 INFO 级别及以上写入文件；否则静默。
    注意：移除 root 既有 handlers 以避免重复输出。
    """
    for h in logging.root.handlers[:]: logging.root.removeHandler(h)
    if enable:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                            handlers=[logging.FileHandler(path, mode='w')])
    else:
        logging.basicConfig(level=logging.CRITICAL)

def make_run_dir(base):
    """创建带时间戳的运行目录（形如 runs/YYYYMMDD_HHMMSS）。"""
    d = os.path.join(base, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(d, exist_ok=True)
    return d

# ---------------- RoPE ----------------
def precompute_freqs_cis(dim, end, theta=10000.0):
    """
    预计算 RoPE 的复数相位（cis = cos + i*sin）。
    输入：
    dim: 单头维度 D_head（必须为偶数，因为两两配对形成复数）
    end: 位置上界（一般取 2*context_length，留冗余）
    theta: RoPE 基数
    返回：
    freqs_cis: 形状 [end, dim/2] 的复数相位（后续会 broadcast 到 [B, L, H, dim/2]）
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs).float()
    return torch.polar(torch.ones_like(freqs), freqs)

def apply_rotary_emb(xq, xk, freqs_cis):
    """
    对 Q/K 应用 RoPE 旋转。
    输入：
    xq, xk: 形状 [B, L, H, D_head] 的实数张量
    freqs_cis: 形状 [L, D_head/2] 的复数相位（会在 B/H 维上 broadcast）
    返回：
    旋转后的 xq, xk（形状同输入）
    注：使用 view_as_complex/view_as_real 将最后一维按 (2) 重排为复平面坐标。
    """
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 2)
    xq_c, xk_c = torch.view_as_complex(xq_), torch.view_as_complex(xk_)
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)  # -> [1, L, 1, D_head/2]
    xq_out = torch.view_as_real(xq_c * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_c * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

# ---------------- Model ----------------
class Attention(nn.Module):
    """
    标准多头注意力（使用 PyTorch 2.x 的 scaled_dot_product_attention，支持自定义 mask）。
    约定形状：
    输入 x: [B, L, D_model]；n_heads=H, head_dim=D_head，且 D_model = H*D_head（或通过投影兼容）
    """
    def __init__(self, d_model, n_heads, head_dim):
        super().__init__()
        self.nh, self.hd, self.dm = n_heads, head_dim, d_model
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, freqs_cis):
        b, L, _ = x.shape
        # 线性映射并重排为多头
        xq = self.q(x).view(b, L, self.nh, self.hd)  # [B,L,H,Dh]
        xk = self.k(x).view(b, L, self.nh, self.hd)
        xv = self.v(x).view(b, L, self.nh, self.hd)
        # RoPE 仅作用于 Q/K
        xq, xk = apply_rotary_emb(xq, xk, freqs_cis[:L])
        # [B,L,H,Dh] -> [B,H,L,Dh]
        xq = xq.transpose(1,2).contiguous()
        xk = xk.transpose(1,2).contiguous()
        xv = xv.transpose(1,2).contiguous()
        # 使用 Flash/内存高效注意力：不传 mask，直接 is_causal=True
        y = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=None, is_causal=True)  # [B,H,L,Dh]
        # 合并头
        y = y.transpose(1,2).contiguous().view(b, L, self.dm)  # [B,L,D_model]
        return self.o(y)

class FeedForward(nn.Module):
    """SwiGLU 风格的前馈（w2(silu(w1(x))*w3(x))）。隐藏维为 4*D_model。"""
    def __init__(self, d_model):
        super().__init__(); h=4*d_model
        self.w1, self.w2, self.w3 = nn.Linear(d_model,h,bias=False), nn.Linear(h,d_model,bias=False), nn.Linear(d_model,h,bias=False)
    def forward(self,x): return self.w2(F.silu(self.w1(x))*self.w3(x))

class Block(nn.Module):
    """(Pre-LN) Transformer Block：Attn + FF，各自前置 LayerNorm，残差连接。"""
    def __init__(self, d_model, n_heads, head_dim):
        super().__init__()
        self.att, self.ff = Attention(d_model,n_heads,head_dim), FeedForward(d_model)
        self.an, self.fn = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
    def forward(self,x,freqs):
        h = x + self.att(self.an(x), freqs); return h + self.ff(self.fn(h))

class Transformer(nn.Module):
    """
    自回归 Transformer
    组件：
    - token Embedding
    - N 层 Block（Attn+FF，带 RoPE）
    - 最终 LayerNorm + 线性头到 vocab_size
    - 预计算的 RoPE 相位 freqs_cis（按 context_length*2）与因果 mask
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg['vocab_size'], cfg['d_model'])
        self.layers = nn.ModuleList([Block(cfg['d_model'], cfg['num_heads'], cfg['head_dim']) for _ in range(cfg['num_layers'])])
        self.norm = nn.LayerNorm(cfg['d_model'])
        self.head = nn.Linear(cfg['d_model'], cfg['vocab_size'], bias=False)
        # 预存 RoPE 相位（长度取 2x，避免边界浪费）
        self.register_buffer('freqs_cis', precompute_freqs_cis(cfg['head_dim'], cfg['context_length']*2, cfg['rope_theta']))

    def forward(self, tokens):
        """
        输入：
        tokens: [B, L] 的 int64（token ids），L<=context_length
        输出：
        logits: [B, L, vocab_size]
        """
        b, L = tokens.shape; assert L <= self.cfg['context_length']
        h = self.tok(tokens)                    # [B,L,D_model]
        freqs = self.freqs_cis[:L]  # [L,Dh/2]
        for blk in self.layers: h = blk(h, freqs)
        return self.head(self.norm(h))

# ---------------- GPT-2 BPE Vocab Wrapper ----------------
class GPT2BPETokenizer:
    """
    tiktoken 的 GPT-2 编码包装：
    - encode(text) -> List[int]（不引入任何 special token）
    - decode(ids)  -> str
    - vocab_size   -> 50257
    """
    def __init__(self):
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab  # 50257
    def encode(self, text: str) -> List[int]:
        # 不使用特殊 token（禁用 special）
        return self.enc.encode(text, disallowed_special=())
    def decode(self, ids: List[int]) -> str:
        return self.enc.decode(ids)

# ---------------- Data: RandomStr K/V 生成（流式） ----------------
def _rand_str(rng: random.Random, alphabet: List[str], lo: int, hi: int) -> str:
    """从给定字符表中取长度~U[lo,hi] 的随机字符串（闭区间）。"""
    L = rng.randint(lo, hi)
    return "".join(rng.choice(alphabet) for _ in range(L))

def _make_context_and_qa(rng: random.Random, a) -> Tuple[str, str, str, int, int]:
    """
    生成一个样本的原始「字符级」文本：
    context: "k1->v1|k2->v2|...|"（尝试让其长度 ≈ context_length/2 的「字符数」；注意最终 token 长度由 BPE 决定）
    qa:      "?Q=A\n"（Q 从上述键中随机采样，A 为对应值）
    返回：
    full_str: 上述 context + qa 串接后的完整字符串
    answer:   A
    Q:        Q
    pos_equal_char_idx: 字符级 '=' 的索引（用于界定监督起点）
    pos_answer_start_char_idx: 字符级答案起始位置（'=' 的下一个字符）
    """
    L = a['context_length']
    half_chars_target = L // 2  # 仅作为目标字符数，非 token 数

    # 生成多条 K->V
    base_charset = a['charset']
    # 结构符号：不出现在 K/V 的随机内容中，仅用于分隔
    struct_forbidden = set(['?','=','|','\n','-','>'])
    alphabet = [c for c in base_charset if c not in struct_forbidden]
    ctx = []
    cur_chars = 0
    kv_pairs = []
    while True:
        k = _rand_str(rng, alphabet, a['key_min'], a['key_max'])
        v = _rand_str(rng, alphabet, a['val_min'], a['val_max'])
        frag = f"{k}->{v}|"
        if cur_chars + len(frag) > max(1, half_chars_target - 1):
            break
        ctx.append(frag); kv_pairs.append((k,v)); cur_chars += len(frag)
    if not kv_pairs:  # 保底保证至少一条 K/V
        k = _rand_str(rng, alphabet, a['key_min'], a['key_max'])
        v = _rand_str(rng, alphabet, a['val_min'], a['val_max'])
        ctx.append(f"{k}->{v}|"); kv_pairs.append((k,v)); cur_chars += len(ctx[-1])

    q, ans = rng.choice(kv_pairs)
    qa = f"?{q}={ans}\n"
    full = "".join(ctx) + qa

    pos_equal = len("".join(ctx)) + 1 + len(q)  # 字符级 '=' 位置（ctx + '?' + q）
    pos_answer_start = pos_equal + 1
    return full, ans, q, pos_equal, pos_answer_start

class KVBPEDataset(Dataset):
    """
    合成流式数据（token 级对齐 & 固定长度 L）：
    - 每个样本先构造字符级文本，再用 GPT-2 BPE 编码
    - 通过对比「包含 '=' 的前缀」与「前缀+答案」的编码长度，计算答案的 token 长度
    - 仅在 "?Q=" 的最后一个 token 之后的连续若干 token（即答案区间）上计算 loss
    - 若总 token 不足 L，则在末尾添加随机噪声字符再编码，直至长度 ≥ L，然后截断至 L
    返回：
    x: [L] 的 LongTensor（输入 token）
    labels: [L] 的 LongTensor（next-token LM 标签；非监督位置为 -100）
    """
    def __init__(self, size: int, tokenizer: GPT2BPETokenizer, a, base_seed: int):
        self.size = size
        self.tok = tokenizer
        self.a = a
        self.base_seed = base_seed
        # 噪声尾部的字符集（不含结构符）
        struct_forbidden = set(['?','=','|','\n','-','>'])
        self.noise_choices = [c for c in a['charset'] if c not in struct_forbidden]
        if not self.noise_choices:
            self.noise_choices = list("abcdefghijklmnopqrstuvwxyz0123456789")

    def __len__(self): return self.size

    def __getitem__(self, i):
        # 为保证可重复性，对每个样本索引使用稳定 seed：base_seed + i
        rng = random.Random(self.base_seed + i)
        txt, ans, q, pos_equal_char, pos_ans_char = _make_context_and_qa(rng, self.a)
        L = self.a['context_length']

        # -------- 由字符边界映射到 token 边界（使用 BPE 重新编码） --------
        # 前缀到 '='（包含 '='）
        prefix_str = txt[:pos_equal_char+1]
        # 前缀 + 答案（不含末尾 '\n'）
        prefix_ans_str = txt[:pos_ans_char + len(ans)]

        tok_prefix = self.tok.encode(prefix_str)
        tok_prefix_ans = self.tok.encode(prefix_ans_str)

        # 监督起点（等价于「包含 '=' 的前缀」最后一个 token 的位置）
        start = len(tok_prefix) - 1
        # 答案占用的 token 数（可能与字符数不同；由 BPE 决定）
        ans_tok_len = max(0, len(tok_prefix_ans) - len(tok_prefix))

        # -------- 准备最终输入 token 序列 --------
        tokens_full = self.tok.encode(txt)
        # 若不足 L：追加随机噪声文本（每次 32 字符）并重编码，直到长度≥L
        while len(tokens_full) < L:
            fill = "".join(rng.choice(self.noise_choices) for _ in range(32))
            txt += fill
            tokens_full = self.tok.encode(txt)
        tokens = tokens_full[:L]
        x = torch.tensor(tokens, dtype=torch.long)

        # -------- 构造监督标签（next-token LM；仅答案生成步骤上计算 loss） --------
        labels = torch.full((L,), -100, dtype=torch.long)  # -100 = ignore_index
        if start >= 0:
            # 防越界：最后一个可监督位置是 L-2（因为要对齐 x[s+1:e+1]）
            max_supervised = min(ans_tok_len, L - 1 - start)
            if max_supervised > 0:
                s = start
                e = start + max_supervised  # e 为开区间
                labels[s:e] = x[s+1:e+1]

        return x, labels

# ---------------- Metrics ----------------
@torch.no_grad()
def eval_metrics(model, loader, device, ddp=False, world=1):
    """
    评估指标：
    - seq_em：每个样本的监督区间内，预测 token 与标签完全一致才计 1（Exact Match）
    - char_acc：仅在监督区间（y!=-100 的位置）计算的 token 准确率（历史命名沿用 char_acc）
    DDP 情况下进行 all_reduce 聚合。
    """
    model.eval()
    total_seq, em_hits = 0, 0
    char_hit, char_tot = 0, 0
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            logits = model(x)                # [B,L,V]
        mask = (y != -100)               # 监督位置
        if mask.sum().item() == 0:
            continue
        pred_ids = logits.argmax(-1)     # [B,L]
        # 监督区间上的 token 级正确数
        char_hit += (pred_ids[mask] == y[mask]).sum().item()
        char_tot += mask.sum().item()
        # 序列级 EM（该样本监督区间全对才算 1）
        for b in range(x.size(0)):
            m = mask[b]
            if m.any():
                ok = (pred_ids[b][m] == y[b][m]).all().item()
                em_hits += ok
                total_seq += 1
    if ddp:
        t = torch.tensor([em_hits, total_seq, char_hit, char_tot], dtype=torch.long, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        em_hits, total_seq, char_hit, char_tot = t.tolist()
    model.train()
    seq_em = (em_hits / total_seq) if total_seq else 0.0
    char_acc = (char_hit / char_tot) if char_tot else 0.0
    return seq_em, char_acc

# ---------------- LR schedule ----------------
def get_lr(step, cfg):
    """
    余弦退火（带线性 warmup）：
    step < warmup -> 线性从 0 到 lr
    warmup <= step < max_iters -> cos 从 lr 退火到 min_lr
    step >= max_iters -> min_lr
    """
    if step < cfg['warmup_iters']:
        return cfg['lr'] * (step / max(1, cfg['warmup_iters']))
    if step >= cfg['max_iters']:
        return cfg['min_lr']
    progress = (step - cfg['warmup_iters']) / max(1, (cfg['max_iters'] - cfg['warmup_iters']))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg['min_lr'] + (cfg['lr'] - cfg['min_lr']) * cosine

# ---------------- Train & Eval ----------------
def train_and_eval(args):
    """
    训练 & 验证 & 测试流程：
    1) 初始化 DDP / 设备与随机种子
    2) rank0 创建 run_dir 并广播
    3) 构建 tokenizer / 数据集 / DataLoader
    4) 构建模型（可封装为 DDP）、AdamW、交叉熵（ignore_index=-100）
    5) 训练循环：按 step 动态设置 LR；定期日志与评估
    6) 保存 ckpt（rank0）
    7) 单卡加载 ckpt，逐条测试，输出结果到文件
    """
    ddp, rank, world, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); random.seed(args.seed)

    # run_dir 仅由 rank0 创建并广播至其他进程
    if is_main(rank):
        run_dir = make_run_dir(args.runs_base_dir)
    else:
        run_dir = ""
    run_dir = bcast_from_rank0(run_dir, rank)
    os.makedirs(run_dir, exist_ok=True)

    log_f = os.path.join(run_dir, args.log_file)
    model_f = os.path.join(run_dir, args.model_file)
    res_f   = os.path.join(run_dir, args.results_file)
    setup_logging(log_f, enable=is_main(rank))

    # tokenizer（GPT-2 BPE）
    tokenizer = GPT2BPETokenizer()
    if is_main(rank):
        logging.info(f"Vocab size (GPT-2 BPE): {tokenizer.vocab_size}")

    # cfg 汇总（含数据生成与模型关键超参）
    d_model = args.d_model if args.d_model is not None else args.num_heads * args.head_dim
    a = dict(
        max_iters=args.max_iters, warmup_iters=args.warmup_iters,
        batch_size=args.batch_size, lr=args.lr, min_lr=args.min_lr, weight_decay=args.weight_decay,
        context_length=args.context_length, num_heads=args.num_heads, head_dim=args.head_dim,
        num_layers=args.num_layers, rope_theta=args.rope_theta, vocab_size=tokenizer.vocab_size,
        key_min=args.key_min, key_max=args.key_max, val_min=args.val_min, val_max=args.val_max,
        seed=args.seed, d_model=d_model, charset=(args.charset + "-?>=|\n")
    )

    if is_main(rank):
        logging.info(f"DDP world={world}, device={device}")
        logging.info(f"Run dir: {run_dir}")
        logging.info(f"batch_size: {args.batch_size}")
        logging.info(f"num_layers: {args.num_layers}")
        logging.info(f"d_model: {d_model} | heads={args.num_heads} | head_dim={args.head_dim}")
        logging.info(f"context_length (tokens): {args.context_length}")

    # 数据集（流式生成，长度受 size 控制；采样器在 DDP 下负责划分）
    train_set = KVBPEDataset(size=args.num_train, tokenizer=tokenizer, a=a, base_seed=args.seed + 12345)
    val_set   = KVBPEDataset(size=args.num_val,   tokenizer=tokenizer, a=a, base_seed=args.seed + 23456)
    test_set  = KVBPEDataset(size=args.num_test,  tokenizer=tokenizer, a=a, base_seed=args.seed + 34567)

    train_samp = DistributedSampler(train_set, num_replicas=world, rank=rank, shuffle=True) if ddp else None
    val_samp   = DistributedSampler(val_set,   num_replicas=world, rank=rank, shuffle=False) if ddp else None

    train_loader = DataLoader(train_set, batch_size=a['batch_size'], shuffle=(train_samp is None),
                            sampler=train_samp, pin_memory=True, num_workers=args.workers, drop_last=True)
    val_loader   = DataLoader(val_set, batch_size=a['batch_size'], shuffle=False,
                            sampler=val_samp, pin_memory=True, num_workers=1, drop_last=False)

    # 模型（可包 DDP）
    model = Transformer(dict(
        d_model=d_model, num_heads=a['num_heads'], head_dim=a['head_dim'],
        num_layers=a['num_layers'], rope_theta=a['rope_theta'],
        vocab_size=tokenizer.vocab_size, context_length=a['context_length']
    )).to(device)
    if ddp: model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    if is_main(rank): logging.info(f"Params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=a['lr'], weight_decay=a['weight_decay'])
    crit = nn.CrossEntropyLoss(ignore_index=-100)

    # ---------------- 训练主循环 ----------------
    model.train()
    step = 0
    best_em = 0.0
    while step < a['max_iters']:
        if ddp: train_samp.set_epoch(step)  # DDP 下按 epoch/step 变更 shuffle
        for x,y in train_loader:
            if step >= a['max_iters']: break
            x,y = x.to(device), y.to(device)

            # 动态学习率（warmup + cosine）
            lr_cur = get_lr(step, a)
            for pg in opt.param_groups: pg['lr'] = lr_cur

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                logits = model(x)  # [B,L,V]
                loss = crit(logits.view(-1, tokenizer.vocab_size), y.view(-1))
            loss.backward()
            opt.step()

            # 基础日志
            if is_main(rank) and (step % 100 == 0):
                logging.info(f"Iter {step}/{a['max_iters']} | LR {lr_cur:.6g} | Loss {loss.item():.4f}")

            # 更频繁地验证以观测「顿悟点」（EM 的跃迁）
            if (step % 1000 == 0) or (step == a['max_iters']-1):
                seq_em, char_acc = eval_metrics(model, val_loader, device, ddp=ddp, world=world)
                if is_main(rank):
                    logging.info(f"[Val] Iter {step} | EM {seq_em*100:.2f}% | TokAcc {char_acc*100:.2f}%")
                    best_em = max(best_em, seq_em)
            step += 1
            if step >= a['max_iters']: break

    # ---------------- 保存模型（仅 rank0） ----------------
    if is_main(rank):
        state = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
        torch.save({
            'model': state,
            'cfg': dict(d_model=d_model, num_heads=a['num_heads'], head_dim=a['head_dim'],
                        num_layers=a['num_layers'], rope_theta=a['rope_theta'],
                        vocab_size=tokenizer.vocab_size, context_length=a['context_length'])
        }, model_f)
        logging.info(f"Model saved: {model_f}")
    barrier()

    # ---------------- 测试（仅主进程单卡） ----------------
    if not is_main(rank): return
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)
    ckpt = torch.load(model_f, map_location=device)
    m = Transformer(ckpt['cfg']).to(device); m.load_state_dict(ckpt['model']); m.eval()

    total, em_hits = 0, 0
    char_hit, char_tot = 0, 0
    with open(res_f, 'w', encoding='utf-8') as f:
        f.write("Input preview (first60 ... last60) | EM | TokAcc(part)\n"+"="*120+"\n")
        with torch.no_grad():
            for x,y in test_loader:
                x,y = x.to(device), y.to(device)
                with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                    logits = m(x)
                pred = logits.argmax(-1)
                mask = (y != -100)
                if mask.any():
                    ok = (pred[mask] == y[mask]).all().item()
                    em_hits += ok; total += 1
                    char_hit += (pred[mask] == y[mask]).sum().item()
                    char_tot += mask.sum().item()
                    part_acc = (pred[mask] == y[mask]).float().mean().item()
                else:
                    ok, part_acc = 0, 0.0
                # 输入预览（decode 后截取首尾以便人工快速检查）
                x_ids = x[0].tolist()
                show = GPT2BPETokenizer().decode(x_ids)
                if len(show) > 120:
                    preview = f"{show[:60]} ... {show[-60:]}"
                else:
                    preview = show
                f.write(f"{preview} | {ok} | {part_acc:.2f}\n")

    seq_em = (em_hits / total) if total else 0.0
    cacc = (char_hit / char_tot) if char_tot else 0.0
    logging.info(f"Test EM: {seq_em*100:.2f}% | Test TokAcc: {cacc*100:.2f}%")
    with open(res_f, 'a', encoding='utf-8') as f:
        f.write("\n"+"="*120+"\n"+f"Final Test: EM={seq_em*100:.2f}% | TokAcc={cacc*100:.2f}%\n")

if __name__ == "__main__":
    args = get_args()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
        train_and_eval(args)