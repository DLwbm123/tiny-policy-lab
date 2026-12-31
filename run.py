"""从 main 开始读。输入 [a,b,4]，4 是分隔符，目标输出 [a,b]。"""
from copy import deepcopy
import torch
from torch import nn
from torch.distributions import Categorical

K, STEPS, CLIP = 8, 100, 0.2
BETA = 0.01


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(5, 48)
        self.pos = nn.Embedding(4, 48)
        self.block = nn.TransformerEncoderLayer(
            48, 4, 96, dropout=0, batch_first=True)
        self.head = nn.Linear(48, 4)

    def forward(self, x):
        n = x.size(1)
        h = self.token(x) + self.pos(torch.arange(n, device=x.device))
        mask = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
        return self.head(self.block(h, src_mask=mask))


@torch.no_grad()
def rollout(model, x, greedy=False):
    # 逐 token 生成，缓存采样策略的 log p。这里不建梯度图。
    old = []
    for _ in range(2):
        dist = Categorical(logits=model(x)[:, -1])
        action = dist.probs.argmax(-1) if greedy else dist.sample()
        old.append(dist.log_prob(action))
        x = torch.cat([x, action[:, None]], dim=1)
    return x, torch.stack(old, dim=1)


def score(x):
    # 每个位置答对得 0.5，按同一道题的 K 个回答分组。
    rewards = (x[:, 3:] == x[:, :2]).float().mean(1).view(-1, K)
    centered = rewards - rewards.mean(1, keepdim=True)
    adv = centered / (rewards.std(1, keepdim=True) + 1e-4)
    flat = rewards.amax(1) == rewards.amin(1)
    adv[flat] = 0
    return rewards.flatten(), adv.reshape(-1, 1)


def compute_loss(model, x, old, adv, ref_logp):
    # [a,b,4,y1] 的最后两个位置分别预测 y1、y2。因果掩码防止偷看。
    logits = model(x[:, :-1])[:, 2:]                 # [96,2,4]
    logp = Categorical(logits=logits).log_prob(x[:, 3:])  # [96,2]
    ratio = (logp - old).exp()
    clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
    gain = torch.minimum(ratio * adv, clipped * adv)  # [96,1] 广播

    # k3 只用采到的 token。ratio 校正旧策略采样，保留梯度且不裁剪。
    delta = ref_logp - logp
    k3 = torch.expm1(delta) - delta
    kl = (ratio * k3).mean()
    loss = -gain.mean() + BETA * kl
    return loss, logp, ratio, kl


def evaluate(model, prompts):
    x, _ = rollout(model, prompts, greedy=True)
    return (x[:, 3:] == x[:, :2]).all(1).sum().item()


def main():
    torch.manual_seed(42)
    model = Policy().cuda()
    ref_model = deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0)
    data = torch.tensor([[a, b, 4] for a in range(4) for b in range(4)],
                        device="cuda")
    same = data[:, 0] == data[:, 1]
    train, test = data[~same], data[same]
    print("torch", torch.__version__, "parameters", sum(p.numel() for p in model.parameters()))
    print("before", evaluate(model, train), "/12", evaluate(model, test), "/4")

    for step in range(1, STEPS + 1):
        x, old = rollout(model, train.repeat_interleave(K, dim=0))
        rewards, adv = score(x)
        with torch.no_grad():  # 同一批回答只需算一次参考概率
            ref_logits = ref_model(x[:, :-1])[:, 2:]
            ref_logp = Categorical(logits=ref_logits).log_prob(x[:, 3:])
        for update in range(2):  # 同一批回答，old 固定
            loss, logp, ratio, kl = compute_loss(model, x, old, adv, ref_logp)
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if step == 1:
                if update == 0:
                    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-5, rtol=0)
                print(f"update={update+1} loss={loss.item():.7f} grad_norm={norm.item():.4f} kl={kl.item():.7f}")
                print("a b | y1 y2 | reward A | old_logp[2] | logp[2] | ratio[2] | active_clip[2]")
                active = (ratio * adv > ratio.clamp(1-CLIP, 1+CLIP) * adv)
                for i in range(K):
                    print(*x[i, :2].tolist(), "|", *x[i, 3:].tolist(), "|",
                          round(rewards[i].item(), 2), round(adv[i].item(), 3),
                          *["| " + " ".join(f"{v:.4f}" for v in t[i].tolist())
                            for t in (old, logp, ratio, active.int())])
            opt.step()
        if step == 1 or step % 10 == 0:
            print(f"step={step} sampled_reward_before={rewards.mean().item():.3f}",
                  f"kl_update2={kl.item():.5f}", "train_after", evaluate(model, train), "/12")
    print("after", evaluate(model, train), "/12", evaluate(model, test), "/4")
    torch.save(model.state_dict(), "weights.pt")


if __name__ == "__main__":
    main()
