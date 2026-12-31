from functools import partial

import torch

from ctx_to_lora.modeling.lora_layer import lora_forward_packed


def repeated_reference(layer, x, n_qs, seq_lens, A, B, scaling):
    """Upstream formula: one copy of A and B per token."""
    a = A.repeat_interleave(n_qs, dim=0).repeat_interleave(seq_lens, dim=0)
    b = B.repeat_interleave(n_qs, dim=0).repeat_interleave(seq_lens, dim=0)
    delta = torch.einsum("trd,btd->btr", a, x)
    delta = torch.einsum("tro,btr->bto", b, delta)
    return torch.nn.Linear.forward(layer, x) + delta * scaling


def test_packed_forward_matches_per_token_repeat():
    torch.manual_seed(0)
    layer = torch.nn.Linear(6, 5, bias=False).double()
    n_qs, seq_lens = torch.tensor([2, 1, 3]), torch.tensor([3, 1, 4, 2, 5, 1])
    tot_len = int(seq_lens.sum())
    inputs = [
        torch.randn(1, tot_len, 6).double(),
        torch.randn(3, 4, 6).double(),
        torch.randn(3, 4, 5).double(),
    ]
    target = torch.randn(1, tot_len, 5).double()

    def run(forward):
        x, A, B = (t.clone().requires_grad_() for t in inputs)
        out = forward(x, A, B)
        return out, torch.autograd.grad((out * target).sum(), (x, A, B))

    new, new_grads = run(
        lambda x, A, B: partial(lora_forward_packed, self=layer)(
            x, n_qs=n_qs, tot_q=6, seq_lens=seq_lens, tot_len=tot_len,
            A=A, B=B, lora_dropout_p=0.0, scaling=1.7,
        )
    )
    old, old_grads = run(
        lambda x, A, B: repeated_reference(layer, x, n_qs, seq_lens, A, B, 1.7)
    )
    torch.testing.assert_close(new, old)
    for actual, expected in zip(new_grads, old_grads):
        torch.testing.assert_close(actual, expected)
