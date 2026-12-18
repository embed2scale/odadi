"""Muon/AdamW routing, lazy initialization, and checkpoint tests."""

from copy import deepcopy

import torch
from torch import nn

from src.models.components.optimizers import MuonAdamW


def test_muon_adamw_matches_native_updates_and_resumes_state() -> None:
    torch.manual_seed(0)
    matrix = nn.Parameter(torch.randn(3, 4))
    bias = nn.Parameter(torch.randn(3))
    reference_matrix = nn.Parameter(matrix.detach().clone())
    reference_bias = nn.Parameter(bias.detach().clone())
    optimizer = MuonAdamW([matrix, bias])
    muon = torch.optim.Muon(
        [reference_matrix], lr=1e-3, weight_decay=1e-2, adjust_lr_fn="match_rms_adamw"
    )
    adamw = torch.optim.AdamW([reference_bias], lr=1e-3, weight_decay=1e-2)
    for iteration in range(3):
        for parameter, reference in ((matrix, reference_matrix), (bias, reference_bias)):
            parameter.grad = torch.randn_like(parameter)
            reference.grad = parameter.grad.clone()
        optimizer.step()
        muon.step()
        adamw.step()
        torch.testing.assert_close(matrix, reference_matrix, rtol=0, atol=0)
        torch.testing.assert_close(bias, reference_bias, rtol=0, atol=0)
        if iteration == 0:
            state = deepcopy(optimizer.state_dict())
            optimizer = MuonAdamW([matrix, bias])
            optimizer.load_state_dict(state)


def test_muon_adamw_initializes_lazy_layers_and_calls_closure_once() -> None:
    layer = nn.LazyLinear(3)
    optimizer = MuonAdamW(layer.parameters())
    calls = 0

    def closure() -> torch.Tensor:
        nonlocal calls
        calls += 1
        optimizer.zero_grad()
        loss = layer(torch.ones(2, 4)).square().mean()
        loss.backward()
        return loss

    loss = optimizer.step(closure)
    assert calls == 1
    assert isinstance(loss, torch.Tensor) and torch.isfinite(loss)
    assert "momentum_buffer" in optimizer.state[layer.weight]
    assert "exp_avg" in optimizer.state[layer.bias]
