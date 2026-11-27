"""Rebuild the MuJoCo actor (export environment: torch, numpy, onnx)."""
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch


def main():
    folder = Path(__file__).resolve().parents[1] / 'models/policies/2026-11-12_23-13-46_height_v5_from_v4_4700'
    source = folder / 'model_14999.pt'
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    assert checkpoint['iter'] == 14999
    layers = []
    for a, b in zip((300, 128, 128, 128), (128, 128, 128, 12)):
        if layers:
            layers.append(torch.nn.ELU())
        layers.append(torch.nn.Linear(a, b))
    actor = torch.nn.Sequential(*layers).eval()
    actor.load_state_dict({k[6:]: v for k, v in checkpoint['model_state_dict'].items() if k.startswith('actor.')})
    nodes, tensors, prev = [], [], 'obs'
    for i, layer in enumerate(actor):
        out = 'action' if i == len(actor)-1 else f'x{i}'
        if isinstance(layer, torch.nn.Linear):
            weight, bias = f'w{i}', f'b{i}'
            tensors.extend(numpy_helper.from_array(p.detach().numpy(), name)
                           for p, name in ((layer.weight, weight), (layer.bias, bias)))
            nodes.append(helper.make_node('Gemm', [prev, weight, bias], [out], transB=1))
        else:
            nodes.append(helper.make_node('Elu', [prev], [out], alpha=1.0))
        prev = out
    graph = helper.make_graph(nodes, 'height_v5_actor',
        [helper.make_tensor_value_info('obs', TensorProto.FLOAT, [1, 300])],
        [helper.make_tensor_value_info('action', TensorProto.FLOAT, [1, 12])], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    helper.set_model_props(model, {'source': source.name, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    onnx.checker.check_model(model)
    from onnx.reference import ReferenceEvaluator
    ref = ReferenceEvaluator(model)
    rng = np.random.default_rng(14999)
    for _ in range(32):
        x = rng.normal(size=(1, 300)).astype(np.float32)
        np.testing.assert_allclose(ref.run(None, {'obs': x})[0], actor(torch.from_numpy(x)).detach().numpy(),
                                   atol=1e-5, rtol=1e-5)
    dest = folder / 'exported/policy.onnx'
    dest.parent.mkdir(exist_ok=True)
    onnx.save(model, dest)
    print(dest)


if __name__ == '__main__':
    main()
