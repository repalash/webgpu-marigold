# fp32 ONNX -> ORT transformers SD fusions limited to what the ORT WebGPU EP implements -> fp32 ONNX (external data).
# WebGPU EP (1.31): MultiHeadAttention (flash path needs unpacked Q/K/V), GroupNorm/SkipGroupNorm (channels_last only),
# BiasAdd, BiasSplitGelu. Not implemented there: NhwcConv, packed QKV / packed KV MHA.
# usage: fuse.py <src.onnx> <dst.onnx> <unet|vae> [flags: noattn,nogn,nosgn,nobsg,nobadd]
import sys, onnx
from onnxruntime.transformers.optimizer import optimize_model
from onnxruntime.transformers.fusion_options import FusionOptions
src, dst, mt = sys.argv[1:4]
flags = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else set()
o = FusionOptions(mt)
o.enable_nhwc_conv = False
o.enable_packed_qkv = False
o.enable_packed_kv = False
o.group_norm_channels_last = True
if 'noattn' in flags: o.enable_attention = False
if 'nogn' in flags: o.enable_group_norm = False
if 'nosgn' in flags: o.enable_skip_group_norm = False
if 'nobsg' in flags: o.enable_bias_splitgelu = False
if 'nobadd' in flags: o.enable_bias_add = False
# Load the graph with only small external tensors (<1MB) in memory; large weights stay as external refs (fusions don't read
# them). The result is saved next to the source so those refs still resolve.
import os
from onnx.external_data_helper import load_external_data_for_tensor, uses_external_data
proto = onnx.load(src, load_external_data=False)
base = os.path.dirname(os.path.abspath(src))
for t in proto.graph.initializer:
    if uses_external_data(t):
        ln = {e.key: e.value for e in t.external_data}.get('length')
        sz = int(ln) if ln else os.path.getsize(os.path.join(base, {e.key: e.value for e in t.external_data}['location']))
        if sz < (1 << 20): load_external_data_for_tensor(t, base); t.data_location = onnx.TensorProto.DEFAULT; del t.external_data[:]
m = optimize_model(proto, model_type=mt, num_heads=0, hidden_size=0, opt_level=0, optimization_options=o, use_gpu=True)
from collections import Counter
print(sorted(Counter(n.op_type for n in m.model.graph.node).items(), key=lambda x: -x[1]))
assert os.path.dirname(os.path.abspath(dst)) == base, 'dst must be in the source directory'
onnx.save(m.model, dst)
