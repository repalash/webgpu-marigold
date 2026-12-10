# fp32 ONNX -> fp16 weights/compute with fp32 IO, then write weights into shard files for ORT-web externalData.
import sys, os, json, onnx
from onnx import numpy_helper
from onnxconverter_common import float16
src, dst_dir, name, shard_mb = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
block = [b for b in (sys.argv[5].split(',') if len(sys.argv) > 5 else []) if b]
fp32 = 'ALL' in block
from onnxruntime.transformers.onnx_model import OnnxModel
om = OnnxModel(onnx.load(src, load_external_data=True))
if not fp32: om.convert_float_to_float16(keep_io_types=True, use_symbolic_shape_infer=True, **({'op_block_list': block} if block else {}))
m = om.model
os.makedirs(dst_dir, exist_ok=True)
limit = shard_mb * 1024 * 1024
shards, cur, off, f = [], None, 0, None
def new_shard():
    global cur, off, f
    if f: f.close()
    cur = f'{name}.data{len(shards)}'; shards.append(cur); off = 0; f = open(os.path.join(dst_dir, cur), 'wb')
new_shard()
for t in m.graph.initializer:
    if not t.HasField('raw_data'):
        t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t), t.name))
    b = t.raw_data
    if len(b) < 1024: continue
    if off and off + len(b) > limit: new_shard()
    pad = (-off) % 64
    if pad: f.write(b'\0' * pad); off += pad
    f.write(b)
    del t.external_data[:]
    for k, v in (('location', cur), ('offset', str(off)), ('length', str(len(b)))):
        e = t.external_data.add(); e.key, e.value = k, v
    t.data_location = onnx.TensorProto.EXTERNAL; t.ClearField('raw_data'); off += len(b)
f.close()
onnx.save(m, os.path.join(dst_dir, f'{name}.onnx'))
sizes = {s: os.path.getsize(os.path.join(dst_dir, s)) for s in shards}
json.dump({'model': f'{name}.onnx', 'externalData': shards, 'sizes': sizes}, open(os.path.join(dst_dir, f'{name}.json'), 'w'), indent=1)
print(name, 'graph', os.path.getsize(os.path.join(dst_dir, f'{name}.onnx')), 'shards', len(shards), 'total', sum(sizes.values()))
