# Export Marigold (diffusers) to fp32 ONNX: shared vae_encoder/vae_decoder + one unet per task.
import sys, os, torch, json
from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline, MarigoldDepthPipeline
from huggingface_hub import snapshot_download
out, what = sys.argv[1], sys.argv[2:]
torch.set_num_threads(os.cpu_count())
PATS = ['*.json', '*.txt', 'tokenizer/*', 'unet/diffusion_pytorch_model.safetensors', 'vae/diffusion_pytorch_model.safetensors', 'text_encoder/model.safetensors']
CLS = {'appearance': ('prs-eth/marigold-iid-appearance-v1-1', MarigoldIntrinsicsPipeline), 'lighting': ('prs-eth/marigold-iid-lighting-v1-1', MarigoldIntrinsicsPipeline),
       'normals': ('prs-eth/marigold-normals-v1-1', MarigoldNormalsPipeline), 'depth': ('prs-eth/marigold-depth-v1-1', MarigoldDepthPipeline)}
def load(task):
    repo, C = CLS[task]
    return C.from_pretrained(snapshot_download(repo, allow_patterns=PATS), torch_dtype=torch.float32)
class Enc(torch.nn.Module):
    def __init__(s, vae): super().__init__(); s.vae = vae; s.k = vae.config.scaling_factor
    def forward(s, image):  # image in [-1,1], Bx3xHxW (H,W multiple of 8)
        h = s.vae.encoder(image); m = s.vae.quant_conv(h)
        return m[:, :4] * s.k    # latent_dist.mode() == mean
class Dec(torch.nn.Module):
    def __init__(s, vae): super().__init__(); s.vae = vae; s.k = vae.config.scaling_factor
    def forward(s, latent):  # Bx4xhxw -> Bx3xHxW in [0,1]
        x = s.vae.decode(latent / s.k, return_dict=False)[0]
        return (x.clamp(-1, 1) + 1) * 0.5
class UNet(torch.nn.Module):
    def __init__(s, unet, emb): super().__init__(); s.unet = unet; s.register_buffer('emb', emb)
    def forward(s, sample, timestep):  # sample Bx(4+4T)xhxw, timestep int64 [1]
        return s.unet(sample, timestep, encoder_hidden_states=s.emb.expand(sample.shape[0], -1, -1), return_dict=False)[0]
def empty_emb(p):
    ids = p.tokenizer('', padding='do_not_pad', max_length=p.tokenizer.model_max_length, truncation=True, return_tensors='pt').input_ids
    with torch.no_grad(): return p.text_encoder(ids)[0]
meta = {}
for i, task in enumerate(what):
    p = load(task)
    emb = empty_emb(p); meta[task] = {'unet_in': p.unet.config.in_channels, 'unet_out': p.unet.config.out_channels, 'emb_sum': float(emb.sum()), 'emb_shape': list(emb.shape), 'target_properties': getattr(p, 'target_properties', None)}
    torch.save(emb, f'{out}/{task}_emb.pt')
    d = {'sample': {0: 'b', 2: 'h', 3: 'w'}}
    with torch.no_grad():
        if i == 0 and not os.path.exists(f'{out}/vae_decoder.fp32.onnx'):
            torch.onnx.export(Enc(p.vae).eval(), (torch.randn(1, 3, 64, 64),), f'{out}/vae_encoder.fp32.onnx', input_names=['image'], output_names=['latent'], dynamic_axes={'image': {0: 'b', 2: 'H', 3: 'W'}, 'latent': {0: 'b', 2: 'h', 3: 'w'}}, opset_version=17, dynamo=False)
            torch.onnx.export(Dec(p.vae).eval(), (torch.randn(1, 4, 8, 8),), f'{out}/vae_decoder.fp32.onnx', input_names=['latent'], output_names=['image'], dynamic_axes={'latent': {0: 'b', 2: 'h', 3: 'w'}, 'image': {0: 'b', 2: 'H', 3: 'W'}}, opset_version=17, dynamo=False)
            print('vae done', flush=True)
        u = UNet(p.unet, emb).eval()
        cin = p.unet.config.in_channels
        os.makedirs(f'{out}/unet_{task}', exist_ok=True)
        torch.onnx.export(u, (torch.randn(1, cin, 18, 22), torch.tensor([999], dtype=torch.int64)), f'{out}/unet_{task}/unet.fp32.onnx', input_names=['sample', 'timestep'], output_names=['out'],
                          dynamic_axes={'sample': {0: 'b', 2: 'h', 3: 'w'}, 'out': {0: 'b', 2: 'h', 3: 'w'}}, opset_version=17, dynamo=False)
        print(task, 'unet done', meta[task], flush=True)
    del p, u
json.dump(meta, open(f'{out}/meta.json', 'w'), indent=1)
