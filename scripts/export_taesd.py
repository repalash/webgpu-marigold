# TAESD decoder (madebyollin/taesd, SD1/SD2 latent space) to ONNX with the same IO as vae_decoder:
# scaled latent Bx4xhxw -> Bx3xHxW in [0,1]. AutoencoderTiny takes the scaled latent directly (scaling_factor 1.0).
import sys, torch
from diffusers import AutoencoderTiny
from huggingface_hub import snapshot_download
tiny = AutoencoderTiny.from_pretrained(snapshot_download('madebyollin/taesd'), torch_dtype=torch.float32).eval()
class Dec(torch.nn.Module):
    def __init__(s, t): super().__init__(); s.t = t
    def forward(s, latent): return (s.t.decode(latent, return_dict=False)[0].clamp(-1, 1) + 1) * 0.5
with torch.no_grad():
    torch.onnx.export(Dec(tiny), (torch.randn(1, 4, 18, 22),), sys.argv[1], input_names=['latent'], output_names=['image'],
                      dynamic_axes={'latent': {0: 'b', 2: 'h', 3: 'w'}, 'image': {0: 'b', 2: 'H', 3: 'W'}}, opset_version=17, dynamo=False)
print('ok')
