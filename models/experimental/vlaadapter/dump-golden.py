"""Run the original VLA-Adapter on fixed-input.json in FP32 and save a reference dump.

    python dump-golden.py <out folder> [--device cuda|cpu] [--src DIR] [--ckpt DIR]

The dump is three files, vision / llm / policy.safetensors, in the format of
models/vla-adapter-notes/B1-dump.md. The run goes through the original's own
get_vla_action(), with three changes and no edit to the original's files:

  - The model, the proprio projector and the action head are FP32. The original
    casts to BF16 in a few places (the model load, the action hidden states, the
    proprio); those modules see torch.bfloat16 as torch.float32 here. One BF16
    rounding stays: the policy's RoPE frequencies, as the reference dumps have them.
  - TF32 is off, so NVIDIA GPUs compute FP32 matmuls in FP32.
  - The model is loaded with from_pretrained() directly. get_vla() would copy
    the original's Python files into the checkpoint folder first.

The values are taken with forward hooks and by wrapping two methods
(predict_action of the model and of the action head), not by changing the code.

Needs the original at commit 23fa0c9 (--src), the LIBERO-Spatial-Pro checkpoint
with its tokenizer files (--ckpt), and its environment: Python 3.10, torch 2.2.0,
transformers 4.40.1, timm 0.9.10, tensorflow 2.15 (the image preprocessing is
TensorFlow's) and safetensors. dlimp and tensorflow_datasets, which the original's
training data code imports, are stood in for (see below).
"""

import argparse
import importlib.abc
import importlib.machinery
import json
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("out", type=Path, help="the dump folder, e.g. data/ckpts/vlaadapter/golden-nvidia")
parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
parser.add_argument("--src", type=Path, default=REPO / "data/src/VLA-Adapter", help="the original's checkout")
parser.add_argument("--ckpt", type=Path, default=REPO / "data/ckpts/vlaadapter/LIBERO-Spatial-Pro")
parser.add_argument("--input", type=Path, default=REPO / "models/experimental/vlaadapter/fixed-input.json")
args = parser.parse_args()

# The original reads its robot constants from sys.argv; with no robot named it picks LIBERO.
sys.argv = sys.argv[:1]
sys.path.insert(0, str(args.src))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

# --- FP32 -----------------------------------------------------------------------------
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


class _Fp32Torch(types.ModuleType):
    """torch, except that torch.bfloat16 is torch.float32."""

    def __getattr__(self, name):
        return torch.float32 if name == "bfloat16" else getattr(torch, name)


FP32_TORCH = _Fp32Torch("torch")


# --- The training data stack, unused here ----------------------------------------------
# Importing prismatic imports its training code: the RLDS pipeline needs dlimp,
# tensorflow_datasets and tensorflow_graphics, the metrics wandb. tensorflow_datasets 4.9.3 does not import
# on Windows (it needs the Unix-only resource module). Inference never runs that code, so
# these packages and their submodules are stand-ins that accept whatever the pipeline's
# module level asks of them (type annotations, decorators, constants).
STAND_INS = ("dlimp", "tensorflow_datasets", "tensorflow_graphics", "wandb")


class _Anything:
    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        return self

    def __getitem__(self, key):
        return self


class _StandIn(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Anything()


class _StandInFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in STAND_INS:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = _StandIn(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _StandInFinder())

import experiments.robot.openvla_utils as ou  # noqa: E402
import prismatic.extern.hf.modeling_prismatic as mp  # noqa: E402
import prismatic.models.action_heads as ah  # noqa: E402
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig  # noqa: E402
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor  # noqa: E402
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor  # noqa: E402

for module in (ou, mp, ah):
    module.torch = FP32_TORCH

device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
if device.type == "cuda" and not torch.cuda.is_available():
    sys.exit("CUDA is not available; pass --device cpu")
ou.DEVICE = device

# --- The model, as initialize_model() in run_libero_eval.py builds it -------------------
cfg = types.SimpleNamespace(
    pretrained_checkpoint=str(args.ckpt),
    use_l1_regression=True,
    use_minivlm=True,
    use_film=False,
    num_images_in_input=2,
    use_proprio=True,
    center_crop=True,
    num_open_loop_steps=8,
    unnorm_key="libero_spatial_no_noops",
    save_version="vla-adapter",
    use_pro_version=True,
)

AutoConfig.register("openvla", OpenVLAConfig)
AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
AutoModelForVision2Seq.register(OpenVLAConfig, mp.OpenVLAForActionPrediction)

print(f"loading {args.ckpt} on {device}")
vla = AutoModelForVision2Seq.from_pretrained(
    cfg.pretrained_checkpoint, torch_dtype=torch.float32, low_cpu_mem_usage=False, trust_remote_code=False
)
vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)

if device.type == "cuda":
    # On Windows a CUDA allocation past the free memory spills to system memory and the
    # run slows to a crawl instead of failing, so check first. The action head is about
    # 0.9 GB in FP32; the activations and the CUDA context take well under 1 GB.
    need = sum(p.numel() * p.element_size() for p in vla.parameters()) + (0.9 + 1.0) * 2**30
    free, total = torch.cuda.mem_get_info(device)
    print(f"GPU memory: {free / 2**30:.1f} GB free of {total / 2**30:.1f} GB, the run needs about {need / 2**30:.1f} GB")
    if free < need:
        sys.exit(f"the GPU has {free / 2**30:.1f} GB free of {total / 2**30:.1f} GB; the FP32 run needs about "
                 f"{need / 2**30:.1f} GB. Close the programs using it, or pass --device cpu.")
vla.eval().to(device)
ou._load_dataset_stats(vla, cfg.pretrained_checkpoint)
vla.set_version(cfg.save_version)

proprio_projector = ou.get_proprio_projector(cfg, vla.llm_dim, proprio_dim=8)
action_head = ou.get_action_head(cfg, vla.llm_dim)
processor = ou.get_processor(cfg)
# The policy's RoPE frequencies are a buffer the checkpoint does not hold: the original
# computes them in FP32 and its .to(torch.bfloat16) rounds them to BF16. golden and
# golden-amd keep that rounding (the model cast to BF16, then back to FP32), so do the same:
# with FP32 frequencies the policy blocks drift from them by up to 0.35 and the action by 0.006.
for block in action_head.model.mlp_resnet_blocks:
    block.rope.inv_freq = block.rope.inv_freq.to(torch.float32).to(torch.bfloat16).float()
assert cfg.unnorm_key in vla.norm_stats, f"{cfg.unnorm_key} is not in dataset_statistics.json"

for name, module in [("vla", vla), ("proprio_projector", proprio_projector), ("action_head", action_head)]:
    dtypes = {p.dtype for p in module.parameters()}
    assert dtypes == {torch.float32}, f"{name} is {dtypes}, not FP32"

# --- Capture --------------------------------------------------------------------------
dump = {}
patches = {"dino": [], "siglip": []}


def keep(name, tensor):
    # A copy: on the CPU .to() returns the same storage, and hidden.00 is inputs_embeds itself.
    dump[name] = tensor.detach().to("cpu", torch.float32).clone().contiguous()


def on_featurizer(module, inputs, output):
    # One call per camera, agentview first. DINOv2 gives 1024 channels, SigLIP 1152.
    patches[{1024: "dino", 1152: "siglip"}[output.shape[-1]]].append(output)


vla.vision_backbone.featurizer.register_forward_hook(on_featurizer)
vla.vision_backbone.fused_featurizer.register_forward_hook(on_featurizer)
vla.projector.register_forward_hook(lambda m, i, o: keep("vision.projected", o))


def on_llm_input(module, a, kwargs):
    keep("llm.inputs_embeds", kwargs["inputs_embeds"])
    keep("llm.attention_mask", kwargs["attention_mask"])


def on_llm_output(module, a, kwargs, output):
    for i, hidden in enumerate(output.hidden_states):
        keep(f"llm.hidden.{i:02d}", hidden)


vla.language_model.register_forward_pre_hook(on_llm_input, with_kwargs=True)
vla.language_model.register_forward_hook(on_llm_output, with_kwargs=True)

for i, block in enumerate(action_head.model.mlp_resnet_blocks):
    block.register_forward_hook(lambda m, inp, out, i=i: keep(f"policy.block.{i:02d}", out))

vla_predict = vla.predict_action


def predict_action(input_ids=None, **kwargs):
    keep("input.input_ids", input_ids)
    keep("input.pixel_values", kwargs["pixel_values"])
    return vla_predict(input_ids=input_ids, **kwargs)


vla.predict_action = predict_action

head_predict = action_head.predict_action


def head_predict_action(actions_hidden_states, proprio=None, proprio_projector=None, **kwargs):
    keep("policy.input", actions_hidden_states)
    keep("input.proprio_norm", proprio.reshape(-1))
    action = head_predict(actions_hidden_states, proprio=proprio, proprio_projector=proprio_projector, **kwargs)
    keep("action.normalized", action)
    return action


action_head.predict_action = head_predict_action

# --- Run ------------------------------------------------------------------------------
fixed = json.loads(args.input.read_text(encoding="utf-8"))
images = {k: np.array(Image.open(REPO / v).convert("RGB")) for k, v in fixed["images"].items()}
state = np.array(fixed["state"], dtype=np.float64)

# The images are in the training orientation already: the 180-degree turn of the eval
# (get_libero_image) is for images straight from the simulator, so it is not applied.
obs = {"full_image": images["agentview"], "wrist_image": images["wrist"], "state": state.copy()}
keep("input.proprio", torch.from_numpy(state))

actions = ou.get_vla_action(
    cfg,
    vla,
    processor,
    obs,
    fixed["instruction"],
    action_head=action_head,
    proprio_projector=proprio_projector,
    use_film=cfg.use_film,
    use_minivlm=cfg.use_minivlm,
)
keep("action.final", torch.from_numpy(np.stack(actions)))
keep("vision.dino", torch.cat(patches["dino"], dim=1))
keep("vision.siglip", torch.cat(patches["siglip"], dim=1))

# --- Save -----------------------------------------------------------------------------
FILES = {
    "vision.safetensors": ["input.pixel_values", "vision.dino", "vision.siglip", "vision.projected"],
    "llm.safetensors": ["input.input_ids", "llm.inputs_embeds", "llm.attention_mask"]
    + [f"llm.hidden.{i:02d}" for i in range(25)],
    "policy.safetensors": ["input.proprio", "input.proprio_norm", "policy.input"]
    + [f"policy.block.{i:02d}" for i in range(24)]
    + ["action.normalized", "action.final"],
}
meta = {
    "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    "torch": torch.__version__,
    "source": "VLA-Adapter 23fa0c9, get_vla_action, FP32, TF32 off",
}
args.out.mkdir(parents=True, exist_ok=True)
for file, keys in FILES.items():
    missing = [k for k in keys if k not in dump]
    assert not missing, f"{file}: not captured: {missing}"
    save_file({k: dump[k] for k in keys}, str(args.out / file), metadata=meta)

np.set_printoptions(precision=4, suppress=True)
print(f"saved {sum(map(len, FILES.values()))} tensors to {args.out} ({meta['device']}, torch {meta['torch']})")
print("action.final, first step:", dump["action.final"][0].numpy())
