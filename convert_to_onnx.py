import argparse
import os
import shutil
from pathlib import Path

import onnx
import torch
from packaging import version
from torch.onnx import export

from diffusers import ZImagePipeline


is_torch_less_than_1_11 = version.parse(version.parse(torch.__version__).base_version) < version.parse("1.11")


def onnx_export(
    model,
    model_args: tuple,
    output_path: Path,
    ordered_input_names,
    output_names,
    dynamic_axes,
    opset,
    use_external_data_format=False,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # PyTorch deprecated the `enable_onnx_checker` and `use_external_data_format` arguments in v1.11,
    # so we check the torch version for backwards compatibility
    if is_torch_less_than_1_11:
        export(
            model,
            model_args,
            f=output_path.as_posix(),
            input_names=ordered_input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            use_external_data_format=use_external_data_format,
            enable_onnx_checker=True,
            opset_version=opset,
        )
    else:
        export(
            model,
            model_args,
            f=output_path.as_posix(),
            input_names=ordered_input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            opset_version=opset,
            dynamo = False
        )


@torch.no_grad()
def convert_text_encoder(model_path: str, output_path: str, opset: int, fp16: bool = False):
    dtype = torch.float16 if fp16 else torch.float32
    if fp16 and torch.cuda.is_available():
        device = "cuda"
    elif fp16 and not torch.cuda.is_available():
        raise ValueError("`float16` model export is only supported on GPUs with CUDA")
    else:
        device = "cpu"

    pipeline = ZImagePipeline.from_pretrained(
            'Tongyi-MAI/Z-Image-Turbo',
            torch_dtype=dtype
        ).to(device)

    output_path = Path(output_path)

    # TEXT ENCODER
    num_tokens = pipeline.text_encoder.config.max_position_embeddings
    text_hidden_size = pipeline.text_encoder.config.hidden_size
    pipeline.text_encoder.config.use_cache = False
    pipeline.text_encoder.use_cache = False

    text_input = pipeline.tokenizer(
        "A sample prompt",
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    onnx_export(
        pipeline.text_encoder,
        # casting to torch.int32 until the CLIP fix is released: https://github.com/huggingface/transformers/pull/18515/files
        model_args=(text_input.input_ids.to(device=device, dtype=torch.int32)),
        output_path=output_path / "text_encoder" / "model.onnx",
        ordered_input_names=["input_ids"],
        output_names=["last_hidden_state", "pooler_output"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
        },
        opset=opset,
    )
    del pipeline.text_encoder


@torch.no_grad()
def convert_diffusion_transformer(model_path: str, output_path: str, opset: int, fp16: bool = False):
    dtype = torch.float16 if fp16 else torch.float32
    if fp16 and torch.cuda.is_available():
        device = "cuda"
    elif fp16 and not torch.cuda.is_available():
        raise ValueError("`float16` model export is only supported on GPUs with CUDA")
    else:
        device = "cpu"

    pipeline = ZImagePipeline.from_pretrained(
            'Tongyi-MAI/Z-Image-Turbo',
            torch_dtype=dtype
        ).to(device)

    output_path = Path(output_path)

    num_tokens = pipeline.text_encoder.config.max_position_embeddings
    hidden_size = pipeline.text_encoder.config.hidden_size

    # DIFFUSION TRANSFORMER
    dit_in_channels = pipeline.transformer.config.in_channels
    dit_sample_size = 128
    transformer_path = output_path / "transformer" / "model.onnx"

    dit_inputs=(
            [torch.randn(dit_in_channels, 1, dit_sample_size, dit_in_channels).to(device=device, dtype=dtype)],
            torch.randn(1).to(device=device, dtype=dtype),
            [torch.randn(num_tokens, hidden_size).to(device=device, dtype=dtype)],
            False,
        )

    dit_input_names = ["x", "t", "cap_feats", "return_dict"]
    output_names = ["out_x"]
    dynamic_axes = {
            "x": {2: "height", 3: "width"},
            "encoder_hidden_states": {0: "sequence"},
        }

    onnx_export(
        pipeline.transformer,
        model_args = dit_inputs,
        output_path = transformer_path,
        ordered_input_names = dit_input_names,
        output_names = output_names,
        dynamic_axes = dynamic_axes,
        opset = opset
    )

    transformer_path = str(transformer_path.absolute().as_posix())
    transformer_dir = os.path.dirnam(transformer_path)
    transformer = onnx.load(transformer_path)

    onnx.save_model(
        transformer,
        transformer_path,
        all_tensors_to_one_file = True,
        location="weights.pb",
        convert_attribute=False,
    )

    del pipeline.transformer
    


    onnx_export(
        pipeline.text_encoder,
        # casting to torch.int32 until the CLIP fix is released: https://github.com/huggingface/transformers/pull/18515/files
        model_args=(text_input.input_ids.to(device=device, dtype=torch.int32)),
        output_path=output_path / "text_encoder" / "model.onnx",
        ordered_input_names=["input_ids"],
        output_names=["last_hidden_state", "pooler_output"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
        },
        opset=opset,
    )
    del pipeline.text_encoder

if __name__ == "__main__":
    convert_diffusion_transformer("", "/models/Z-Image_ONNX", opset = 20, fp16 = True)