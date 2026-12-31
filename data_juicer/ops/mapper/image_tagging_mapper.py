from collections import Counter
from typing import Optional

import numpy as np

from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import load_data_with_context, load_image
from data_juicer.utils.model_utils import get_model, prepare_model, ram, torch

from ..base_op import OPERATORS, TAGGING_OPS, UNFORKABLE, Mapper
from ..op_fusion import LOADED_IMAGES

OP_NAME = "image_tagging_mapper"


def _tag_logits(model):
    class TagLogits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual_encoder = model.visual_encoder
            self.image_proj = model.image_proj
            self.wordvec_proj = model.wordvec_proj
            self.tagging_head = model.tagging_head
            self.fc = model.fc
            self.register_buffer("descriptions", model.label_embed.detach().view(model.num_class, -1, 512))
            self.register_buffer("scale", model.reweight_scale.detach().exp())

        def forward(self, images):
            features = self.image_proj(self.visual_encoder(images))
            pooled = features[:, 0, :]
            pooled = pooled / pooled.norm(dim=-1, keepdim=True)
            scores = (self.scale * pooled) @ self.descriptions.flatten(0, 1).t()
            weights = scores.reshape(-1, *self.descriptions.shape[:2]).softmax(dim=-1)
            labels = torch.bmm(weights.transpose(0, 1), self.descriptions).transpose(0, 1)
            embeddings = self.wordvec_proj(labels).relu()
            hidden = self.tagging_head(
                encoder_embeds=embeddings,
                encoder_hidden_states=features,
                encoder_attention_mask=torch.ones(features.shape[:2], dtype=torch.long, device=images.device),
                return_dict=False,
                mode="tagging",
            )[0]
            return self.fc(hidden).squeeze(-1)

    return TagLogits().eval()


def _compile_openvino(network, precision, batch_size):
    import openvino as ov

    example = torch.zeros(batch_size, 3, 384, 384)
    graph = ov.convert_model(network, example_input=example, input=list(example.shape))
    hint = {"fp32": "f32", "fp16": "f16", "bf16": "bf16"}[precision]
    config = {
        "INFERENCE_PRECISION_HINT": hint,
        "INFERENCE_NUM_THREADS": torch.get_num_threads(),
        "NUM_STREAMS": 1,
        "ENABLE_CPU_PINNING": False,
    }
    compiled = ov.Core().compile_model(graph, "CPU", config)
    if compiled.get_property("INFERENCE_PRECISION_HINT") != getattr(ov.Type, hint):
        raise RuntimeError(f"OpenVINO CPU did not accept {precision}")
    return compiled


@TAGGING_OPS.register_module(OP_NAME)
@UNFORKABLE.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
@LOADED_IMAGES.register_module(OP_NAME)
class ImageTaggingMapper(Mapper):
    """Generates image tags for each image in the sample.

    This operator processes images to generate descriptive tags. It uses a Hugging Face
    model to analyze the images and produce relevant tags. The tags are stored in the
    specified field, defaulting to 'image_tags'. If the tags are already present in the
    sample, the operator will not recompute them. For samples without images, an empty tag
    array is assigned. The generated tags are sorted by frequency and stored as a list of
    strings."""

    _accelerator = "cuda"

    def __init__(
        self,
        tag_field_name: str = MetaKeys.image_tags,
        *args,
        cpu_backend: Optional[str] = None,
        cpu_precision: Optional[str] = None,
        cpu_batch_size: int = 1,
        **kwargs,
    ):
        """
        Initialization method.
        :param tag_field_name: the field name to store the tags. It's
            "image_tags" in default.
        :param cpu_backend: 'pytorch' or 'openvino'. Omit CPU options for the original path.
        :param cpu_precision: 'fp32' (default), 'fp16' or 'bf16'. Precision alone selects PyTorch.
        :param cpu_batch_size: Images per CPU forward within one sample.
        :param args: extra args
        :param kwargs: extra args
        """
        if cpu_backend not in (None, "pytorch", "openvino"):
            raise ValueError("cpu_backend must be pytorch or openvino")
        if cpu_precision not in (None, "fp32", "fp16", "bf16"):
            raise ValueError("cpu_precision must be fp32, fp16 or bf16")
        if not isinstance(cpu_batch_size, int) or cpu_batch_size < 1:
            raise ValueError("cpu_batch_size must be a positive integer")
        if cpu_backend or cpu_precision or cpu_batch_size != 1:
            if kwargs.get("accelerator") not in (None, "cpu"):
                raise ValueError("CPU optimizations require accelerator='cpu'")
            kwargs["accelerator"] = "cpu"
            cpu_backend = cpu_backend or "pytorch"
        self.cpu_backend = cpu_backend
        self.cpu_precision = cpu_precision or "fp32"
        self.cpu_batch_size = cpu_batch_size
        kwargs["memory"] = "9GB" if kwargs.get("memory", 0) == 0 else kwargs["memory"]
        super().__init__(*args, **kwargs)
        LazyLoader.check_packages(
            ["ram @ git+https://github.com/cmgzn/recognize-anything.git@889201b76458513d04afde5d4cfa376aa9e33ebf"]
        )
        self.model_key = prepare_model(
            model_type="recognizeAnything", pretrained_model_name_or_path="ram_plus_swin_large_14m.pth", input_size=384
        )
        self.transform = ram.get_transform(image_size=384)
        self.tag_field_name = tag_field_name

    def _cpu_tags(self, model, images, keys):
        if not hasattr(model, "_dj_tag_predictor"):
            network = _tag_logits(model)
            if self.cpu_backend == "openvino":
                network = _compile_openvino(network, self.cpu_precision, self.cpu_batch_size)
            model._dj_tag_predictor = network
        dtype = torch.float16 if self.cpu_precision == "fp16" else torch.bfloat16
        autocast = self.cpu_backend == "pytorch" and self.cpu_precision != "fp32"
        tags = []
        with torch.no_grad(), torch.autocast("cpu", dtype=dtype, enabled=autocast):
            for start in range(0, len(keys), self.cpu_batch_size):
                batch = keys[start : start + self.cpu_batch_size]
                inputs = torch.stack([self.transform(images[key]) for key in batch])
                if self.cpu_backend == "openvino":
                    if len(batch) < self.cpu_batch_size:
                        padding = inputs[-1:].expand(self.cpu_batch_size - len(batch), -1, -1, -1)
                        inputs = torch.cat((inputs, padding))
                    output = model._dj_tag_predictor(inputs.numpy(), share_inputs=True)[0]
                    logits = torch.from_numpy(output[: len(batch)])
                else:
                    logits = model._dj_tag_predictor(inputs)
                selected = (logits.float().sigmoid() > model.class_threshold).numpy()
                selected[:, model.delete_tag_index] = False
                tags.extend(" | ".join(model.tag_list[row]) for row in selected)
        return tags

    def process_single(self, sample, rank=None, context=False):
        # check if it's generated already
        if self.tag_field_name in sample[Fields.meta]:
            return sample

        # there is no image in this sample
        if self.image_key not in sample or not sample[self.image_key]:
            sample[Fields.meta][self.tag_field_name] = np.array([[]], dtype=np.str_)
            return sample

        # load images
        loaded_image_keys = sample[self.image_key]
        sample, images = load_data_with_context(
            sample, context, loaded_image_keys, load_image, mm_bytes_key=self.image_bytes_key
        )

        model = get_model(self.model_key, rank, self.use_cuda())
        if self.cpu_backend:
            predictions = self._cpu_tags(model, images, loaded_image_keys)
        else:
            predictions = []
            for key in loaded_image_keys:
                image_tensor = torch.unsqueeze(self.transform(images[key]), dim=0).to(next(model.parameters()).device)
                with torch.no_grad():
                    tags, _ = model.generate_tag(image_tensor)
                predictions.append(tags[0])

        image_tags = []
        for prediction in predictions:
            words = [word.strip() for word in prediction.split("|")]
            word_count = Counter(words)
            sorted_word_list = [item for item, _ in word_count.most_common()]
            image_tags.append(np.array(sorted_word_list, dtype=np.str_))

        sample[Fields.meta][self.tag_field_name] = image_tags
        return sample
