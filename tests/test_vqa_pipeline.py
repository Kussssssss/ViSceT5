"""Exercise the real multimodal modules with tiny, offline random backbones."""

import copy
import itertools
import json
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    CLIPVisionConfig,
    CLIPVisionModel,
    HfArgumentParser,
    PreTrainedTokenizerFast,
    Seq2SeqTrainingArguments,
    T5Config,
    T5ForConditionalGeneration,
)

from configs.arguments import CustomTrainingArguments, DataArguments, ModelArguments
from configs.model_config import OpenViVQAConfig
from data.dataset import ViT5VQADataset
from data.collator import TWA_SEED
from data.ocr_correction import OCRCorrector
from models.modules.qa_clip import QACLIPEncoder
from models.openvivqa_model import OpenViVQAModel
from training.common import (
    PROJECT_ROOT,
    build_collator,
    load_model_and_tokenizer,
    parse_args_with_yaml_and_cli,
)
from training.metrics import compute_f1_em
from training.trainer import VQATrainer
from transformers.models.t5.modeling_t5 import T5LayerNorm
import transformers.modeling_utils as hf_modeling_utils


def test_memory_audit_uses_same_batch_and_real_optimizer(
    make_model, tokenizer, samples, tmp_path, monkeypatch
):
    from scripts import profile_training_memory as audit

    model = make_model(ablation_use_qaclip=True)
    monkeypatch.setattr(
        audit, "load_model_and_tokenizer", lambda checkpoint, overrides=None: (model, tokenizer)
    )
    monkeypatch.setattr(
        audit, "load_dataframes", lambda *args: {"train": pd.DataFrame(samples)}
    )
    batch_path = tmp_path / "audit-batch.pt"
    output = tmp_path / "memory-audit"
    arguments = [
        "--output_dir",
        str(output),
        "--audit_batch_file",
        str(batch_path),
        "--per_device_train_batch_size",
        "2",
        "--gradient_accumulation_steps",
        "2",
        "--remove_unused_columns",
        "false",
        "--audit_steps",
        "3",
    ]
    audit.main(arguments)
    manifest = json.loads((output / "manifest.json").read_text())
    events = json.loads((output / "memory_trace.json").read_text())
    report = json.loads((output / "parameters_after_optimizer.json").read_text())
    assert batch_path.is_file()
    assert len([e for e in events if e["phase"] == "after_forward"]) == 6
    assert len([e for e in events if e["phase"] == "after_optimizer"]) == 3
    assert all(
        group["trainable"] == group["in_optimizer"]
        for group in report["groups"].values()
    )
    assert report["groups"]["vit5"]["with_gradient"] > 0
    assert report["groups"]["ocr_encoder"]["with_gradient"] > 0
    assert report["groups"]["qa_clip"]["with_gradient"] > 0
    assert "visual_search" not in report["groups"]
    missing = [
        n
        for n, p in report["parameters"].items()
        if p["requires_grad"] and not p["has_gradient"]
    ]
    assert not missing  # unused branches are not built at all
    shape = next(e for e in events if e["phase"] == "after_forward")["shapes"][
        "vit5.encoder"
    ]
    assert len(shape) == 2
    assert shape[1]["shape"] == [2, 16, 32]  # question 8 + patches 4 + OCR tokens 4

    def unexpected_data_load(*args):
        raise AssertionError("A saved audit batch must bypass the dataset/collator.")

    monkeypatch.setattr(audit, "load_dataframes", unexpected_data_load)
    audit.main(arguments)
    repeated = json.loads((output / "manifest.json").read_text())
    assert manifest["batch_sha256"] == repeated["batch_sha256"]


@pytest.fixture(autouse=True)
def offline_backbones(monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    text_config = T5Config(
        vocab_size=32,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        dropout_rate=0,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    vision_config = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=32,
        patch_size=16,
        instruction_dim=32,
        integration_point="late",
        freeze_clip=True,
    )
    monkeypatch.setattr(
        T5ForConditionalGeneration,
        "from_pretrained",
        lambda *a, **k: T5ForConditionalGeneration(text_config),
    )
    monkeypatch.setattr(
        QACLIPEncoder,
        "from_pretrained",
        lambda *a, **k: QACLIPEncoder(
            copy.deepcopy(vision_config), integration_point=k.get("integration_point"),
            gated_joint=k.get("gated_joint"),
        ),
    )


@pytest.fixture
def tokenizer():
    words = [
        "<pad>",
        "</s>",
        "<unk>",
        "biển",
        "hiệu",
        "ghi",
        "gì",
        "cà",
        "phê",
        "sữa",
        "123",
        "trà",
    ]
    backend = Tokenizer(
        WordLevel(dict(zip(words, range(len(words)))), unk_token="<unk>")
    )
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )


TINY = dict(
    image_size=32,
    ocr_d_det=4,
    ocr_d_rec=4,
    ocr_max_scene_text=9,
    char_max_num=12,
    text_max_input_length=8,
    text_max_target_length=6,
    generation_max_new_tokens=3,
    generation_num_beams=1,
)


@pytest.fixture
def make_model():
    def build(**flags):
        torch.manual_seed(7)
        return OpenViVQAModel(OpenViVQAConfig(**{**TINY, **flags}))

    return build


@pytest.fixture
def model(make_model):
    # Original-OCR layout (no related copy: TWC off) for the collator/loader tests.
    return make_model()


@pytest.fixture
def corrector(samples):
    return OCRCorrector(train_frame=pd.DataFrame(samples), label_list=[0.9, 0.9])


@pytest.fixture
def samples(tmp_path):
    paths = []
    for index in range(2):
        image_path, ocr_path = (
            tmp_path / f"image-{index}.png",
            tmp_path / f"ocr-{index}.npy",
        )
        Image.new("RGB", (40, 32), color=(90 + index * 20, 120, 180)).save(image_path)
        features = {
            "texts": ["CÀ PHÊ", "cà phê", "!!!", "123", "SỮA"],
            "boxes": np.array(
                [
                    [0, 0, 16, 8],
                    [0, 0, 16, 8],
                    [20, 0, 32, 8],
                    [0, 16, 10, 24],
                    [20, 16, 36, 24],
                ],
                dtype=np.float32,
            ),
            "det_features": np.repeat(
                np.arange(5, dtype=np.float32)[:, None], 4, axis=1
            ),
            "rec_features": np.repeat(
                (np.arange(5, dtype=np.float32) + 10)[:, None], 4, axis=1
            ),
            "scores": np.ones(5, dtype=np.float32),
            "width": 40,
            "height": 32,
        }
        np.save(ocr_path, features)
        paths.append(
            {
                "image_path": str(image_path),
                "ocr_path": str(ocr_path),
                "question": "biển hiệu ghi gì",
                "answer": "cà phê",
            }
        )
    return paths


def test_collator_preserves_original_alignment(model, tokenizer, samples):
    collator = build_collator(model, tokenizer)
    batch = collator(samples)
    assert batch["ocr_info"][0]["texts"] == ["cà phê", "123", "sữa"]
    assert batch["ocr_info"][0]["det_features"][:3, 0].tolist() == [0, 3, 4]
    assert batch["ocr_info"][0]["rec_features"][:3, 0].tolist() == [10, 13, 14]
    assert batch["ocr_to_word_map"][0].tolist() == [0, 0, 1, 2]
    assert batch["ocr_word_mask"][0].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    assert (batch["labels"] == -100).any()
    again = collator(samples)
    for key, value in batch.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, again[key])


def test_ocr_feature_ablations_and_positional_fusion(make_model, tokenizer, samples):
    model = make_model(ablation_use_ocr=True, ocr_full_features=True)
    batch = build_collator(model, tokenizer)(samples[:1])
    args = [batch[k] for k in ("ocr_info", "ocr_input_ids", "ocr_attention_mask",
                                "ocr_to_word_map", "ocr_char_ids", "ocr_char_mask")]
    model.eval()
    # The sample maps four tokens to three words: [0, 0, 1, 2].
    assert batch["ocr_to_word_map"][0].tolist() == [0, 0, 1, 2]
    captured = []
    original = model.semantic_ocr_embedding.forward

    def capture(info, text, char, **kwargs):
        captured.append((info[0]["det"].detach().clone(), kwargs.get("spatial_mask")))
        return original(info, text, char, **kwargs)

    with patch.object(model.semantic_ocr_embedding, "forward", side_effect=capture):
        aligned = model._encode_ocr(*args)
        model.config.ocr_align_spatial_visual = False
        unaligned = model._encode_ocr(*args)
    assert captured[0][0][:, 0].tolist() == [0, 0, 3, 4]
    assert captured[1][0][:, 0].tolist() == [0, 3, 4, 0]
    assert captured[1][1].flatten().tolist() == [True, True, True, False]
    assert not torch.allclose(aligned, unaligned)
    model.config.ocr_align_spatial_visual = True
    # Changing an excluded stream cannot affect the output, even through projection biases.
    for flag, key in (("ocr_use_char", "ocr_char_ids"), ("ocr_use_bbox", "boxes"),
                      ("ocr_use_visual", "det_features")):
        setattr(model.config, flag, False)
        first = model._encode_ocr(*args)
        altered = copy.deepcopy(batch)
        if key == "ocr_char_ids":
            altered[key].zero_()
        else:
            altered["ocr_info"][0][key].zero_()
            if key == "det_features":
                altered["ocr_info"][0]["rec_features"].zero_()
        changed_args = [altered[k] for k in ("ocr_info", "ocr_input_ids", "ocr_attention_mask",
                                               "ocr_to_word_map", "ocr_char_ids", "ocr_char_mask")]
        torch.testing.assert_close(first, model._encode_ocr(*changed_args))
        setattr(model.config, flag, True)


def test_first_subword_keeps_word_features_and_survives_checkpoint(make_model, tokenizer, samples, tmp_path):
    model = make_model(ablation_use_ocr=False, ocr_full_features=True,
                       ocr_tokenization="first_subword").eval()
    collator = build_collator(model, tokenizer)
    batch = collator([samples[0], {**samples[1], "ocr_path": None}])
    # cà phê has two text tokens; keep cà but retain the whole OCR entry's characters.
    assert batch["ocr_input_ids"][0].tolist() == tokenizer.encode("cà 123 sữa", add_special_tokens=False)
    assert batch["ocr_to_word_map"].tolist() == [[0, 1, 2], [0, -1, -1]]
    assert int(batch["ocr_char_mask"][0, 0].sum()) == len("cà phê")
    assert batch["ocr_info"][0]["det_features"][:3, 0].tolist() == [0, 3, 4]
    args = [batch[k] for k in ("ocr_info", "ocr_input_ids", "ocr_attention_mask",
                                "ocr_to_word_map", "ocr_char_ids", "ocr_char_mask")]
    captured = []
    original = model.semantic_ocr_embedding.forward

    def capture(info, text, char, **kwargs):
        captured.append(info[0]["rec"].detach().clone())
        return original(info, text, char, **kwargs)

    with patch.object(model.semantic_ocr_embedding, "forward", side_effect=capture):
        model._encode_ocr(*args)
    assert captured[0][:, 0].tolist() == [10, 13, 14]
    outputs = model(**batch)
    assert torch.isfinite(outputs["loss"])
    outputs["loss"].backward()
    assert model.get_input_embeddings().weight.grad is not None
    model.save_pretrained(tmp_path)
    loaded = OpenViVQAModel.from_pretrained(tmp_path).eval()
    assert loaded.config.ocr_tokenization == "first_subword"
    # Inference creates its collator from the checkpoint config, without a CLI override.
    inference = build_collator(loaded, tokenizer)([{**samples[0], "answer": None}])
    assert inference["ocr_to_word_map"][0].tolist() == [0, 1, 2]
    with torch.no_grad():
        torch.testing.assert_close(outputs["logits"], loaded(**batch)["logits"])
        assert loaded.generate(**inference, max_new_tokens=2).shape[0] == 1


def test_first_subword_switch_reaches_training_config(monkeypatch):
    from run_pipeline import training_arguments
    monkeypatch.setenv("OCR_TOKENIZATION", "first_subword")
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, _, _ = parse_args_with_yaml_and_cli(parser, training_arguments())
    assert model_args.ocr_tokenization == "first_subword"
    assert OpenViVQAConfig().ocr_tokenization == "all_subwords"
    with pytest.raises(ValueError, match="ocr_tokenization"):
        OpenViVQAConfig(ocr_tokenization="unknown")


def test_collator_unlabelled_and_missing_features(model, tokenizer, samples, tmp_path):
    collator = build_collator(model, tokenizer)
    unlabelled = [{**sample, "answer": "", "ocr_path": None} for sample in samples]
    batch = collator(unlabelled)
    assert "labels" not in batch
    assert batch["ocr_info"][0]["texts"] == ["<unk>"]
    assert batch["ocr_attention_mask"].sum().item() == 2
    with pytest.raises(ValueError, match="entirely"):
        collator([samples[0], unlabelled[1]])
    path = tmp_path / "text-only.npy"
    np.save(path, {"texts": ["cà phê"], "boxes": [[0, 0, 0.5, 0.5]]})
    result = collator([{**samples[0], "ocr_path": str(path)}])
    assert result["ocr_info"][0]["det_features"].count_nonzero().item() == 0


def test_ocr_limits_and_padding_mapping(model, tokenizer, samples):
    model.config.ocr_max_scene_text = 2
    collator = build_collator(model, tokenizer)
    batch = collator([samples[0], {**samples[1], "ocr_path": None}])
    assert batch["ocr_char_ids"].shape[1] == 2
    assert batch["ocr_info"][0]["texts"] == ["cà phê", "123"]
    assert batch["ocr_to_word_map"][1].tolist() == [0, -1, -1]
    assert batch["ocr_attention_mask"][1].tolist() == [1, 0, 0]


def test_palette_transparency_converts_without_warning(
    model, tokenizer, samples, tmp_path
):
    image = Image.new("P", (40, 32), color=1)
    image.putpalette([0, 0, 0, 80, 120, 180] + [0] * (256 * 3 - 6))
    image.info["transparency"] = bytes([0, 255] + [255] * 254)
    path = tmp_path / "palette.png"
    image.save(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = build_collator(model, tokenizer)(
            [{**samples[0], "image_path": str(path)}]
        )
    expected_image = Image.new("RGB", (40, 32), color=(80, 120, 180))
    expected_pixels = model.image_processor(
        images=[expected_image], return_tensors="pt"
    )["pixel_values"]
    torch.testing.assert_close(batch["pixel_values"], expected_pixels)
    assert "pil_images" not in batch
    assert not any("Palette images" in str(warning.message) for warning in caught)


def test_qaclip_load_initializes_new_instruction_weights(tmp_path, monkeypatch):
    config = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=32,
        patch_size=16,
        instruction_dim=32,
    )
    backbone = CLIPVisionModel(config)
    checkpoint = tmp_path / "clip"
    backbone.save_pretrained(checkpoint)
    # Use the real loader, rather than the random-backbone fixture's replacement.
    monkeypatch.delattr(QACLIPEncoder, "from_pretrained")
    original_init = torch.nn.Linear.__init__

    def poison_skipped_linear(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not hf_modeling_utils._init_weights:
            with torch.no_grad():
                self.weight.fill_(float("nan"))

    with patch.object(torch.nn.Linear, "__init__", poison_skipped_linear):
        loaded = QACLIPEncoder.from_pretrained(
            checkpoint,
            local_files_only=True,
            attn_implementation="eager",
        )
    loaded.config.freeze_clip = True
    loaded._apply_freeze()
    loaded.init_qavit_comps()
    assert all(torch.isfinite(parameter).all() for parameter in loaded.parameters())
    torch.testing.assert_close(
        loaded.vision_model.embeddings.patch_embedding.weight,
        backbone.vision_model.embeddings.patch_embedding.weight,
        rtol=0,
        atol=0,
    )
    loaded.eval()
    outputs = loaded(
        pixel_values=torch.randn(2, 3, 32, 32),
        text_emb=torch.randn(2, 3, 32),
        text_mask=torch.ones(2, 3, dtype=torch.long),
        output_attentions=True,
    )
    assert torch.isfinite(outputs.last_hidden_state).all()
    outputs.last_hidden_state.square().mean().backward()
    instruction_weights = [
        parameter
        for name, parameter in loaded.named_parameters()
        if "instruct_dim_reduce" in name
    ]
    assert all(
        parameter.requires_grad and parameter.grad is not None
        for parameter in instruction_weights
    )
    assert all(
        torch.isfinite(parameter.grad).all() for parameter in instruction_weights
    )
    reloaded_checkpoint = tmp_path / "qaclip"
    loaded.save_pretrained(reloaded_checkpoint)
    restored = QACLIPEncoder.from_pretrained(
        reloaded_checkpoint,
        local_files_only=True,
        attn_implementation="eager",
    )
    for name, parameter in loaded.named_parameters():
        torch.testing.assert_close(
            parameter, dict(restored.named_parameters())[name], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "image,qaclip,ocr,twc",
    [
        (image, qaclip, ocr, twc)
        for image, qaclip, ocr, twc in itertools.product([False, True], repeat=4)
        if image or not qaclip
    ],
)
def test_all_ablations_forward_backward_generate(
    make_model, tokenizer, samples, corrector, image, qaclip, ocr, twc
):
    model = make_model(
        ablation_use_image=image,
        ablation_use_qaclip=qaclip,
        ablation_use_ocr=ocr,
        use_twc=twc,
    )
    batch = build_collator(model, tokenizer, corrector, training=True)(samples)
    outputs = model(**batch)
    assert outputs["logits"].shape == (2, 6, 32)
    assert torch.isfinite(outputs["loss"])
    loss = outputs["loss"]
    if twc:
        assert torch.isfinite(outputs["twc_loss"]) and 0 <= outputs["twc_acc"] <= 1
        loss = loss + outputs["twc_loss"]
    else:
        assert "twc_loss" not in outputs and "ocr_rel_input_ids" not in batch
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    expected = (batch["input_ids"].shape[1] + (4 if image else 0) + batch["ocr_input_ids"].shape[1]
                + (batch["ocr_rel_input_ids"].shape[1] if twc else 0))
    assert outputs["attention_mask"].shape == (2, expected)
    assert model.get_input_embeddings().weight.grad is not None
    # Every built parameter that is trainable receives a gradient (nothing dead).
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead, dead
    model.eval()
    inputs = build_collator(model, tokenizer, corrector, training=False)(samples)
    inputs.pop("labels")
    with torch.no_grad():
        direct = model.generate(**inputs)
        encoded, mask, _ = model.encode(**inputs)
        cached = model.generate(encoder_outputs=encoded, attention_mask=mask)
    torch.testing.assert_close(direct, cached)
    assert cached.shape[0] == 2 and cached.shape[1] <= 4


@pytest.mark.parametrize("use_question", [False, True])
def test_image_encoder_only_returns_patches_without_attention_export(
    make_model, use_question
):
    from types import SimpleNamespace

    model = make_model(ablation_use_qaclip=use_question)
    hidden = torch.randn(2, 5, 32)  # CLS + four patches
    with patch.object(
        model.qa_clip,
        "forward",
        return_value=SimpleNamespace(last_hidden_state=hidden, attentions=None),
    ) as forward:
        tokens, mask = model._encode_image(
            torch.randn(2, 3, 32, 32),
            torch.randint(3, 12, (2, 3)),
            torch.ones(2, 3, dtype=torch.long),
        )
    torch.testing.assert_close(tokens, hidden[:, 1:])
    assert mask.shape == (2, 4)
    assert forward.call_args.kwargs["output_attentions"] is False
    question = forward.call_args.kwargs["text_emb"]
    assert (question is not None and question.shape[1] == 3) if use_question else question is None


def test_checkpoint_roundtrip(model, tokenizer, samples, tmp_path):
    model.eval()
    batch = build_collator(model, tokenizer)(samples)
    with torch.no_grad():
        expected = model(**batch)["logits"]
    model.save_pretrained(tmp_path, max_shard_size="50KB")
    tokenizer.save_pretrained(tmp_path)
    model.image_processor.save_pretrained(tmp_path / "image_processor")
    restored, restored_tokenizer = load_model_and_tokenizer(str(tmp_path))
    restored.eval()
    with torch.no_grad():
        actual = restored(**build_collator(restored, restored_tokenizer)(samples))[
            "logits"
        ]
    # Weights are identical (checked below); CPU kernels may differ in the last bits.
    torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-5)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    assert (
        restored.vit5.shared.weight.data_ptr()
        == restored.vit5.lm_head.weight.data_ptr()
    )


def test_legacy_checkpoint_drops_unused_branches_and_preserves_remaining_weights(
    model, tokenizer, samples, tmp_path
):
    model.eval()
    state = model.state_dict()
    legacy_keys = {
        "visual_search.cnn.embeddings.patch_embeddings.weight": torch.randn(4, 3, 4, 4),
        "visual_search.cnn.layernorm.weight": torch.randn(32),
        "image_projector.weight": torch.randn(32, 32),
        "image_projector.bias": torch.randn(32),
        "ocr_projector.weight": torch.randn(32, 32),
        "ocr_projector.bias": torch.randn(32),
    }
    model.save_pretrained(
        tmp_path, safe_serialization=False, state_dict={**state, **legacy_keys}
    )
    config_path = tmp_path / "config.json"
    legacy_config = json.loads(config_path.read_text())
    legacy_config.pop("image_size")
    legacy_config.update(
        vs_target_size=32,
        vs_backbone="unused-convnext",
        ablation_use_vs=True,
        use_visual_search=True,
    )
    config_path.write_text(json.dumps(legacy_config), encoding="utf-8")
    restored, info = OpenViVQAModel.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"]
    assert set(info["unexpected_keys"]) == set(legacy_keys)
    assert restored.config.image_size == 32
    assert not any(
        key.startswith("vs_") or key in ("ablation_use_vs", "use_visual_search")
        for key in restored.config.to_dict()
    )
    assert not hasattr(restored, "visual_search")
    for name, value in state.items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    batch = build_collator(restored, tokenizer)(samples)
    with torch.no_grad():
        torch.testing.assert_close(
            model(**batch)["logits"], restored(**batch)["logits"], rtol=0, atol=0
        )


def test_image_size_overrides_legacy_visual_search_size():
    config = OpenViVQAConfig(image_size=32, vs_target_size=224, ablation_use_vs=False)
    assert config.image_size == 32
    assert "vs_target_size" not in config.to_dict()
    assert "ablation_use_vs" not in config.to_dict()


def test_ocr_norms_use_fresh_weights_and_vit5_config_epsilon():
    backbone = T5ForConditionalGeneration.from_pretrained("offline")
    source = backbone.encoder.final_layer_norm
    backbone.config.layer_norm_epsilon = 2e-5
    source.variance_epsilon = 9e-4
    with torch.no_grad():
        source.weight.copy_(torch.linspace(0.5, 1.5, backbone.config.d_model))
    norms = []
    for use_ocr in (True, False):
        with patch.object(T5ForConditionalGeneration, "from_pretrained", return_value=backbone):
            model = OpenViVQAModel(
                OpenViVQAConfig(image_size=32, ocr_d_det=4, ocr_d_rec=4, ablation_use_ocr=use_ocr)
            )
        if use_ocr:
            norms += [model.ocr_char_layernorm] + [
                getattr(model.semantic_ocr_embedding, name)
                for name in ("layer_norm_bboxes", "layer_norm_det", "layer_norm_rec",
                             "layer_norm_tok", "layer_norm_char")
            ]
        else:
            norms.append(model.ocr_lite_text_ln)
    for norm in norms:
        assert isinstance(norm, T5LayerNorm) and not hasattr(norm, "bias")
        assert norm.variance_epsilon == backbone.config.layer_norm_epsilon
        torch.testing.assert_close(norm.weight, torch.ones_like(norm.weight))
    assert len({norm.weight.data_ptr() for norm in [source, *norms]}) == 8


@pytest.mark.parametrize("image,qaclip,ocr,twc", [(True, False, True, False), (True, True, False, True),
                                                  (False, False, True, True)])
def test_unused_modules_are_not_built(make_model, image, qaclip, ocr, twc):
    model = make_model(ablation_use_image=image, ablation_use_qaclip=qaclip,
                       ablation_use_ocr=ocr, use_twc=twc)
    names = [name for name, _ in model.named_parameters()]
    assert hasattr(model, "qa_clip") == image
    assert any("instruct_dim_reduce" in n for n in names) == qaclip
    assert hasattr(model, "ocr_encoder") == ocr and hasattr(model, "semantic_ocr_embedding") == ocr
    assert hasattr(model, "ocr_lite_text_proj") == (not ocr)
    assert hasattr(model, "twc_logit_scale") == twc


def test_shared_modules_get_the_same_init_across_configurations(make_model):
    full = make_model(ablation_use_qaclip=True, use_twc=True).state_dict()
    plain = make_model(ablation_use_image=False).state_dict()
    shared = [k for k in plain if k in full]
    assert any(k.startswith("ocr_encoder.") for k in shared)
    for key in shared:
        torch.testing.assert_close(plain[key], full[key], rtol=0, atol=0)


def test_trainer_train_evaluate_predict(make_model, tokenizer, samples, corrector, tmp_path):
    model = make_model(use_twc=True)
    dataset = ViT5VQADataset(pd.DataFrame(samples))
    trainer = VQATrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=build_collator(model, tokenizer, corrector, training=True),
        eval_data_collator=build_collator(model, tokenizer, corrector, training=False),
        train_dataset=dataset,
        eval_dataset=dataset,
        args=Seq2SeqTrainingArguments(
            output_dir=str(tmp_path),
            max_steps=1,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=1,
            remove_unused_columns=False,
            predict_with_generate=True,
            generation_max_length=3,
            generation_num_beams=1,
            report_to="none",
            save_strategy="no",
            logging_steps=1,
            disable_tqdm=True,
            dataloader_pin_memory=False,
            use_cpu=True,
        ),
    )
    result = trainer.train()
    assert np.isfinite(result.training_loss)
    logged = [entry for entry in trainer.state.log_history if "twc_loss" in entry]
    assert logged and np.isfinite(logged[0]["twc_loss"]) and np.isfinite(logged[0]["twc_tau"])
    eval_collator = trainer.get_eval_dataloader().collate_fn
    train_collator = trainer.get_train_dataloader().collate_fn
    assert eval_collator.related and train_collator.related
    assert train_collator.twc_labels and not eval_collator.twc_labels
    with patch.object(model, "encode", wraps=model.encode) as encode:
        metrics = trainer.evaluate()
        assert encode.call_count == 2
    assert np.isfinite(metrics["eval_loss"])
    unlabelled = ViT5VQADataset(
        pd.DataFrame([{**sample, "answer": np.nan} for sample in samples])
    )
    predicted = trainer.predict(unlabelled)
    assert predicted.predictions.shape[0] == 2 and predicted.label_ids is None
    assert (tmp_path / "train_metrics.jsonl").is_file()


def test_config_yaml_cli_overrides():
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, _, train_args = parse_args_with_yaml_and_cli(
        parser,
        [
            str(PROJECT_ROOT / "configs" / "finetune.yaml"),
            "--ablation_use_qaclip",
            "False",
            "--smoke_test=True",
            "--num_train_epochs",
            "2",
        ],
    )
    assert not model_args.ablation_use_qaclip and train_args.smoke_test
    assert train_args.num_train_epochs == 2


def test_answer_normalization_metrics():
    f1, em = compute_f1_em([" CÀ   PHÊ ", "sữa"], ["cà phê", "sữa trà"])
    assert em == 0.5 and f1 == pytest.approx((1 + 2 / 3) / 2)


def test_training_entrypoint_save_resume_and_evaluation(
    model, tokenizer, samples, tmp_path, monkeypatch
):
    from training import evaluate, finetune

    frames = {split: pd.DataFrame(samples) for split in ("train", "validation", "test")}
    monkeypatch.setattr(
        finetune,
        "load_dataframes",
        lambda *a: {name: frame.copy() for name, frame in frames.items()},
    )
    monkeypatch.setattr(evaluate, "load_dataframes", lambda *a: frames)
    monkeypatch.setattr(
        finetune,
        "load_model_and_tokenizer",
        lambda checkpoint, overrides=None: (
            load_model_and_tokenizer(checkpoint, overrides) if checkpoint else (model, tokenizer)
        ),
    )
    monkeypatch.setattr(finetune, "hub_target", lambda: (None, None))
    arguments = [
        str(PROJECT_ROOT / "configs" / "finetune.yaml"),
        "--output_dir",
        str(tmp_path),
        "--logging_dir",
        str(tmp_path / "logs"),
        "--smoke_test",
        "True",
        "--smoke_max_steps",
        "1",
        "--per_device_train_batch_size",
        "2",
        "--per_device_eval_batch_size",
        "2",
        "--gradient_accumulation_steps",
        "1",
        "--generation_max_length",
        "3",
        "--generation_num_beams",
        "1",
        "--use_cpu",
        "True",
        "--disable_tqdm",
        "True",
        "--dataloader_pin_memory",
        "False",
        "--ocr_feature_norm",
        "rmsnorm",  # the fixture model; resume re-applies the architecture flags
        "--consformer_constituent",
        "legacy",  # the fixture model (config default)
        "--consformer_residual",
        "False",
        "--twc_two_views",
        "False",
    ]
    trainer = finetune.main(arguments)
    assert trainer.state.global_step == 1
    assert (tmp_path / "model.safetensors").is_file()
    assert (tmp_path / "tokenizer.json").is_file()
    assert (tmp_path / "image_processor" / "preprocessor_config.json").is_file()
    checkpoint = tmp_path / "checkpoint-1"
    assert (checkpoint / "optimizer.pt").is_file()
    resumed = finetune.main(
        arguments
        + ["--smoke_max_steps", "2", "--resume_from_checkpoint", str(checkpoint)]
    )
    assert resumed.state.global_step == 2
    metrics = evaluate.main(
        ["--checkpoint", str(tmp_path), "--output_dir", str(tmp_path / "evaluate")]
    )
    assert "validation_em" in metrics and "validation_em_f1" in metrics
    from training.metrics import java_available

    assert ("validation_cider" in metrics) == java_available()
    assert all(np.isfinite(value) for value in metrics.values())


def test_pipeline_arguments_do_not_modify_process_argv(monkeypatch):
    from run_pipeline import training_arguments

    monkeypatch.setenv("MODEL_NAME_OR_PATH", "checkpoint-10")
    monkeypatch.setenv("MOCK_TEST", "true")
    monkeypatch.setenv("SMOKE_MAX_STEPS", "2")
    original_argv = sys.argv[:]
    arguments = training_arguments()
    assert sys.argv == original_argv
    assert arguments[arguments.index("--model_name_or_path") + 1] == "checkpoint-10"
    assert arguments[arguments.index("--smoke_max_steps") + 1] == "2"
    assert arguments[arguments.index("--smoke_test") + 1] == "True"


def test_notebook_switches_reach_the_training_arguments(monkeypatch):
    from run_pipeline import training_arguments

    env = {"ABLATION_USE_QACLIP": "true", "ABLATION_USE_OCR": "false", "USE_TWC": "true",
           "TWC_ADV_PROBABILITY": "0.6", "TWC_TEMPERATURE": "0.1",
           "PER_DEVICE_TRAIN_BATCH_SIZE": "4", "GRADIENT_ACCUMULATION_STEPS": "2",
           # Switches of older notebooks are not read any more.
           "ABLATION_USE_OCR_AUG": "true", "QAVIT_MODE": "no_question", "CLIP_LATE_ADAPTER": "true",
           "TWC_FEATURE": "lexical", "OCR_AUG_MODE": "lattice"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    arguments = training_arguments()
    value = lambda flag: arguments[arguments.index(flag) + 1]
    assert value("--ablation_use_qaclip") == "true" and value("--ablation_use_ocr") == "false"
    assert value("--use_twc") == "true" and value("--twc_adv_probability") == "0.6"
    assert value("--twc_temperature_init") == "0.1"
    assert value("--per_device_train_batch_size") == "4" and value("--gradient_accumulation_steps") == "2"
    for flag in ("--ablation_use_ocr_aug", "--qavit_mode", "--clip_late_adapter", "--twc_feature",
                 "--ocr_aug_mode"):
        assert flag not in arguments
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, _, train_args = parse_args_with_yaml_and_cli(parser, arguments)
    assert model_args.ablation_use_qaclip and not model_args.ablation_use_ocr and model_args.use_twc
    assert (train_args.per_device_train_batch_size, train_args.gradient_accumulation_steps) == (4, 2)


def test_no_image_switch_reaches_the_training_arguments(monkeypatch):
    from run_pipeline import training_arguments

    monkeypatch.setenv("ABLATION_USE_IMAGE", "false")
    arguments = training_arguments()
    assert arguments[arguments.index("--ablation_use_image") + 1] == "false"
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, _, _ = parse_args_with_yaml_and_cli(parser, arguments)
    assert model_args.ablation_use_image is False
    monkeypatch.delenv("ABLATION_USE_IMAGE")
    assert "--ablation_use_image" not in training_arguments()


def _reference_twc(logits, o2r_blocks, r2o_blocks):
    """TWA loss_accuracy: create_batch_labels (block-diagonal, cross-sample 0, PAD rows/columns -1)
    + mean sigmoid BCE in both directions over the cells != -1."""

    def create_batch_labels(batch_labels):
        result = torch.block_diag(*batch_labels)
        ignore = torch.diagonal(result) == -1
        result[ignore, :] = -1.0
        result[:, ignore] = -1.0
        return result

    o2r_l, r2o_l = create_batch_labels(o2r_blocks), create_batch_labels(r2o_blocks)
    mask = o2r_l != -1
    loss_i = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], o2r_l[mask])
    loss_t = torch.nn.functional.binary_cross_entropy_with_logits(logits.t()[mask], r2o_l[mask])
    return (loss_i + loss_t) / 2


@pytest.mark.parametrize("consformer", [True, False])
def test_twc_matches_twa_on_the_encoder_output(make_model, tokenizer, samples, corrector, consformer):
    # As TWA: [original OCR | related OCR] in the encoder input, split again after the encoder.
    model = make_model(use_twc=True, ablation_use_ocr=consformer)
    pair = [samples[0], {**samples[0], "question": "hiệu gì"}]  # same image twice: still negatives
    batch = build_collator(model, tokenizer, corrector, training=True)(pair)
    captured = {}
    original_twc = model._twc

    def spy(tokens, word_map, token_mask, o2r, r2o):
        captured.update(tokens=tokens, word_map=word_map, token_mask=token_mask)
        return original_twc(tokens, word_map, token_mask, o2r, r2o)

    model._twc = spy
    outputs = model(**batch)
    encoded = outputs["encoder_outputs"].last_hidden_state
    start = batch["input_ids"].shape[1] + 4
    lo, lr = batch["ocr_input_ids"].shape[1], batch["ocr_rel_input_ids"].shape[1]
    assert encoded.shape[1] == start + lo + lr
    torch.testing.assert_close(captured["tokens"], encoded[:, start: start + lo + lr])
    words = batch["twc_o2r"].shape[1]
    word_map, token_mask = captured["word_map"], captured["token_mask"]
    assert torch.equal(word_map[:, :lo], batch["ocr_to_word_map"])
    rel_map = batch["ocr_rel_to_word_map"]
    assert torch.equal(word_map[:, lo:], torch.where(rel_map >= 0, rel_map + words, rel_map))
    tokens = captured["tokens"]
    feats = torch.zeros(2, 2 * words, 32)
    counts = torch.zeros(2, 2 * words)
    for b in range(2):
        for t in range(word_map.shape[1]):
            if word_map[b, t] >= 0 and token_mask[b, t]:
                feats[b, word_map[b, t]] += tokens[b, t]
                counts[b, word_map[b, t]] += 1
    feats = feats / counts.clamp_min(1e-9).unsqueeze(-1)
    norm = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    orig, rel = norm(feats[:, :words]).reshape(-1, 32), norm(feats[:, words:]).reshape(-1, 32)
    logits = model.twc_logit_scale.exp() * orig @ rel.t()  # no clamp, as TWA
    reference = _reference_twc(logits, batch["twc_o2r"], batch["twc_r2o"])
    torch.testing.assert_close(outputs["twc_loss"], reference, rtol=1e-5, atol=1e-6)
    assert 0 <= float(outputs["twc_acc"]) <= 1


def test_consformer_encodes_each_copy_separately(make_model, tokenizer, samples, corrector):
    model = make_model(use_twc=True)
    batch = build_collator(model, tokenizer, corrector, training=True)(samples)
    with patch.object(model.ocr_encoder, "forward", wraps=model.ocr_encoder.forward) as consformer:
        model(**batch)
    calls = [c.args[0] for c in consformer.call_args_list]
    assert len(calls) == 2  # one pass per copy, never one concatenated sequence
    assert torch.equal(calls[0], batch["ocr_input_ids"]) and torch.equal(calls[1], batch["ocr_rel_input_ids"])
    # The related copy's features do not depend on the original copy (separate passes).
    rel_args = (batch["ocr_info"], batch["ocr_rel_input_ids"], batch["ocr_rel_attention_mask"],
                batch["ocr_rel_to_word_map"], batch["ocr_rel_char_ids"], batch["ocr_rel_char_mask"])
    model.eval()
    captured = {}
    encoder_forward = model.vit5.encoder.forward

    def record(*args, **kwargs):
        captured["embeds"] = kwargs["inputs_embeds"]
        return encoder_forward(*args, **kwargs)

    with torch.no_grad(), patch.object(model.vit5.encoder, "forward", side_effect=record):
        alone = model._encode_ocr(*rel_args)
        model.encode(**{k: v for k, v in batch.items() if k not in ("labels", "twc_o2r", "twc_r2o")})
    start = batch["input_ids"].shape[1] + 4 + batch["ocr_input_ids"].shape[1]
    torch.testing.assert_close(captured["embeds"][:, start:], alone)


def test_related_copy_is_twa_and_identical_at_train_and_test(make_model, tokenizer, samples, corrector):
    import random

    model = make_model(use_twc=True, twc_adv_probability=0.6)
    train = build_collator(model, tokenizer, corrector, training=True)
    test = build_collator(model, tokenizer, corrector, training=False)
    a, b = train(samples), test(samples)
    for key in ("ocr_input_ids", "ocr_rel_input_ids", "ocr_rel_to_word_map", "ocr_rel_char_ids"):
        torch.testing.assert_close(a[key], b[key])
    assert "twc_o2r" in a and "twc_o2r" not in b
    texts = a["ocr_info"][0]["texts"]
    related, o2r, _ = corrector.augment(texts, 0.6, random.Random(TWA_SEED))  # TWA: Random(13) per sample
    expected = test._encode_ocr_text(related, a["ocr_char_ids"].shape[1])
    assert a["ocr_rel_input_ids"][0][: len(expected[0])].tolist() == expected[0]
    torch.testing.assert_close(a["twc_o2r"][0][: len(texts), : len(texts)], torch.tensor(o2r))
    words = a["twc_o2r"].shape[1]
    real = len(texts)
    assert a["ocr_rel_char_ids"].shape[1] == words and a["ocr_info"][0]["boxes"].shape[0] == words
    assert set(a["ocr_rel_to_word_map"][0][a["ocr_rel_to_word_map"][0] >= 0].tolist()) == set(range(real))
    assert (a["twc_o2r"][0][real:, :] == -1).all() and (a["twc_o2r"][0][:, real:] == -1).all()
    assert set(a["twc_o2r"][0][:real, :real].diagonal().tolist()) <= {1.0, 0.9}


def test_corrector_follows_twa_find_related_ocr_adr():
    import random

    corrector = OCRCorrector(train_frame=pd.DataFrame({"question": ["cà phê sữa"], "answer": ["trà"]}))
    words = ["cà", "phê", "cà", "123", "phẽ", "x"]
    related, o2r, r2o = corrector.augment(words, 0.0, random.Random(0))
    assert related == words and [o2r[i][i] for i in range(6)] == [1.0] * 6
    assert o2r[0][2] == o2r[2][0] == 1.0 and o2r[0][1] == 0.0
    related, o2r, r2o = corrector.augment(words, 1.0, random.Random(0))
    assert related[0] != "cà" and o2r[0][0] == 0.9  # in-lexicon word → one character edit
    assert related[4] == "phê" and o2r[4][4] == 0.9  # other word → nearest lexicon word
    assert related[3] == "123" and o2r[3][3] == 1.0  # no lexicon candidate → unchanged, 1.0
    assert related[5] == "x" and o2r[5][5] == 1.0    # single character: never changed (TWA len > 1)
    assert o2r[0][2] == o2r[2][2] and o2r[2][0] == o2r[0][0]  # same text inherits
    for word in ("ab", "abc", "abcd", "abcdef"):  # create_adv_word_adr: insert (< 4) / delete or replace
        for seed in range(20):
            noisy = corrector._char_noise(word, random.Random(seed))
            assert len(noisy) == len(word) + 1 if len(word) < 4 else len(noisy) in (len(word) - 1, len(word))


def test_legacy_configs_are_refused():
    for legacy in ({"clip_late_adapter": True}, {"ablation_use_ocr_aug": True},
                   {"ablation_use_ocr_aug": False, "use_twc": True, "twc_objective": "answer"}):
        with pytest.raises(ValueError, match="older code"):
            OpenViVQAConfig(**legacy)
    config = OpenViVQAConfig(ablation_use_ocr_aug=False, clip_late_adapter=False, twc_loss="bce")
    assert not any(k in config.to_dict() for k in ("ablation_use_ocr_aug", "clip_late_adapter", "twc_loss"))


def test_loading_a_checkpoint_keeps_clip_frozen(make_model, tokenizer, tmp_path):
    model = make_model(ablation_use_qaclip=True)
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    restored, _ = load_model_and_tokenizer(str(tmp_path))
    trainable = lambda m: {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable(restored) == trainable(model)
    assert not any(p.requires_grad for n, p in restored.qa_clip.named_parameters()
                   if "instruct" not in n and "instruction" not in n)


def test_twc_checkpoint_roundtrip_and_generate(make_model, tokenizer, samples, corrector, tmp_path):
    model = make_model(use_twc=True, twc_temperature_init=0.1).eval()
    batch = build_collator(model, tokenizer, corrector, training=False)(samples)
    batch.pop("labels")
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    restored, _ = load_model_and_tokenizer(str(tmp_path))
    restored.eval()
    assert restored.config.use_twc and hasattr(restored, "twc_logit_scale")
    with torch.no_grad():
        torch.testing.assert_close(model.generate(**batch), restored.generate(**batch))


def test_qavit_off_has_no_adapter_and_on_learns_it(make_model, tokenizer, samples):
    plain = make_model(ablation_use_qaclip=False)
    assert not any("instruct" in n for n, _ in plain.named_parameters())
    assert not any(p.requires_grad for p in plain.qa_clip.parameters())
    qavit = make_model(ablation_use_qaclip=True)
    gates = [p for n, p in qavit.named_parameters() if n.endswith("instruction_proj_gate")]
    assert gates and all(g.requires_grad for g in gates)
    batch = build_collator(qavit, tokenizer)(samples)
    qavit(**batch)["loss"].backward()
    assert any(g.grad is not None and g.grad.abs().sum() > 0 for g in gates)


def test_ocr_feature_norm_switch(make_model):
    layer = make_model(ocr_feature_norm="layernorm").semantic_ocr_embedding
    rms = make_model().semantic_ocr_embedding  # configs without the field = rmsnorm (refactor checkpoints)
    assert isinstance(layer.layer_norm_det, torch.nn.LayerNorm) and layer.layer_norm_det.bias is not None
    assert isinstance(rms.layer_norm_det, T5LayerNorm)
    with pytest.raises(ValueError):
        OpenViVQAConfig(ocr_feature_norm="batchnorm")


def test_yaml_recipe(make_model, tokenizer, samples, corrector):
    import yaml
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "finetune.yaml", encoding="utf-8"))
    model_keys = {"ablation_use_image", "ablation_use_qaclip", "ablation_use_ocr", "ocr_feature_norm",
                  "use_twc", "twc_weight", "twc_adv_probability", "twc_temperature_init"}
    assert model_keys <= set(cfg)
    assert not set(cfg) & {"ablation_use_ocr_aug", "qavit_mode", "clip_late_adapter", "ocr_aug_mode",
                           "twc_loss", "twc_feature", "twc_objective", "twc_queue_size", "twc_view"}
    assert (cfg["twc_adv_probability"], cfg["twc_temperature_init"], cfg["ocr_feature_norm"]) == (0.6, 0.1, "layernorm")
    assert (cfg["per_device_train_batch_size"], cfg["gradient_accumulation_steps"], cfg["label_smoothing_factor"]) == (8, 1, 0.1)
    model = make_model(**{**{k: cfg[k] for k in model_keys}, "use_twc": True})
    outputs = model(**build_collator(model, tokenizer, corrector, training=True)(samples))
    assert torch.isfinite(outputs["loss"]) and torch.isfinite(outputs["twc_loss"])


def test_temperature_init_and_lr_groups(make_model, tokenizer, samples, corrector, tmp_path):
    import math
    model = make_model(use_twc=True, twc_temperature_init=0.4, twc_adv_probability=0.7, ablation_use_qaclip=True)
    assert math.isclose(float(model.twc_logit_scale.exp()), 2.5, rel_tol=1e-5)
    args = CustomTrainingArguments(output_dir=str(tmp_path), learning_rate=3e-5, weight_decay=0.1,
                                   new_module_learning_rate=1e-4, scalar_learning_rate=1e-3,
                                   max_steps=1, per_device_train_batch_size=2, logging_steps=1,
                                   remove_unused_columns=False, report_to="none", save_strategy="no",
                                   use_cpu=True, dataloader_pin_memory=False, disable_tqdm=True)
    dataset = ViT5VQADataset(pd.DataFrame(samples))
    trainer = VQATrainer(model=model, args=args, tokenizer=tokenizer, train_dataset=dataset,
                         data_collator=build_collator(model, tokenizer, corrector, training=True))
    optimizer = trainer.create_optimizer()
    by_id = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    named = dict(model.named_parameters())
    assert by_id[id(named["twc_logit_scale"])]["lr"] == 1e-3
    assert by_id[id(named["twc_logit_scale"])]["weight_decay"] == 0.0
    gate = next(n for n in named if n.endswith("instruction_proj_gate"))
    assert by_id[id(named[gate])]["lr"] == 1e-3
    consformer = next(n for n in named if n.startswith("ocr_encoder.") and n.endswith("weight"))
    assert by_id[id(named[consformer])]["lr"] == 1e-4
    t5 = "vit5.shared.weight"
    assert by_id[id(named[t5])]["lr"] == 3e-5 and by_id[id(named[t5])]["weight_decay"] == 0.1
    assert sum(len(g["params"]) for g in optimizer.param_groups) == sum(p.requires_grad for p in model.parameters())
    trainer.train()
    taus = [e["twc_tau"] for e in trainer.state.log_history if "twc_tau" in e]
    assert taus and 0.3 < taus[0] < 0.5
    batch = build_collator(model, tokenizer, corrector, training=True)
    assert batch.cfg.twc_adv_probability == 0.7


def test_unset_group_rates_give_stock_optimizer(make_model, tokenizer, samples, corrector, tmp_path):
    # Both rates unset → same groups as the stock Trainer: one LR, HF weight-decay rule (gates decayed).
    model = make_model(ablation_use_qaclip=True, ocr_feature_norm="layernorm")
    args = CustomTrainingArguments(output_dir=str(tmp_path), learning_rate=3e-5, weight_decay=0.1,
                                   report_to="none", use_cpu=True, remove_unused_columns=False)
    trainer = VQATrainer(model=model, args=args, tokenizer=tokenizer,
                         train_dataset=ViT5VQADataset(pd.DataFrame(samples)),
                         data_collator=build_collator(model, tokenizer, corrector, training=True))
    optimizer = trainer.create_optimizer()
    assert {g["lr"] for g in optimizer.param_groups} == {3e-5}
    named = dict(model.named_parameters())
    gate = next(n for n in named if n.endswith("instruction_proj_gate"))
    by_id = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    assert by_id[id(named[gate])]["weight_decay"] == 0.1



@pytest.mark.parametrize("consformer,twc", [(False, False), (True, False), (False, True), (True, True)])
def test_full_ocr_features_in_every_ablation(make_model, tokenizer, samples, corrector, consformer, twc):
    """baseline = image + question + OCR text + box/det/rec/char; Consformer adds the ConsFormer
    encoder; TWC adds the related OCR copy (sharing box/det/rec with its original word)."""
    model = make_model(ablation_use_ocr=consformer, use_twc=twc, ocr_full_features=True).eval()
    assert hasattr(model, "ocr_encoder") == consformer
    assert hasattr(model, "semantic_ocr_embedding") and hasattr(model, "char_embedding")
    assert not hasattr(model, "ocr_lite_text_proj")
    batch = build_collator(model, tokenizer, corrector, training=False)(samples)
    seen = {}
    forward = model.vit5.encoder.forward

    def record(*args, **kwargs):
        seen["x"] = kwargs["inputs_embeds"].detach().clone()
        return forward(*args, **kwargs)

    def encode(b):
        with torch.no_grad(), patch.object(model.vit5.encoder, "forward", side_effect=record):
            model.encode(**{k: v for k, v in b.items() if k != "labels"})
        return seen["x"]

    base = encode(batch)

    def moves(mutate):
        b = copy.deepcopy(batch)
        mutate(b)
        return not torch.allclose(encode(b), base)

    def shift(key, value):
        def mutate(b):
            for item in b["ocr_info"]:
                item[key] = item[key] + value
        return mutate

    def chars(b):
        b["ocr_char_ids"] = torch.where(b["ocr_char_ids"] > 0, torch.full_like(b["ocr_char_ids"], 7), b["ocr_char_ids"])

    def text(b):
        b["ocr_input_ids"] = torch.where(b["ocr_attention_mask"].bool(), torch.full_like(b["ocr_input_ids"], 11),
                                         b["ocr_input_ids"])

    for mutate in (shift("boxes", 0.3), shift("det_features", 3.0), shift("rec_features", 3.0), chars, text):
        assert moves(mutate)
    assert ("ocr_rel_input_ids" in batch) == twc
    model.train()
    outputs = model(**build_collator(model, tokenizer, corrector, training=True)(samples))
    loss = outputs["loss"] + (outputs["twc_loss"] if twc else 0)
    loss.backward()
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead, dead


def test_consformer_on_is_unchanged_by_full_ocr_features(make_model):
    on = make_model(ablation_use_ocr=True, ocr_full_features=True).state_dict()
    before = make_model(ablation_use_ocr=True).state_dict()  # configs without the field
    assert on.keys() == before.keys()
    for key in on:
        torch.testing.assert_close(on[key], before[key], rtol=0, atol=0)


def test_configs_before_full_ocr_features_keep_text_only_baseline(make_model):
    old = make_model(ablation_use_ocr=False)
    assert old.config.ocr_full_features is False
    assert hasattr(old, "ocr_lite_text_proj") and not hasattr(old, "semantic_ocr_embedding")
    import yaml
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "finetune.yaml", encoding="utf-8"))
    assert cfg["ocr_full_features"] is True



def test_related_copy_is_augmented_at_train_and_corrected_at_eval(make_model, tokenizer, samples):
    import random
    corrector = OCRCorrector(train_frame=pd.DataFrame({"question": ["sữa cà phê"], "answer": ["sữa"]}))
    model = make_model(use_twc=True, twc_adv_probability=1.0, twc_eval_related="correct")
    texts = ["cà", "phe", "sữa", "123"]  # "phe" can be corrected, "sữa"/"cà" are lexicon words
    assert corrector.correct(texts) == ["cà", "phê", "sữa", "123"]
    train = build_collator(model, tokenizer, corrector, training=True)
    test = build_collator(model, tokenizer, corrector, training=False)
    assert (train.related_mode, test.related_mode) == ("augment", "correct")
    item = {"texts": texts, "placeholder": False}
    assert test._related(item) == (["cà", "phê", "sữa", "123"], None, None)  # 100% correction, no noise
    assert train._related(item)[0] == corrector.augment(texts, 1.0, random.Random(TWA_SEED))[0]
    batch = test(samples)
    assert "ocr_rel_input_ids" in batch and "twc_o2r" not in batch
    for words in batch.get("ocr_words", []) or []:
        assert words["rel"] == corrector.correct(words["orig"])
    test.return_ocr_words = True
    words = test(samples)["ocr_words"][0]
    assert words["rel"] == corrector.correct(words["orig"])
    model.eval()
    with torch.no_grad():
        model.generate(**{k: v for k, v in test(samples).items() if k not in ("labels", "ocr_words")})
    with pytest.raises(ValueError):
        ViT5VQADataCollator_ = type(test)
        ViT5VQADataCollator_(tokenizer, None, None, model.config, corrector=corrector, related=True,
                             twc_labels=True, related_mode="correct")


def test_predict_without_the_related_copy(make_model, tokenizer, samples):
    corrector = OCRCorrector(train_frame=pd.DataFrame({"question": ["sữa cà phê"], "answer": ["sữa"]}))
    model = make_model(use_twc=True, twc_eval_related="none").eval()
    train = build_collator(model, tokenizer, corrector, training=True)
    test = build_collator(model, tokenizer, corrector, training=False)
    assert train.related and train.related_mode == "augment" and train.twc_labels
    assert not test.related
    batch = {k: v for k, v in test(samples).items() if k != "labels"}
    assert "ocr_rel_input_ids" not in batch
    with torch.no_grad():
        encoded, mask, _ = model.encode(**batch)
        model.generate(**batch)
    assert encoded.last_hidden_state.shape[1] == mask.shape[1]
    model.train()
    with pytest.raises(ValueError):
        model.encode(**batch)


def test_configs_before_eval_related_keep_the_training_procedure():
    assert OpenViVQAConfig(use_twc=True).twc_eval_related == "augment"
    import yaml
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "finetune.yaml", encoding="utf-8"))
    assert cfg["twc_eval_related"] == "none" and cfg["twc_two_views"] is True



def _tree_transformer_prior(neighbor):
    """Reference: ViConsFormer / Tree Transformer GroupAttention, two triangular matmuls."""
    n = neighbor.shape[-1]
    a = torch.diag(torch.ones(n - 1), 1).bool()
    b = torch.eye(n).bool()
    tri = torch.triu(torch.ones(n, n, dtype=neighbor.dtype))
    t = torch.log(neighbor + 1e-9).masked_fill(~a, 0).matmul(tri)
    g = tri.matmul(t).exp().masked_fill(~(tri.bool() & ~b), 0)
    return g + g.transpose(-2, -1) + neighbor.masked_fill(~b, 1e-4)


def test_constituent_prior_is_the_tree_transformer_prior():
    from models.modules.ocr_consformer import constituent_prior
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(2, 3, 9, 9, dtype=torch.double), -1)
    neighbor = 0.3 + 0.7 * torch.sqrt(p * p.transpose(-2, -1) + 1e-4)
    prior = constituent_prior(neighbor)
    torch.testing.assert_close(prior, _tree_transformer_prior(neighbor))
    links = neighbor.diagonal(offset=1, dim1=-2, dim2=-1)
    torch.testing.assert_close(prior[..., 1, 4], links[..., 1] * links[..., 2] * links[..., 3] + 1e-4)


def test_tree_consformer_attends_and_legacy_is_kept():
    from models.modules.ocr_consformer import GroupAttention, OCREncoder, build_neighbor_mask
    torch.manual_seed(0)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]])
    x = torch.randn(1, 8, 16)
    tree, legacy = GroupAttention(2, 16, "tree"), GroupAttention(2, 16, "legacy")
    legacy.load_state_dict(tree.state_dict())
    with torch.no_grad():
        c_tree, n_tree = tree(x, build_neighbor_mask(mask), 0.0)
        c_legacy, n_legacy = legacy(x, build_neighbor_mask(mask), 0.0)
    torch.testing.assert_close(n_tree, n_legacy)
    off = ~torch.eye(8, dtype=torch.bool)
    assert c_legacy[..., off].max() < 0.02  # the old prior: gated self-attention ~ off
    assert c_tree[..., :6, :6][..., off[:6, :6]].min() > 1e-3 and c_tree[..., 0, 1].min() > 0.05
    torch.testing.assert_close(c_tree, _tree_transformer_prior(n_tree.double()).float())
    encoder = OCREncoder(2, 16, 8, 32)
    encoder.set_word_embed_proxy(lambda ids: torch.nn.functional.embedding(ids, torch.randn(20, 16)))
    ids = torch.randint(1, 20, (2, 8))
    out, breaks = encoder(ids, torch.ones(2, 8, dtype=torch.long))
    out.sum().backward()
    assert torch.isfinite(out).all() and breaks.shape == (2, 3, 2, 8, 8)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())
    assert hasattr(encoder.layers[0].self_attn, "fc_o")
    assert not hasattr(OCREncoder(2, 16, 8, 32, constituent="legacy").layers[0].self_attn, "fc_o")


def test_consformer_constituent_defaults(make_model):
    assert OpenViVQAConfig().consformer_constituent == "legacy"  # older checkpoints load as trained
    assert ModelArguments().consformer_constituent == "tree"
    import yaml
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "finetune.yaml", encoding="utf-8"))
    assert cfg["consformer_constituent"] == "tree"
    old = make_model(ablation_use_ocr=True).state_dict()
    assert not any(".fc_o." in key and "ocr_encoder" in key for key in old)
    new = make_model(ablation_use_ocr=True, consformer_constituent="tree")
    assert any(".fc_o." in key and "ocr_encoder" in key for key in new.state_dict())
    assert new.ocr_encoder.layers[0].group_attn.constituent == "tree"



def test_residual_consformer_adds_to_the_token_embeddings(make_model):
    from models.modules.ocr_consformer import OCREncoder
    torch.manual_seed(0)
    table = torch.randn(20, 16)
    plain = OCREncoder(2, 16, 8, 32)
    residual = OCREncoder(2, 16, 8, 32, residual=True)
    residual.load_state_dict(plain.state_dict())  # no extra parameters
    for encoder in (plain, residual):
        encoder.set_word_embed_proxy(lambda ids: torch.nn.functional.embedding(ids, table))
    ids = torch.randint(1, 20, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.long)
    plain.eval(), residual.eval()  # no dropout: both passes see the same sublayers
    with torch.no_grad():
        torch.testing.assert_close(residual(ids, mask)[0], table[ids] + plain(ids, mask)[0])
    residual.train()
    out, _ = residual(ids, mask)
    out.pow(2).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in residual.parameters())
    assert OpenViVQAConfig().consformer_residual is False  # older checkpoints load as trained
    assert ModelArguments().consformer_residual is True
    import yaml
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "finetune.yaml", encoding="utf-8"))
    assert cfg["consformer_residual"] is True
    model = make_model(ablation_use_ocr=True, consformer_constituent="tree", consformer_residual=True)
    assert model.ocr_encoder.residual
    assert model.state_dict().keys() == make_model(ablation_use_ocr=True, consformer_constituent="tree").state_dict().keys()


def test_two_views_train_on_both_copies_and_evaluate_on_the_original(make_model, tokenizer, samples):
    corrector = OCRCorrector(train_frame=pd.DataFrame({"question": ["sữa cà phê"], "answer": ["sữa"]}))
    model = make_model(use_twc=True, twc_two_views=True, twc_adv_probability=1.0, twc_eval_related="correct")
    assert model.config.twc_eval_related == "none"
    train = build_collator(model, tokenizer, corrector, training=True)
    test = build_collator(model, tokenizer, corrector, training=False)
    assert train.related and train.fresh_noise and train.twc_labels and not test.related
    outputs = model(**train(samples))
    assert outputs["view_logits"].shape == outputs["logits"].shape
    (outputs["loss"] + outputs["view_loss"] + outputs["twc_loss"]).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.ocr_encoder.parameters())
    model.eval()
    batch = {k: v for k, v in test(samples).items() if k != "labels"}
    with torch.no_grad():
        encoded, mask, offset = model.encode(**batch)
        assert mask.shape[1] == offset + batch["ocr_input_ids"].shape[1]
        assert "view_loss" not in model(**test(samples))
        model.generate(**batch)
    assert OpenViVQAConfig().twc_two_views is False  # older checkpoints predict as trained
    assert ModelArguments().twc_two_views is True


def test_two_views_without_twc_has_nothing_of_twc(make_model, tokenizer, samples, corrector, tmp_path, monkeypatch):
    from run_pipeline import training_arguments
    full = make_model(use_twc=True, twc_two_views=True)
    model = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False)
    # Only the temperature differs, and the other weights start the same as in the Full run.
    assert not hasattr(model, "twc_logit_scale")
    assert set(full.state_dict()) - set(model.state_dict()) == {"twc_logit_scale"}
    assert all(torch.equal(value, full.state_dict()[key]) for key, value in model.state_dict().items())
    collator = build_collator(model, tokenizer, corrector, training=True)
    assert collator.related and collator.fresh_noise and not collator.twc_labels
    batch = collator(samples)
    assert "ocr_rel_input_ids" in batch and "twc_o2r" not in batch and "twc_r2o" not in batch
    args = CustomTrainingArguments(output_dir=str(tmp_path), max_steps=1, per_device_train_batch_size=2,
                                   logging_steps=1, remove_unused_columns=False, report_to="none",
                                   save_strategy="no", use_cpu=True, dataloader_pin_memory=False, disable_tqdm=True)
    trainer = VQATrainer(model=model, args=args, tokenizer=tokenizer, train_dataset=ViT5VQADataset(pd.DataFrame(samples)),
                         data_collator=collator)
    assert not any("twc" in name for name, _ in model.named_parameters())
    model.eval()
    with torch.no_grad():
        outputs = model(**batch)
        assert "twc_loss" not in outputs and "twc_acc" not in outputs and "view_logits" in outputs
        expected = 0.5 * (outputs["loss"] + outputs["view_loss"])  # the loss is the answer loss of the two passes
        torch.testing.assert_close(trainer.compute_loss(model, batch), expected)
    model.train()
    trainer.compute_loss(model, batch).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.ocr_encoder.parameters())
    assert set(trainer._twc_sum) == {"view_loss"}  # the second pass is still logged
    model.eval()
    test = build_collator(model, tokenizer, corrector, training=False)
    assert not test.related
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    restored, _ = load_model_and_tokenizer(str(tmp_path))
    assert restored.config.twc_contrastive is False and not hasattr(restored, "twc_logit_scale")
    with torch.no_grad():
        model.generate(**{k: v for k, v in test(samples).items() if k != "labels"})
    assert OpenViVQAConfig().twc_contrastive is True and ModelArguments().twc_contrastive is True
    monkeypatch.setenv("TWC_CONTRASTIVE", "false")
    arguments = training_arguments()
    assert arguments[arguments.index("--twc_contrastive") + 1] == "false"


def test_consformer_gate_starts_as_the_run_without_consformer(make_model, tokenizer, samples):
    from training.trainer import SCALARS
    base = make_model(ablation_use_ocr=False, ocr_full_features=True).eval()
    gated = make_model(ablation_use_ocr=True, ocr_full_features=True, consformer_constituent="tree",
                       consformer_residual=True, consformer_gate=True).eval()
    ungated = make_model(ablation_use_ocr=True, ocr_full_features=True, consformer_constituent="tree",
                         consformer_residual=True)
    # Same architecture as the residual ConsFormer, plus the gate; every other weight starts as without Consformer.
    assert set(gated.state_dict()) - set(ungated.state_dict()) == {"ocr_encoder.consformer_gate"}
    assert {k for k in set(gated.state_dict()) - set(base.state_dict())} == {
        k for k in gated.state_dict() if k.startswith("ocr_encoder.")}
    assert all(torch.equal(v, gated.state_dict()[k]) for k, v in base.state_dict().items())
    assert torch.count_nonzero(gated.ocr_encoder.consformer_gate) == 0
    assert "consformer_gate" in SCALARS  # scalar LR group, no weight decay pulling it back to 0
    batch = build_collator(gated, tokenizer)(samples)
    with torch.no_grad():
        torch.testing.assert_close(gated(**batch)["logits"], base(**batch)["logits"])
    gated.train()
    gated(**batch)["loss"].backward()
    assert gated.ocr_encoder.consformer_gate.grad.abs().sum() > 0  # the gate opens at the first update
    assert all(p.grad is None or p.grad.abs().sum() == 0
               for n, p in gated.ocr_encoder.named_parameters() if n != "consformer_gate")
    with pytest.raises(ValueError):
        make_model(ablation_use_ocr=True, consformer_constituent="tree", consformer_residual=False,
                   consformer_gate=True)


def test_consformer_tree_transformer_one_tree_per_layer_with_positions(make_model, tokenizer, samples):
    from models.modules.ocr_consformer import OCREncoder, sinusoid_positions
    table = sinusoid_positions(3, 8, torch.device("cpu"), torch.float32)
    torch.testing.assert_close(table[0], torch.tensor([0.0, 1.0] * 4))
    encoder = OCREncoder(4, 32, 8, 64, word_embed=torch.nn.Embedding(20, 32), constituent="tree",
                         tree_transformer=True).eval()
    attention = encoder.layers[0].group_attn
    assert attention.h == 1 and attention.linear_key.in_features == 32 and attention.scale == 32.0
    ids, mask = torch.tensor([[3, 4, 5, 6]]), torch.ones(1, 4, dtype=torch.long)
    with torch.no_grad():
        out, breaks = encoder(ids, mask)
        assert breaks.shape == (1, 3, 1, 4, 4)  # [batch, layer, one tree, L, L]
        # The positions enter the ConsFormer input only: equal to running without them on embedding + table.
        encoder.positions = False
        manual, _ = encoder(ids, mask, embeddings=encoder._legacy_embed(ids) + sinusoid_positions(4, 32, ids.device, out.dtype))
        torch.testing.assert_close(out, manual)
    model = make_model(ablation_use_ocr=True, consformer_constituent="tree", consformer_tree_transformer=True)
    outputs = model(**build_collator(model, tokenizer)(samples))
    assert torch.isfinite(outputs["loss"])


def test_twc_siglip_text_labels_and_text_only(make_model, tokenizer, samples, monkeypatch):
    import math
    from run_pipeline import training_arguments
    corrector = OCRCorrector(train_frame=pd.DataFrame({"question": ["sữa cà phê"], "answer": ["sữa"]}))
    flags = dict(use_twc=True, twc_two_views=True, ocr_full_features=True, ablation_use_ocr=False,
                 twc_adv_probability=1.0, twc_temperature_init=0.1, twc_siglip=True, twc_text_labels=True,
                 twc_text_only=True)
    model = make_model(**flags)
    assert math.isclose(float(model.twc_bias), -10.0) and math.isclose(float(model.twc_logit_scale.exp()), 10.0, rel_tol=1e-5)
    batch = build_collator(model, tokenizer, corrector, training=True)(samples)
    orig, rel = batch["twc_orig_text"], batch["twc_rel_text"]
    assert orig.shape == batch["twc_o2r"].shape[:2] and ((orig >= 0) == (batch["ocr_word_mask"] > 0)).all()
    assert torch.equal(orig[0], orig[1])  # the same strings get the same id across the batch
    assert ((orig != rel) & (orig >= 0)).any()  # "sữa" is in the lexicon → character noise
    captured = {}
    original_twc = model._twc

    def spy(tokens, word_map, token_mask, o2r, r2o, **texts):
        captured.update(tokens=tokens, word_map=word_map, token_mask=token_mask, o2r=o2r, r2o=r2o, **texts)
        return original_twc(tokens, word_map, token_mask, o2r, r2o, **texts)

    model._twc = spy
    outputs = model(**batch)
    words = batch["twc_o2r"].shape[1]
    features = model._pool_words(captured["tokens"], captured["word_map"], captured["token_mask"], 2 * words)
    o, r = features[:, :words].reshape(-1, 32), features[:, words:].reshape(-1, 32)
    logits = model.twc_logit_scale.exp() * o @ r.t() + model.twc_bias
    labels = []
    for blocks in (batch["twc_o2r"], batch["twc_r2o"]):
        full = torch.block_diag(*blocks.float())
        pad = full.diagonal() == -1
        full[pad, :], full[:, pad] = -1.0, -1.0
        labels.append(full)
    o2r, r2o = labels
    ot, rt = orig.reshape(-1), rel.reshape(-1)
    for i in range(len(ot)):
        for j in range(len(ot)):
            if ot[i] >= 0 and ot[i] == rt[j] and o2r[i, j] == 0:
                o2r[i, j] = -1.0
            if rt[i] >= 0 and rt[i] == ot[j] and r2o[i, j] == 0:
                r2o[i, j] = -1.0
    for k in range(len(ot)):
        if ot[k] == rt[k]:
            o2r[k, :], r2o[k, :] = -1.0, -1.0

    def rows(scores, targets):
        total = [torch.nn.functional.binary_cross_entropy_with_logits(scores[i][targets[i] != -1],
                                                                      targets[i][targets[i] != -1], reduction="sum")
                 for i in range(len(targets)) if (targets[i] != -1).any()]
        return torch.stack(total).mean()

    reference = 0.5 * (rows(logits, o2r) + rows(logits.t(), r2o))
    torch.testing.assert_close(outputs["twc_loss"], reference, rtol=1e-5, atol=1e-6)
    assert 0 <= float(outputs["twc_acc"]) <= 1 and "twc_pos_logit" in outputs
    # Text only: box/det/rec are not in the TWC features, and the embedding table (= decoder output layer)
    # gets no TWC gradient.
    outputs["twc_loss"].backward()
    assert model.get_input_embeddings().weight.grad is None
    assert model.char_embedding.weight.grad.abs().sum() > 0
    assert model.semantic_ocr_embedding.linear_boxes.weight.grad is None
    with pytest.raises(ValueError):
        make_model(**{**flags, "twc_text_labels": False})
    for name in ("TWC_SIGLIP", "TWC_TEXT_ONLY", "TWC_TEXT_LABELS", "CONSFORMER_GATE",
                 "CONSFORMER_TREE_TRANSFORMER", "TWC_TWO_VIEWS"):
        monkeypatch.setenv(name, "true")
    arguments = training_arguments()
    for flag in ("--twc_siglip", "--twc_text_only", "--twc_text_labels", "--consformer_gate",
                 "--consformer_tree_transformer", "--twc_two_views"):
        assert arguments[arguments.index(flag) + 1] == "true"


def test_answer_spans_mark_runs_of_the_answer():
    from data.collator import answer_spans
    texts = ["phở", "hà", "nội", "giá", "của", "50.000đ"]
    assert answer_spans(texts, "Phở Hà Nội") == [0, 0, 0, -1, -1, -1]
    assert answer_spans(texts, "của") == [-1, -1, -1, -1, 0, -1]  # the whole answer
    assert answer_spans(texts, "nhà của bạn") == [-1] * 6  # a lone common syllable of a longer answer
    # "giá" alone is one word of a two-word answer ("của" breaks the run); the number stands alone.
    assert answer_spans(texts, "giá 50.000đ") == [-1, -1, -1, -1, -1, 0]
    assert answer_spans(["cà phê sữa", "đá"], "cà phê sữa đá") == [0, 0]  # multi-word OCR texts
    assert answer_spans(["2024", "x"], "năm 2024") == [0, -1]  # a number on its own
    assert answer_spans([], "a b") == [] and answer_spans(["a"], "") == [-1]


def test_qavit_grounding_trains_the_adapter_through_the_relevance(make_model, tokenizer, samples):
    with pytest.raises(ValueError, match="qavit_ground"):
        make_model(ablation_use_qaclip=True, qavit_ground=True)
    model = make_model(ablation_use_qaclip=True, qavit_gated_joint=True, qavit_ground=True)
    assert all(m.self_attn.gated_joint for m in model.qa_clip.vision_model.encoder.layers[1:])
    batch = build_collator(model, tokenizer, training=True)(samples)
    assert "answer_span" not in build_collator(model, tokenizer)(samples)  # evaluation: no answer spans
    words = [item["texts"] for item in batch["ocr_info"]]
    assert words[0] == ["cà phê", "123", "sữa"]
    assert batch["answer_span"][:, :3].tolist() == [[0, -1, -1], [0, -1, -1]]
    model.train()
    outputs = model(**batch)
    # "cà phê" = [0, 0, 16, 8] in a 40 x 32 image: the top-left patch of the 2 x 2 grid.
    assert float(outputs["ground_area"]) == 0.25 and 0 < float(outputs["ground_mass"]) < 1
    assert torch.isfinite(outputs["ground_loss"])
    outputs["ground_loss"].backward()
    layer = model.qa_clip.vision_model.encoder.layers[-1]
    assert layer.instruct_dim_reduce[1].weight.grad.abs().sum() > 0
    gate = layer.self_attn.instruction_proj_gate.grad
    assert gate is None or gate.abs().sum() == 0  # a layer's relevance does not depend on its own gate
    model.eval()
    with torch.no_grad():
        model.generate(**{k: v for k, v in batch.items() if k != "labels"})


def test_trainer_adds_the_auxiliary_losses(make_model, tokenizer, samples, tmp_path):
    model = make_model(ablation_use_qaclip=True, qavit_gated_joint=True, qavit_ground=True,
                       qavit_ground_weight=0.5, ablation_use_ocr=True, consformer_constituent="tree",
                       consformer_residual=True, consformer_gate=True, consformer_span=True,
                       consformer_span_weight=0.25)
    # use_cpu: on a GPU machine the trainer would move the model to cuda and the CPU batch would not follow.
    trainer = VQATrainer(model=model, args=Seq2SeqTrainingArguments(output_dir=str(tmp_path), report_to=[],
                                                                    use_cpu=True),
                         tokenizer=tokenizer)
    batch = build_collator(model, tokenizer, training=True)(samples)
    model.train()
    loss, outputs = trainer.compute_loss(model, batch, return_outputs=True)
    expected = outputs["loss"] + 0.5 * outputs["ground_loss"] + 0.25 * outputs["span_loss"]
    torch.testing.assert_close(loss, expected)
    assert {"ground_loss", "span_loss", "span_acc"} <= set(trainer._twc_sum)


def test_consformer_span_geometry_and_word_links(make_model, tokenizer, samples):
    common = dict(ablation_use_ocr=True, consformer_constituent="tree", consformer_residual=True,
                  consformer_gate=True)
    gated = make_model(**common)
    model = make_model(**common, consformer_span=True, consformer_geometry=True, consformer_word_link=True)
    extra = set(model.state_dict()) - set(gated.state_dict())
    assert extra and all(k.startswith("ocr_encoder.link_geometry.") for k in extra)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in gated.state_dict().items())
    batch = build_collator(model, tokenizer, training=True)(samples)
    ids, mask, word_map = batch["ocr_input_ids"], batch["ocr_attention_mask"], batch["ocr_to_word_map"]
    assert word_map[0, :4].tolist() == [0, 0, 1, 2]  # cà phê | 123 | sữa
    inputs = model._link_inputs(batch["ocr_info"], word_map, mask)
    assert inputs["same_word"][0, :3].tolist() == [True, False, False]
    assert inputs["link_features"].shape == (2, ids.shape[1] - 1, 4)
    with torch.no_grad():
        geometry, breaks = model.ocr_encoder(ids, mask, **inputs)
        plain, plain_breaks = model.ocr_encoder(ids, mask, same_word=inputs["same_word"],
                                                link_features=torch.zeros_like(inputs["link_features"]))
    torch.testing.assert_close(geometry, plain)  # the geometry bias starts at 0
    links = breaks.diagonal(offset=1, dim1=-2, dim2=-1)  # [B, layers, h, L-1]
    assert torch.all(links[0, :, :, 0] == 1)  # the two pieces of "cà phê" are always linked
    model.train()
    outputs = model(**batch)
    assert torch.isfinite(outputs["span_loss"]) and 0 <= float(outputs["span_acc"]) <= 1
    outputs["span_loss"].backward()
    assert model.ocr_encoder.layers[-1].group_attn.linear_key.weight.grad.abs().sum() > 0
    assert model.ocr_encoder.link_geometry[-1].weight.grad.abs().sum() > 0
    # Edge "phê" | "123": the answer span ends there, so that link is pushed towards 0.
    with pytest.raises(ValueError):
        make_model(ablation_use_ocr=False, consformer_span=True)


def test_ocr_visual_pool_starts_as_the_run_without_it(make_model, tokenizer, samples):
    base = make_model()
    model = make_model(ocr_visual_pool=True)
    extra = set(model.state_dict()) - set(base.state_dict())
    assert extra == {"ocr_visual_norm.weight", "ocr_visual_norm.bias", "ocr_visual_proj.weight", "ocr_visual_proj.bias"}
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in base.state_dict().items())
    batch = build_collator(model, tokenizer)(samples)
    base.eval(), model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(**batch)["logits"], base(**batch)["logits"])
    boxes = torch.tensor([[[0.0, 0.0, 0.5, 0.5], [0.25, 0.0, 0.75, 0.5], [0.0, 0.0, 0.0, 0.0]]])
    overlap = model._patch_overlap(boxes, 2)
    torch.testing.assert_close(overlap[0], torch.tensor([[1.0, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 0, 0]]))
    model.train()
    model(**batch)["loss"].backward()
    assert model.ocr_visual_proj.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        make_model(ablation_use_image=False, ocr_visual_pool=True)


def test_new_switches_reach_the_config(monkeypatch):
    from run_pipeline import training_arguments
    env = {"QAVIT_GATED_JOINT": "true", "QAVIT_GROUND": "true", "QAVIT_GROUND_WEIGHT": "0.2",
           "CONSFORMER_SPAN": "true", "CONSFORMER_SPAN_WEIGHT": "0.3", "CONSFORMER_GEOMETRY": "true",
           "CONSFORMER_WORD_LINK": "true", "OCR_VISUAL_POOL": "true"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, _, _ = parse_args_with_yaml_and_cli(parser, training_arguments())
    assert model_args.qavit_gated_joint and model_args.qavit_ground and model_args.consformer_span
    assert model_args.consformer_geometry and model_args.consformer_word_link and model_args.ocr_visual_pool
    assert (model_args.qavit_ground_weight, model_args.consformer_span_weight) == (0.2, 0.3)
    config = OpenViVQAConfig()
    assert not (config.qavit_gated_joint or config.qavit_ground or config.consformer_span
                or config.consformer_geometry or config.consformer_word_link or config.ocr_visual_pool)


def test_dove_contrastive_adds_only_the_nt_xent(make_model, tokenizer, samples, corrector, tmp_path):
    dove = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False)
    model = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False, dove_contrastive=True)
    extra = set(model.state_dict()) - set(dove.state_dict())
    assert extra and all(key.startswith("dove_projection.") for key in extra)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in dove.state_dict().items())
    collator = build_collator(model, tokenizer, corrector, training=True)
    batch = collator(samples)
    assert batch["image_group"].shape == (len(samples),)
    assert "image_group" not in build_collator(model, tokenizer, corrector)(samples)
    args = CustomTrainingArguments(output_dir=str(tmp_path), max_steps=1, per_device_train_batch_size=2,
                                   logging_steps=1, remove_unused_columns=False, report_to="none",
                                   save_strategy="no", use_cpu=True, dataloader_pin_memory=False, disable_tqdm=True)
    trainer = VQATrainer(model=model, args=args, tokenizer=tokenizer, train_dataset=ViT5VQADataset(pd.DataFrame(samples)),
                         data_collator=collator)
    model.eval(), dove.eval()
    with torch.no_grad():
        outputs = model(**batch)
        reference = dove(**{key: value for key, value in batch.items() if key != "image_group"})
        torch.testing.assert_close(outputs["logits"], reference["logits"])  # the answer path is untouched
        if "dove_loss" in outputs:
            expected = 0.5 * (outputs["loss"] + outputs["view_loss"]) + 0.1 * outputs["dove_loss"]
            torch.testing.assert_close(trainer.compute_loss(model, batch), expected)
    # Identical views of distinct images: each vector finds its other view; same-image pairs are no negatives.
    tokens = torch.randn(3, 4, model.d_model)
    mask = torch.ones(3, 4, dtype=torch.long)
    keep = torch.tensor([True, True, True])
    loss, stats = model._dove_contrastive(tokens, mask, tokens.clone(), mask, torch.tensor([0, 1, 2]), keep)
    assert stats["dove_acc"] == 1.0 and abs(stats["dove_pos_cos"] - 1) < 1e-5 and torch.isfinite(loss)
    alone, _ = model._dove_contrastive(tokens, mask, tokens.clone(), mask, torch.tensor([0, 0, 0]), keep)
    assert alone.abs() < 1e-5  # only the positive is left in each row
    empty, stats = model._dove_contrastive(tokens, mask, tokens, mask, torch.tensor([0, 1, 2]),
                                           torch.tensor([True, False, False]))
    assert empty == 0 and not stats
    with pytest.raises(ValueError):
        make_model(dove_contrastive=True)


def test_dove_contrastive_switch_reaches_the_config(monkeypatch):
    from run_pipeline import training_arguments
    for key, value in {"DOVE_CONTRASTIVE": "true", "DOVE_CONTRASTIVE_WEIGHT": "0.2", "DOVE_TEMPERATURE": "0.07"}.items():
        monkeypatch.setenv(key, value)
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, _, _ = parse_args_with_yaml_and_cli(parser, training_arguments())
    assert model_args.dove_contrastive
    assert (model_args.dove_contrastive_weight, model_args.dove_temperature) == (0.2, 0.07)
    assert not OpenViVQAConfig().dove_contrastive


@pytest.mark.parametrize("recipe", ["fgsm", "pgd"])
def test_dove_adversarial_view(make_model, tokenizer, samples, corrector, tmp_path, recipe):
    dove = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False)
    model = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False, dove_adv=recipe)
    extra = set(model.state_dict()) - set(dove.state_dict())
    assert all(key.startswith(("adv_projection.", "adv_projection_noisy.")) for key in extra) and bool(extra) == (recipe == "fgsm")
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in dove.state_dict().items())
    assert model.config.dove_adv_weight == {"fgsm": 1.0, "pgd": 1.5}[recipe]
    collator = build_collator(model, tokenizer, corrector, training=True)
    batch = collator(samples)
    model.eval()
    with torch.no_grad():
        assert "adv_logits" not in model(**batch)  # the adversarial view exists only in training
    model.train()
    outputs = model(**batch)
    assert len(outputs["adv_logits"]) == (1 if recipe == "fgsm" else model.config.dove_adv_steps)
    assert torch.isfinite(outputs["adv_reg"])
    assert 0 < float(outputs["adv_norm"]) <= model.config.dove_adv_eps * 1.001  # ||r|| <= eps ||x||
    args = CustomTrainingArguments(output_dir=str(tmp_path), max_steps=1, per_device_train_batch_size=2,
                                   logging_steps=1, remove_unused_columns=False, report_to="none",
                                   save_strategy="no", use_cpu=True, dataloader_pin_memory=False, disable_tqdm=True)
    trainer = VQATrainer(model=model, args=args, tokenizer=tokenizer, train_dataset=ViT5VQADataset(pd.DataFrame(samples)),
                         data_collator=collator)
    loss, outputs = trainer.compute_loss(model, batch, return_outputs=True)
    assert "adv_loss" in outputs and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with pytest.raises(ValueError):
        make_model(dove_adv=recipe)  # needs DOVE


def test_dove_adversarial_switch_reaches_the_config(monkeypatch):
    from run_pipeline import training_arguments
    for key in ("DOVE_ADV_WEIGHT", "DOVE_ADV_COMBINE", "DOVE_ADV_RAMPUP"):  # set by the notebook cell 3
        monkeypatch.delenv(key, raising=False)
    for key, value in {"DOVE_ADV": "pgd", "DOVE_ADV_EPS": "0.1", "DOVE_ADV_STEPS": "3"}.items():
        monkeypatch.setenv(key, value)
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, _, _ = parse_args_with_yaml_and_cli(parser, training_arguments())
    assert (model_args.dove_adv, model_args.dove_adv_eps, model_args.dove_adv_steps) == ("pgd", 0.1, 3)
    assert model_args.dove_adv_weight is None and OpenViVQAConfig().dove_adv == "none"


@pytest.mark.parametrize("recipe,combine", [("ocr_cross", "joint"), ("ocr_both", "joint"), ("ocr_both", "mean")])
def test_dove_ocr_noise_scenarios(make_model, tokenizer, samples, corrector, tmp_path, recipe, combine):
    dove = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False)
    model = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False, dove_adv=recipe,
                       dove_adv_combine=combine)
    extra = set(model.state_dict()) - set(dove.state_dict())
    assert extra and all(key.startswith(("adv_projection.", "adv_projection_noisy.")) for key in extra)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in dove.state_dict().items())
    collator = build_collator(model, tokenizer, corrector, training=True)
    batch = collator(samples)
    assert "image_group" in batch
    model.eval()
    with torch.no_grad():
        outputs = model(**batch)
        assert "adv_reg" not in outputs and "adv_logits" not in outputs  # training only
    model.train()
    outputs = model(**batch)
    assert ("adv_logits" in outputs) == (recipe == "ocr_both")
    if recipe == "ocr_both":
        assert len(outputs["adv_logits"]) == 2  # one perturbed pass per view
    args = CustomTrainingArguments(output_dir=str(tmp_path), max_steps=1, per_device_train_batch_size=2,
                                   logging_steps=1, remove_unused_columns=False, report_to="none",
                                   save_strategy="no", use_cpu=True, dataloader_pin_memory=False, disable_tqdm=True)
    trainer = VQATrainer(model=model, args=args, tokenizer=tokenizer, train_dataset=ViT5VQADataset(pd.DataFrame(samples)),
                         data_collator=collator)
    loss = trainer.compute_loss(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_ocr_noise_helpers(make_model):
    model = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False, dove_adv="ocr_both")
    # Word-by-word carry: word 0 = tokens 0-1 in the original, token 0 in the related copy.
    grad = torch.tensor([[[1.0, -1.0], [2.0, 0.5], [-3.0, 1.0]]])
    carried = model._carry_to_words(grad, torch.tensor([[0, 0, 1]]), torch.tensor([[0, 1, 1, -1]]),
                                    torch.tensor([[1, 1, 1, 0]]))
    torch.testing.assert_close(carried[0], torch.tensor([[3.0, -0.5], [-3.0, 1.0], [-3.0, 1.0], [0.0, 0.0]]))
    tokens = torch.randn(2, 3, 4)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    noise = model._ocr_noise(torch.randn(2, 3, 4), tokens, mask)
    assert noise[0, 2].abs().sum() == 0
    rms = model._masked_rms(tokens, mask)
    torch.testing.assert_close(noise.abs()[1], (model.config.dove_adv_eps * rms[1]).expand(3, 4))
    # Two views = NT-Xent; four views of a sample are positives of each other, same image excluded.
    # Separate FFN for clean and perturbed views, same weights at the start.
    assert model.adv_projection_noisy is not model.adv_projection
    assert all(torch.equal(a, b) for a, b in zip(model.adv_projection.parameters(),
                                                  model.adv_projection_noisy.parameters()))
    views = [(torch.randn(3, 2, model.d_model), torch.ones(3, 2, dtype=torch.long), index % 2 == 1)
             for index in range(4)]
    keep = torch.ones(3, dtype=torch.bool)
    loss, stats = model._multiview_contrastive(views, torch.tensor([0, 1, 2]), keep)
    assert torch.isfinite(loss) and 0 <= stats["adv_acc"] <= 1
    same = [(views[0][0], views[0][1], index % 2 == 1) for index in range(4)]
    alone, _ = model._multiview_contrastive(same, torch.tensor([0, 0, 0]), keep)
    # Identical views, same image (no negatives): each anchor spreads over its 3 equal positives -> log 3.
    torch.testing.assert_close(alone, torch.tensor(3.0).log(), atol=1e-4, rtol=0)


def test_ocr_noise_rampup_starts_as_dove(make_model, tokenizer, samples, corrector, tmp_path):
    model = make_model(use_twc=True, twc_two_views=True, twc_contrastive=False, dove_adv="ocr_cross",
                       dove_adv_rampup=True)
    assert model.config.dove_adv_weight == 0.5  # Surgical ratio 1 : (L(x) + L(x + r)) with a mean answer loss
    collator = build_collator(model, tokenizer, corrector, training=True)
    batch = collator(samples)
    args = CustomTrainingArguments(output_dir=str(tmp_path), max_steps=10, warmup_ratio=0.5, per_device_train_batch_size=2,
                                   logging_steps=1, remove_unused_columns=False, report_to="none",
                                   save_strategy="no", use_cpu=True, dataloader_pin_memory=False, disable_tqdm=True)
    trainer = VQATrainer(model=model, args=args, tokenizer=tokenizer, train_dataset=ViT5VQADataset(pd.DataFrame(samples)),
                         data_collator=collator)
    trainer.state.max_steps, trainer.state.global_step = 10, 0
    model.train()
    loss, outputs = trainer.compute_loss(model, batch, return_outputs=True)
    assert model.adv_ramp == 0.0 and float(outputs["adv_ramp"]) == 0.0
    expected = 0.5 * (trainer._answer_loss(outputs["logits"], batch["labels"])
                      + trainer._answer_loss(outputs["view_logits"], batch["labels"]))
    torch.testing.assert_close(loss, expected)  # step 0: no noise, no contrast = the DOVE loss
    trainer.state.global_step = 5
    loss, outputs = trainer.compute_loss(model, batch, return_outputs=True)
    assert model.adv_ramp == 1.0
    expected = 0.5 * (trainer._answer_loss(outputs["logits"], batch["labels"])
                      + trainer._answer_loss(outputs["view_logits"], batch["labels"])) + 0.5 * outputs["adv_reg"]
    torch.testing.assert_close(loss, expected)
