import base64
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from pyframe import Backend, Frame, Severity, backends, cli, load_backend, scan_bytes


@pytest.fixture
def moderation_api(monkeypatch):
    client = Mock()
    create = client.return_value.moderations.create
    create.return_value.to_dict.return_value = {
        "model": "omni-moderation-latest",
        "results": [{
            "flagged": True,
            "categories": {"sexual": False, "violence/graphic": True, "harassment": False},
            "category_scores": {"sexual": 0.1, "violence/graphic": 0.76, "harassment": 0.0},
            "category_applied_input_types": {
                "sexual": ["image"], "violence/graphic": ["image"], "harassment": [],
            },
        }],
    }
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    return create


@pytest.fixture
def gif_bytes():
    images = [Image.new("RGB", (32, 32), color) for color in ("red", "green", "blue")]
    gif = io.BytesIO()
    images[0].save(gif, format="GIF", save_all=True, append_images=images[1:], duration=100)
    return gif.getvalue()


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "frame.png"
    Image.new("RGB", (32, 32), "blue").save(path)
    return str(path)


def _submitted_image(moderation_api):
    (image_input,) = moderation_api.call_args.kwargs["input"]
    assert image_input["type"] == "image_url"
    prefix, encoded = image_input["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    return Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))


def test_openai_scores_sampled_gif_frames(moderation_api, gif_bytes):
    result = scan_bytes(gif_bytes, backend="openai", max_frames=2)

    assert result.frames_total == 3
    assert result.frames_classified == moderation_api.call_count == 2
    assert result.verdict is Severity.NSFW
    assert result.cost_usd == 0.0
    assert result.backends_used == ("openai",)
    assert result.max_score == 0.76
    assert {label.name for label in result.worst_frame.labels} == {"sexual", "violence/graphic"}
    assert result.worst_frame.raw == moderation_api.return_value.to_dict.return_value

    assert moderation_api.call_args.kwargs["model"] == "omni-moderation-latest"
    with _submitted_image(moderation_api) as image:
        assert image.format == "JPEG"
        assert image.size == (32, 32)


def test_openai_prescreen_submits_one_grid_when_escalation_is_capped(moderation_api, gif_bytes):
    class LocalScreen(Backend):
        name = "local"

        def _score(self, image):
            return 0.8, [], None

    result = scan_bytes(
        gif_bytes,
        backend="openai",
        prescreen=True,
        screen_backend=LocalScreen(),
        screen_fps=20.0,
        max_escalations=1,
        frames_per_batch=2,
    )

    assert result.escalated is True
    assert result.frames_screened == 3
    assert result.frames_classified == 1
    assert result.verdict is Severity.NSFW
    assert result.backends_used == ("local", "openai")
    assert result.cost_usd == 0.0
    moderation_api.assert_called_once()
    with _submitted_image(moderation_api) as image:
        assert image.format == "JPEG"
        assert image.size == (64, 32)


def test_openai_direct_calls_use_pyframe_threshold(moderation_api):
    response = moderation_api.return_value.to_dict.return_value["results"][0]
    response["category_scores"]["violence/graphic"] = 0.5
    response["categories"]["violence/graphic"] = False
    response["flagged"] = False
    frame = Frame(0, 0.0, np.zeros((32, 32, 3), np.uint8))
    backend = load_backend("openai")

    assert backend.classify_image(frame.to_pil()).is_nsfw
    assert backend.classify(frame).is_nsfw
    assert backend.classify_batch([frame])[0].is_nsfw
    assert backend.classify_batch([frame], min_confidence=0.51)[0].is_nsfw is False


@pytest.mark.parametrize(("modules", "backend"), [
    ({"openai"}, "local"),
    ({"boto3", "openai"}, "aws"),
    ({"boto3", "openai", "torch", "transformers"}, "local"),
])
def test_auto_selects_local_or_aws(monkeypatch, modules, backend):
    monkeypatch.setattr(backends, "_available", modules.__contains__)

    assert backends._autodetect() == backend


def test_openai_cli_honors_confidence_override(monkeypatch, capsys, moderation_api, image_path):
    monkeypatch.setattr(sys, "argv", [
        "pyframe", image_path, "--backend", "openai", "--min-confidence", "0.9", "--json",
    ])

    assert cli.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "uncertain"
    assert payload["backends_used"] == ["openai"]


def test_openai_cli_reports_api_failure(monkeypatch, capsys, moderation_api, image_path):
    moderation_api.side_effect = RuntimeError("Rate limit reached")
    monkeypatch.setattr(sys, "argv", ["pyframe", image_path, "--backend", "openai"])

    assert cli.main() == 4
    assert "Rate limit reached" in capsys.readouterr().err


def test_openai_cli_reports_empty_response_as_error(monkeypatch, capsys, moderation_api, image_path):
    moderation_api.return_value.to_dict.return_value = {"results": []}
    monkeypatch.setattr(sys, "argv", ["pyframe", image_path, "--backend", "openai"])

    assert cli.main() == 4
    assert "did not return a single moderation result" in capsys.readouterr().err


def test_openai_cli_reports_missing_credentials(monkeypatch, capsys, moderation_api, image_path):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(sys, "argv", ["pyframe", image_path, "--backend", "openai"])

    assert cli.main() == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err
    moderation_api.assert_not_called()


def test_openai_cli_reports_missing_extra(monkeypatch, capsys, image_path):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setattr(sys, "argv", ["pyframe", image_path, "--backend", "openai"])

    assert cli.main() == 3
    assert "pyframe-gif-video-image-moderation[openai]" in capsys.readouterr().err
