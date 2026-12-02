"""End-to-end run with a scripted fake Gemini client and fixture data: the whole loop, no network."""

import json

from google.genai import types

from cvr.agent import run
from cvr.evaluate import load_labels, score_run
from cvr.hub import HubClient
from cvr.model import GeminiModel, RateLimiter
from cvr.runlog import load_events, render

from .conftest import FakeTransport


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def reply(parts, finish=types.FinishReason.STOP):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=1000, candidates_token_count=50, total_token_count=1050),
        model_version="fake-model-001",
    )


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append(list(contents))
        return self.script.pop(0)


SCRIPT = [
    reply([call("record_plan", steps=["read card", "read structure", "check claims"]), call("get_card"), call("get_structure")]),
    reply(
        [
            call("check_claim", quote="There are 50000 training images and 10000 test images", claim_type="row_count", split="train", number_text="50000"),
            call("check_claim", quote="with 6000 images per class", claim_type="label_counts", number_text="6000"),
            call("check_claim", quote='accessing the image column: `dataset[0]["image"]`', claim_type="columns", names=["image"]),
            call("check_claim", quote="10K<n<100K", claim_type="size_category", category="10K<n<100K"),
            call("mark_uncheckable", quote="divided into five training batches and one test batch, each with 10000 images", claim_type="row_count", reason="not_in_data"),
            call("check_claim", quote="this sentence is not in the card 123", claim_type="row_count", number_text="123"),
        ]
    ),
    reply([types.Part(text="Checked 5 claims: 3 supported, 1 contradicted, 1 uncheckable.")]),
]


def test_full_run_offline(tmp_path, cifar_routes):
    fake = FakeClient(SCRIPT)
    model = GeminiModel("fake-model", client=fake, limiter=RateLimiter(60_000))
    report, run_dir = run("uoft-cs/cifar10", model, hub=HubClient(transport=FakeTransport(cifar_routes)), runs_dir=tmp_path)

    assert report["status"] == "completed"
    assert [c["verdict"] for c in report["claims"]] == ["supported", "supported", "contradicted", "supported", "uncheckable"]
    assert [c["id"] for c in report["claims"]] == ["c1", "c2", "c3", "c4", "c5"]
    assert report["totals"]["model_calls"] == 3
    assert report["totals"]["tokens"]["total"] == 3150
    assert report["totals"]["model_versions"] == ["fake-model-001"]

    events = load_events(run_dir)
    types_seen = [e["type"] for e in events]
    assert types_seen[0] == "run_start" and types_seen[-1] == "run_end"
    assert "plan" in types_seen
    bad = [e for e in events if e["type"] == "tool_call" and not e["ok"]]
    assert len(bad) == 1 and "quote not found" in bad[0]["result"]["error"]

    # Privacy: the log keeps a hash and excerpt of the card, never the full text.
    card_event = next(e for e in events if e["type"] == "tool_call" and e["name"] == "get_card")
    assert "text" not in card_event["result"] and len(card_event["result"]["sha256"]) == 64
    # ...while the model did receive the full card.
    sent = fake.requests[1][-1].parts
    card_part = next(p for p in sent if p.function_response.name == "get_card")
    assert "CIFAR-10" in card_part.function_response.response["text"]

    timeline = render(run_dir)
    assert "VERDICT c3 CONTRADICTED" in timeline and "COST" in timeline

    # The bundled CIFAR-10 label file scores this run.
    score = score_run(load_labels("uoft-cs/cifar10", include_unsigned=True), report)
    assert score["false_contradicted"] == 0


def test_daily_quota_stops_the_run_cleanly(tmp_path, cifar_routes):
    from google.genai import errors

    class QuotaClient:
        models = None

        def __init__(self):
            self.models = self

        def generate_content(self, **kw):
            raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota",
                                                      "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}})

    model = GeminiModel("fake-model", client=QuotaClient(), limiter=RateLimiter(60_000))
    report, run_dir = run("uoft-cs/cifar10", model, hub=HubClient(transport=FakeTransport(cifar_routes)), runs_dir=tmp_path)
    assert report["status"] == "daily_quota_exhausted"
    assert json.loads((run_dir / "report.json").read_text())["claims"] == []
