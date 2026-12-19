from __future__ import annotations

import pytest

from hr_assistant.agent.graph import load_prompts
from hr_assistant.agent.service import AssistantService
from hr_assistant.agent.support import split_claims, verify_support
from hr_assistant.core.providers import FakeChat
from hr_assistant.core.schemas import AnswerDraft
from hr_assistant.core.settings import RunConfig, get_settings

SYSTEM = load_prompts()["support_check"]["system"]
SOURCES = {
    1: "Up to 10 days of unused annual leave can be carried forward to the next calendar year.",
    2: "Sick leave cannot be encashed at any time, including at separation.",
}
QUESTION = "How many days of annual leave does a full-time employee get each year?"
INVENTED = "Unused annual leave can also be exchanged for company shares at the year end [1]."


def test_split_claims_keeps_markers_and_skips_labels():
    answer = (
        "You can carry forward up to 10 days [1]. Sick leave is never encashed. [2] "
        "Rs. 500 is the limit [1].\nDetails:\n- Apply through the HR portal before 31 March [1].\nOK."
    )
    claims = split_claims(answer)
    assert claims == [
        "You can carry forward up to 10 days [1].",
        "Sick leave is never encashed. [2]",
        "Rs. 500 is the limit [1].",
        "- Apply through the HR portal before 31 March [1].",
    ]
    assert all(c in answer for c in claims)  # exact substrings, so they can be dropped later
    assert split_claims("1.5 days of leave are credited each month [1].") == [
        "1.5 days of leave are credited each month [1]."
    ]


def test_verify_support_flags_sentences_the_sources_do_not_state():
    answer = (
        "Up to 10 days of unused annual leave can be carried forward [1]. "
        "Sick leave cannot be encashed, even at separation [2]. "
        "Carried-forward leave expires after six months unless a manager approves an extension [1]."
    )
    res = verify_support(answer, SOURCES, SYSTEM)
    assert len(res.checked) == 3
    assert res.unsupported == [
        "Carried-forward leave expires after six months unless a manager approves an extension [1]."
    ]
    assert res.result is not None and res.summary()["unsupported"] == 1


def test_verify_support_checks_against_the_cited_source_only():
    # true per source 2, but attributed to source 1
    res = verify_support("Sick leave cannot be encashed at separation [1].", SOURCES, SYSTEM)
    assert res.unsupported == ["Sick leave cannot be encashed at separation [1]."]
    # with no marker, any source may support it
    assert verify_support("Sick leave cannot be encashed at separation.", SOURCES, SYSTEM).unsupported == []


def test_verify_support_caps_sentences_and_fails_open():
    answer = " ".join(f"Annual leave rule number {i} applies here [1]." for i in range(5))
    capped = verify_support(answer, SOURCES, SYSTEM, max_sentences=2)
    assert len(capped.checked) == 2 and capped.skipped == 3

    class Broken:
        def structured(self, *args, **kwargs):
            raise TimeoutError("model down")

    res = verify_support(INVENTED, SOURCES, SYSTEM, llm=Broken())
    assert res.failed and res.unsupported == []
    assert verify_support("", SOURCES, SYSTEM).checked == []


@pytest.fixture()
def inventing_model(monkeypatch):
    """The stand-in answer model adds a claim with no number in it, which the rule-based check misses."""
    original = FakeChat.structured

    def structured(self, task, system, user, schema, *, role="answer", payload=None):
        res = original(self, task, system, user, schema, role=role, payload=payload)
        if schema is AnswerDraft and res.parsed.status == "answered":
            res.parsed.answer += " " + INVENTED
        return res

    monkeypatch.setattr(FakeChat, "structured", structured)


def _config(support_check: bool) -> RunConfig:
    cfg = get_settings().run_config().model_copy(deep=True)
    cfg.agent.support_check = support_check
    return cfg


def test_rule_based_check_alone_misses_an_invented_rule(inventing_model):
    turn = AssistantService(_config(False)).ask("alice", QUESTION)
    assert "company shares" in turn.answer
    assert turn.debug["support"] is None


def test_support_check_removes_an_invented_rule(inventing_model):
    turn = AssistantService(_config(True)).ask("alice", QUESTION)
    assert "company shares" not in turn.answer
    assert "18" in turn.answer
    assert turn.status == "partial"
    assert turn.debug["revisions"] == 1
    assert turn.debug["support"]["unsupported"] == 1


def test_support_check_keeps_a_grounded_answer():
    turn = AssistantService(_config(True)).ask("alice", QUESTION)
    assert turn.status == "answered"
    assert "18" in turn.answer
    assert turn.debug["support"]["unsupported"] == 0
    assert turn.debug["support"]["checked"] >= 1
    assert turn.debug["revisions"] == 0


def test_support_check_is_off_by_default():
    assert RunConfig().agent.support_check is False
    cfg = RunConfig.from_yaml("configs/support_check.yaml")
    assert cfg.agent.support_check is True
    assert cfg.config_hash() != RunConfig.from_yaml("configs/base.yaml").config_hash()
