from types import SimpleNamespace
import pytest
import requests
from case_core import llm
from streamlit.testing.v1 import AppTest
from pathlib import Path


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "DB", tmp_path / "test.sqlite")
    monkeypatch.setattr(llm, "credential", lambda: "dummy")
    llm.save(
        "config", dict(llm.DEFAULTS, enabled=True, text="A", vision="V", retries=1, prices={"A": [1, 2, 0.5]})
    )
    return llm.Task("geoai", "分类", "单图解读", "OEM", "Paris")


def fake(usage):
    return SimpleNamespace(
        status_code=200, json=lambda: dict(id="r1", choices=[dict(message=dict(content="分析"))], usage=usage)
    )


def test_trace_retry_cache_unknown(local, monkeypatch):
    seq = [
        None,
        fake(dict(prompt_tokens=30, completion_tokens=10, prompt_tokens_details=dict(cached_tokens=4))),
        fake({}),
    ]

    def send(url, **kwargs):
        assert url == llm.URL and kwargs["allow_redirects"] is False
        r = seq.pop(0)
        if r is None:
            raise requests.Timeout()
        return r

    monkeypatch.setattr(llm.requests, "post", send)
    cache = {}
    args = llm.messages("地物识别", {}, "私有文本")
    _, r = llm.ask(local, *args, cache=cache)
    assert r["total"] == 40 and r["cost"] == pytest.approx(0.000048)
    assert llm.ask(local, *args, cache=cache)[1]["status"] == "本地缓存"
    llm.ask(llm.Task("building-change", "检测", "单图解读"), *args, cache=cache)
    rows = llm.records()
    assert len(rows) == 4 and rows[-1]["task"] == r["task"]
    assert rows[-1]["input"] is None and rows[0]["total"] is None and rows[1]["total"] == 0
    assert "私有文本" not in repr(rows) and "dummy" not in repr(rows)


def test_privacy_template_and_system(local):
    with pytest.raises(ValueError, match="未授权"):
        llm.ask(local, *llm.messages("变化复核", {}, "", images=["data:"]))
    llm.save("地物识别", "新模板")
    assert llm.messages("地物识别", {}, "")[1][0]["content"].startswith("新模板")
    a = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    a.query_params.update(admin="settings")
    a.run()
    assert not a.exception and not a.error and a.toggle[0].value
