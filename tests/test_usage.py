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


def test_budget_groups_and_app(local, monkeypatch):
    from case_core import usage_ui as ui

    monkeypatch.setattr(
        llm.requests, "post", lambda *a, **kw: fake({"prompt_tokens": 50, "completion_tokens": 20})
    )
    args = llm.messages("地物识别", {}, "")
    llm.ask(local, *args, tid="t1")
    llm.ask(local, *args, tid="t1")
    llm.ask(llm.Task("building-change", "分类", "单图解读"), *args)
    assert ui.summary(ui.frame())["任务数"] == 2
    table = ui.group(ui.frame(), ["case_id", "module", "kind"])
    assert table["输入"].tolist() == [100, 50] and table["输出"].tolist() == [40, 20]
    llm.save("config", dict(llm.config(), daily=0.0002))
    with pytest.raises(ValueError, match="达到预算"):
        llm.ask(local, *args)
    for page in ("usage", "calls", "budget", "prompts"):
        a = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
        a.query_params.update(admin=page)
        a.run()
        assert not a.exception and not a.error


def test_demo_is_separate_and_drilldown_is_scoped(local):
    from case_core.usage_ui import example_frame

    assert llm.records() == []
    df = example_frame()
    task = df[df.kind == "批量辅助复核"].task.iloc[0]
    a = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
    a.query_params.update(admin="calls", task=task, demo="1")
    a.run()
    assert not a.exception and not a.error
    assert set(a.dataframe[0].value["任务编号"]) == {task}
    assert llm.records() == []


def test_usage_partial_failures_and_price_snapshot(local, monkeypatch):
    cfg = llm.config()
    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *a, **kw: fake({"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}),
    )
    args = llm.messages("地物识别", {}, "")
    llm.ask(local, *args)
    llm.save("config", dict(cfg, prices={"A": [4, 8, 2]}))
    llm.ask(local, *args)
    last, first = llm.records()
    assert last["cost"] == pytest.approx(4 * first["cost"])
    assert last["price"] != first["price"]
    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *a, **kw: SimpleNamespace(status_code=400, json=lambda: dict(usage={"prompt_tokens": 100})),
    )
    with pytest.raises(ValueError, match="400"):
        llm.ask(local, *args)
    row = llm.records()[0]
    assert row["input"] == 100 and row["output"] is None and row["cost"] is None
