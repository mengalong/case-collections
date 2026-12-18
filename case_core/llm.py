"""千帆请求、模板及本地账本。只记录任务归属和计量元数据，不落盘对话或密钥。"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from uuid import uuid4
from zoneinfo import ZoneInfo
import requests

DB = Path(__file__).resolve().parents[1] / ".local" / "llm" / "usage.sqlite3"
URL = "https://qianfan.baidubce.com/v2/chat/completions"
CASES = {
    "geoai": "GeoAI遥感智能解译",
    "building-change": "城市建筑变化检测与地图更新",
    "system": "系统公共服务",
}
PROMPTS = {
    "地物识别": "说明各模型识别的差异、建筑误差和现场复核重点。",
    "训练分析": "比较训练配置与验证得分，指出局限，提出一个可复现的对照实验。",
    "变化分析": "解释误报和漏检，对比模型表现，给出有证据的复核建议。",
    "变化复核": "对比历史、最新及候选叠加图，指出边界疑点。证据不足时说明需要人工核实。",
    "地图质量": "解释更新前后差异、待复核风险和质量检查建议。",
    "纠错分析": "归纳人工纠错记录，给出下一次训练的数据划分与验证建议。",
    "系统测试": "简单回答连接正常。",
}
DEFAULTS = dict(
    enabled=False,
    text="",
    vision="",
    timeout=60,
    limit=2048,
    temperature=0.2,
    images=False,
    cache=True,
    retries=0,
    prices={},
    daily=0.0,
    monthly=0.0,
    per_task=0.0,
    warning=80,
)


@dataclass(frozen=True)
class Task:
    case: str
    module: str
    kind: str
    dataset: str = ""
    scene: str = ""
    obj: str = ""
    executor: str = "千帆对话"

    def __post_init__(self):
        if self.case not in CASES or not self.module.strip() or not self.kind.strip():
            raise ValueError("缺少任务归属")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="microseconds")


@contextmanager
def db():
    DB.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS settings (name TEXT, created TEXT, value TEXT, PRIMARY KEY(name,created));
        CREATE TABLE IF NOT EXISTS calls (
          id TEXT PRIMARY KEY,task TEXT,created TEXT,case_id TEXT,module TEXT,kind TEXT,dataset TEXT,
          scene TEXT,object_id TEXT,executor TEXT,provider TEXT,model TEXT,prompt TEXT,attempt INTEGER,
          images INTEGER,status TEXT,elapsed REAL,input INTEGER,output INTEGER,total INTEGER,
          cached INTEGER,reasoning INTEGER,cost REAL,price TEXT,request_id TEXT,usage TEXT);
        CREATE INDEX IF NOT EXISTS task_index ON calls(task,created);
        """)
        with con:
            yield con
    finally:
        con.close()


def save(name, value):
    if name == "config" and set(value) - DEFAULTS.keys():
        raise ValueError("配置包含未知字段")
    with db() as c:
        c.execute("INSERT INTO settings VALUES (?,?,?)", (name, now(), json.dumps(value, ensure_ascii=False)))


def history(name):
    with db() as c:
        return [
            (r[0], json.loads(r[1]))
            for r in c.execute(
                "SELECT created,value FROM settings WHERE name=? ORDER BY created DESC", (name,)
            )
        ]


def config():
    return {**DEFAULTS, **next((v for _, v in history("config")), {})}


def credential(value=None):
    if value is None and os.getenv("QIANFAN_API_KEY"):
        return os.environ["QIANFAN_API_KEY"].strip()
    try:
        import keyring

        if keyring.get_keyring().priority <= 0:
            raise ValueError
        if value is not None:
            if value:
                keyring.set_password("case-collections", "qianfan", value)
            elif keyring.get_password("case-collections", "qianfan"):
                keyring.delete_password("case-collections", "qianfan")
        return keyring.get_password("case-collections", "qianfan")
    except Exception:
        raise ValueError("无法访问系统凭据库。请安装 keyring 或通过 QIANFAN_API_KEY 配置。") from None


def records():
    with db() as c:
        return [dict(r) for r in c.execute("SELECT * FROM calls ORDER BY created DESC")]


def cost(price, i, o, hit=0):
    if not price or i is None or o is None:
        return None
    hit = min(hit or 0, i)
    return ((i - hit) * price[0] + o * price[1] + hit * price[2]) / 1e6


def guard(c, cfg, tid):
    for field, prefix, desc in [
        ("daily", now()[:10], "今日"),
        ("monthly", now()[:7], "本月"),
        ("per_task", None, "本任务"),
    ]:
        if not cfg[field]:
            continue
        sql, params = ("task=?", (tid,)) if prefix is None else ("created LIKE ?", (prefix + "%",))
        used = c.execute("SELECT COALESCE(SUM(cost),0) FROM calls WHERE " + sql, params).fetchone()[0]
        if used >= cfg[field]:
            raise ValueError(desc + "预估费用已达到预算，未继续发送。")


def messages(role, context, question, dialog=(), images=()):
    stamp, prompt = next(iter(history(role)), ("初始", PROMPTS[role]))
    prompt += " 用中文回答。以系统提供的实测值为准，区分事实和推测。缺少影像或参考标注时不要推断具体物体或编造精度。"
    text = json.dumps(context, ensure_ascii=False, default=str) + "\n" + question
    content = (
        [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": s}} for s in images]
        if images
        else text
    )
    return role + " · " + stamp, [
        {"role": "system", "content": prompt},
        *dialog[-6:],
        {"role": "user", "content": content},
    ]


def ask(task, prompt, msgs, *, tid=None, cache=None, refresh=False, vision=False):
    cfg = config()
    imgs = sum(len(m["content"]) - 1 for m in msgs if isinstance(m["content"], list))
    model = cfg["vision" if vision or imgs else "text"]
    if not cfg["enabled"] or not model:
        raise ValueError("请先在系统管理中启用千帆并填写对应模型名称。")
    if imgs and not cfg["images"]:
        raise ValueError("未授权发送影像。")
    token = credential()
    if not token:
        raise ValueError("尚未配置千帆 API Key。")
    price = cfg["prices"].get(model)
    if any(cfg[k] for k in ("daily", "monthly", "per_task")) and not price:
        raise ValueError("已启用预算，请先设置该模型单价。")
    body = dict(
        model=model, messages=msgs, temperature=cfg["temperature"], max_tokens=cfg["limit"], stream=False
    )
    key = hashlib.sha256((repr(task) + prompt + json.dumps(body, sort_keys=True)).encode()).hexdigest()
    tid = tid or uuid4().hex
    local = cfg["cache"] and cache is not None and not refresh and key in cache
    for attempt in range(cfg["retries"] + 1):
        row = dict(
            id=uuid4().hex,
            task=tid,
            created=now(),
            case_id=task.case,
            module=task.module,
            kind=task.kind,
            dataset=task.dataset,
            scene=task.scene,
            object_id=task.obj,
            executor=task.executor,
            provider="百度千帆",
            model=model,
            prompt=prompt,
            attempt=attempt + 1,
            images=imgs,
            status="请求中",
            price=json.dumps(price),
        )
        with db() as c:
            c.execute("BEGIN IMMEDIATE")
            if not local:
                guard(c, cfg, tid)
            c.execute(
                f"INSERT INTO calls({','.join(row)}) VALUES({','.join('?'*len(row))})", tuple(row.values())
            )
        start = time.monotonic()
        answer = None
        status = "返回异常"
        retry = False
        usage = {}
        rid = None
        if local:
            answer = cache[key]
            status = "本地缓存"
        else:
            try:
                resp = requests.post(
                    URL,
                    json=body,
                    headers={"Authorization": "Bearer " + token},
                    timeout=cfg["timeout"],
                    allow_redirects=False,
                )
                retry = resp.status_code in (429, 500, 502, 503, 504)
                if resp.status_code != 200:
                    status = f"HTTP {resp.status_code}"
                data = resp.json()
                usage = data.get("usage") or {}
                rid = data.get("id")
                if resp.status_code == 200:
                    content = data["choices"][0]["message"]["content"]
                    if isinstance(content, str) and content.strip():
                        answer = content
                        status = "成功"
            except requests.Timeout:
                status = "超时"
                retry = True
            except requests.ConnectionError:
                status = "连接失败"
                retry = True
            except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError, IndexError):
                pass
        if not isinstance(usage, dict):
            usage = {}

        def num(field, parent=None):
            d = usage.get(parent) if parent else usage
            v = d.get(field) if isinstance(d, dict) else None
            return v if type(v) is int and v >= 0 else None

        i, o, total = num("prompt_tokens"), num("completion_tokens"), num("total_tokens")
        cached = num("cached_tokens", "prompt_tokens_details")
        reasoning = num("reasoning_tokens", "completion_tokens_details")
        if local:
            i = o = total = 0
        if total is None and i is not None and o is not None:
            total = i + o
        row.update(
            status=status,
            input=i,
            output=o,
            total=total,
            cached=cached,
            reasoning=reasoning,
            cost=0.0 if local else cost(price, i, o, cached),
            elapsed=round(time.monotonic() - start, 3),
            usage=json.dumps(usage),
            request_id=rid if isinstance(rid, str) else None,
        )
        with db() as c:
            c.execute(
                "UPDATE calls SET " + ",".join(f"{k}=?" for k in row) + " WHERE id=?",
                (*row.values(), row["id"]),
            )
        if answer:
            if cache is not None and cfg["cache"]:
                if len(cache) >= 64:
                    cache.pop(next(iter(cache)))
                cache[key] = answer
            return answer, row
        if not retry:
            break
    raise ValueError(f"千帆调用未完成（{status}），请核对模型名称、鉴权和权限。可在调用明细查看记录。")
