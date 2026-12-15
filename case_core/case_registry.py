from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CaseDefinition:
    case_id: str
    name: str
    icon: str
    stage: str
    description: str
    capabilities: tuple[str, ...]


CASES = (
    CaseDefinition(
        case_id="geoai",
        name="GeoAI 遥感智能解译",
        icon="🗺️",
        stage="V1.0 · V2.0",
        description="从 RGB 像素到地物分类和建筑物轮廓的完整实验流程。",
        capabilities=("pixel-inspection", "image-processing", "semantic-segmentation", "building-vectorization"),
    ),
)


def list_cases() -> tuple[CaseDefinition, ...]:
    return CASES


def get_case(case_id: str) -> CaseDefinition:
    for case in CASES:
        if case.case_id == case_id:
            return case
    raise KeyError(f"未知案例: {case_id}")


def invoke_case(case_id: str, capability: str, payload: dict) -> dict:
    """预留案例间调用的统一入口，后续可替换为内部服务或 HTTP API。"""
    case = get_case(case_id)
    if capability not in case.capabilities:
        raise ValueError(f"案例 {case_id} 不支持能力 {capability}")
    return {"case_id": case_id, "capability": capability, "payload": payload}
