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
        case_id="land-change",
        name="国土地类变化智能监测",
        icon="🌿",
        stage="工作台",
        description="对照两期地表覆盖分类，统计转换面积并复核变化图斑。",
        capabilities=("land-cover-change", "transition-matrix", "change-review"),
    ),
    CaseDefinition(
        case_id="geoai",
        name="GeoAI遥感智能解译",
        icon="🗺️",
        stage="工作台",
        description="对比随机森林与 FasterSeg 的地物识别结果，查看原始标注，复核并导出建筑轮廓。",
        capabilities=("pixel-inspection", "image-processing", "semantic-segmentation", "building-vectorization"),
    ),
    CaseDefinition(
        case_id="building-change",
        name="城市建筑变化检测与地图更新",
        icon="🏙️",
        stage="工作台",
        description="对照基督城两期航空影像，比较三种模型，复核疑似新增和拆除区域，生成更新地图。",
        capabilities=("building-change-detection", "change-review", "map-update"),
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
