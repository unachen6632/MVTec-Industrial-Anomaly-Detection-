import json
from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from baseline import Autoencoder, image_tensor, score_map

st.set_page_config(page_title="工業瑕疵檢測系統", layout="centered")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/models'

CATEGORY_INFO = {
    "bottle": {
        "emoji": "🍾",
        "name": "瓶子 (Bottle)",
        "object": "玻璃酒瓶",
        "background": "純白／高對比背光背景",
        "angle": "正上方垂直俯拍（Top-view）",
        "defects": "大破損 (broken_large)、小破損 (broken_small)、異物汙染 (contamination)",
    },
    "cable": {
        "emoji": "➰",
        "name": "電纜 (Cable)",
        "object": "多芯電纜截面",
        "background": "深色工業治具／背景",
        "angle": "正上方垂直俯拍（截面視角）",
        "defects": "線芯彎曲 (bent_wire)、線色互換 (cable_swap)、複合瑕疵 (combined)、內層絕緣割傷 (cut_inner_insulation)、外層絕緣割傷 (cut_outer_insulation)、缺線纜 (missing_cable)、缺線芯 (missing_wire)、絕緣刺孔 (poke_insulation)",
    },
    "capsule": {
        "emoji": "🧪",
        "name": "膠囊 (Capsule)",
        "object": "單顆雙色膠囊",
        "background": "純白背景",
        "angle": "正上方垂直俯拍",
        "defects": "裂痕 (crack)、壓印錯誤 (faulty_imprint)、刺孔 (poke)、刮痕 (scratch)、擠壓變形 (squeeze)",
    },
    "carpet": {
        "emoji": "🧶",
        "name": "地毯 (Carpet)",
        "object": "編織地毯表面",
        "background": "滿版材質（無額外背景）",
        "angle": "正上方微距垂直俯拍",
        "defects": "色斑 (color)、割痕 (cut)、孔洞 (hole)、金屬異物汙染 (metal_contamination)、抽絲／線頭 (thread)",
    },
    "grid": {
        "emoji": "🕸️",
        "name": "網格 (Grid)",
        "object": "金屬編織網格",
        "background": "滿版材質（無額外背景）",
        "angle": "正上方微距垂直俯拍",
        "defects": "彎曲變形 (bent)、斷裂 (broken)、殘膠 (glue)、金屬異物汙染 (metal_contamination)、線頭異物 (thread)",
    },
    "hazelnut": {
        "emoji": "🌰",
        "name": "榛果 (Hazelnut)",
        "object": "單顆榛果",
        "background": "純黑無反光背景（隨機角度擺放）",
        "angle": "正上方垂直俯拍",
        "defects": "裂痕 (crack)、割痕 (cut)、孔洞 (hole)、表面印記汙染 (print)",
    },
    "leather": {
        "emoji": "👜",
        "name": "皮革 (Leather)",
        "object": "皮革紋理表面",
        "background": "滿版材質（無額外背景）",
        "angle": "正上方微距垂直俯拍",
        "defects": "色斑 (color)、割痕 (cut)、摺痕 (fold)、殘膠 (glue)、刺孔 (poke)",
    },
    "metal_nut": {
        "emoji": "⚙️",
        "name": "金屬螺帽 (Metal Nut)",
        "object": "單顆金屬螺帽",
        "background": "純黑無反光背景",
        "angle": "正上方垂直俯拍",
        "defects": "彎曲變形 (bent)、色差／汙漬 (color)、翻面錯位 (flip)、刮痕 (scratch)",
    },
    "pill": {
        "emoji": "💊",
        "name": "藥丸 (Pill)",
        "object": "單顆斑點藥丸",
        "background": "純黑無反光背景",
        "angle": "正上方垂直俯拍",
        "defects": "色差 (color)、複合瑕疵 (combined)、汙染 (contamination)、裂痕 (crack)、壓印錯誤 (faulty_imprint)、藥丸類型錯誤 (pill_type)、刮痕 (scratch)",
    },
    "screw": {
        "emoji": "🔩",
        "name": "螺絲 (Screw)",
        "object": "單顆金屬螺絲",
        "background": "淺灰／白色平面背景（隨機角度擺放）",
        "angle": "正上方垂直俯拍",
        "defects": "前端變形 (manipulated_front)、螺頭刮痕 (scratch_head)、螺頸刮痕 (scratch_neck)、側面螺紋損傷 (thread_side)、頂部螺紋損傷 (thread_top)",
    },
    "tile": {
        "emoji": "🧱",
        "name": "磁磚 (Tile)",
        "object": "灰白紋理磁磚表面",
        "background": "滿版材質（無額外背景）",
        "angle": "正上方微距垂直俯拍",
        "defects": "裂痕 (crack)、膠條殘留 (glue_strip)、灰色筆跡／劃痕 (gray_stroke)、油汙 (oil)、表面粗糙 (rough)",
    },
    "toothbrush": {
        "emoji": "🪥",
        "name": "牙刷 (Toothbrush)",
        "object": "牙刷刷頭部位",
        "background": "純黑無反光背景",
        "angle": "正上方垂直俯拍（聚焦刷毛）",
        "defects": "刷毛瑕疵 (defective)",
    },
    "transistor": {
        "emoji": "🔌",
        "name": "電晶體 (Transistor)",
        "object": "三腳電子元件",
        "background": "深色工業治具／載台",
        "angle": "正上方垂直俯拍",
        "defects": "接腳彎曲 (bent_lead)、斷腳 (cut_lead)、外殼損壞 (damaged_case)、錯位／缺件 (misplaced)",
    },
    "wood": {
        "emoji": "🪵",
        "name": "木材 (Wood)",
        "object": "木紋板材表面",
        "background": "滿版材質（無額外背景）",
        "angle": "正上方微距垂直俯拍",
        "defects": "色斑 (color)、複合瑕疵 (combined)、孔洞 (hole)、液體汙漬 (liquid)、刮痕 (scratch)",
    },
}

st.sidebar.header("檢測設定")
selected_cat = st.sidebar.selectbox(
    "選擇檢測材質",
    options=list(CATEGORY_INFO.keys()),
    format_func=lambda k: f"{CATEGORY_INFO[k]['emoji']} {CATEGORY_INFO[k]['name']}",
)
info = CATEGORY_INFO[selected_cat]
defects_list = "\n".join(f"{i}. {d}" for i, d in enumerate(info["defects"].split("、"), 1))

st.sidebar.markdown("---")
st.sidebar.subheader("📷 訓練拍攝規格（防呆對照）")
st.sidebar.markdown(
    f"- **檢測內容**：{info['object']}\n"
    f"- **檢測背景**：{info['background']}\n"
    f"- **拍攝角度**：{info['angle']}\n\n"
    f"**檢測瑕疵細項**：\n{defects_list}"
)

st.title(f"{info['emoji']} {info['name']} 瑕疵檢測")
st.info(
    f"**訓練拍攝條件**：{info['object']} ｜ {info['angle']} ｜ {info['background']}\n\n"
    f"**涵蓋瑕疵分類**：\n{defects_list}"
)

@st.cache_resource
def load(category: str):
    calib_path = OUT / f'{category}_calibration.json'
    if category == 'bottle' and not calib_path.exists():
        calib_path = OUT / 'calibration.json'
    weight_path = OUT / f'{category}_ae.pt'

    cfg = json.loads(calib_path.read_text())
    model = Autoencoder()
    model.load_state_dict(torch.load(weight_path, map_location='cpu', weights_only=True))
    model.eval()
    return model, cfg

try:
    model, cfg = load(selected_cat)
except FileNotFoundError:
    st.error(f"找不到 {selected_cat} 的模型檔，請確認 artifacts/models/ 內有對應檔案。")
    st.stop()

f = st.file_uploader(f"上傳 {info['name']} 檢測圖片", type=['png', 'jpg', 'jpeg'])

if f:
    try:
        x = image_tensor(Image.open(f).convert('RGB'), cfg['image_size']).unsqueeze(0)
    except Exception:
        st.error("無法讀取這張圖片，請重新上傳。")
        st.stop()

    with torch.no_grad():
        recon = model(x)
        score, err = score_map(x, recon)

    value = score.item()
    threshold = cfg['threshold']
    is_anomaly = value > threshold

    if is_anomaly:
        st.error("## ❌ 不合格 (NG) — 偵測到潛在瑕疵")
    else:
        st.success("## ✅ 合格 (PASS) — 表面正常")

    col1, col2 = st.columns(2)
    col1.image(x[0].permute(1, 2, 0).numpy(), caption="待測原圖", use_container_width=True)
    col2.image(
        (err[0] / cfg['heatmap_max']).clamp(0, 1).numpy(),
        caption="瑕疵熱區標示（越亮代表異常機率越高）",
        use_container_width=True,
    )

    with st.expander("🔍 工程師檢視（異常分數、門檻與模型重建圖）"):
        m1, m2 = st.columns(2)
        m1.metric("異常分數 (Anomaly Score)", f"{value:.6f}")
        m2.metric("判定門檻 (Threshold)", f"{threshold:.6f}")
        st.image(recon[0].permute(1, 2, 0).numpy(), caption="模型重建圖 (Reconstruction)", width=260)
