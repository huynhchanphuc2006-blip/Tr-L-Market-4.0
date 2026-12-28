from datetime import datetime, timezone, timedelta
import io
import numpy as np
import pandas as pd
import requests
import streamlit as st

VN_TZ = timezone(timedelta(hours=7))

st.set_page_config(
    page_title="VN Stock Fundamental & Investment Advisory",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json, text/plain, */*",
}

TOP_10_VN = ["HPG", "FPT", "MWG", "SSI", "MBB", "TCB", "STB", "VIC", "VHM", "VNM"]

DEFAULT_AUDITED_BCTC = pd.DataFrame(
    [
        {
            "ticker": "HPG",
            "audit_status": "Đã kiểm toán",
            "period": "BCTC năm kiểm toán",
            "price_vnd": np.nan,
            "eps_vnd": np.nan,
            "bvps_vnd": np.nan,
            "roe_pct": np.nan,
            "debt_to_equity": np.nan,
            "working_capital_vnd": np.nan,
            "target_pe": 12.0,
            "target_pb": 1.5,
        },
        {
            "ticker": "FPT",
            "audit_status": "Đã kiểm toán",
            "period": "BCTC năm kiểm toán",
            "price_vnd": np.nan,
            "eps_vnd": np.nan,
            "bvps_vnd": np.nan,
            "roe_pct": np.nan,
            "debt_to_equity": np.nan,
            "working_capital_vnd": np.nan,
            "target_pe": 20.0,
            "target_pb": 4.2,
        },
    ]
)

if "bctc_df" not in st.session_state:
    st.session_state.bctc_df = DEFAULT_AUDITED_BCTC.copy()


def now_vn() -> datetime:
    return datetime.now(VN_TZ)


@st.cache_data(ttl=30, show_spinner="Đang lấy giá thật từ nguồn thị trường...")
def fetch_vn_live_prices(tickers: list[str]) -> tuple[dict[str, dict], str]:
    prices: dict[str, dict] = {}
    errors: list[str] = []

    for tk in tickers:
        try:
            r = requests.get(
                "https://iboard-api.ssi.com.vn/statistics/company/stock-price",
                params={"symbol": tk},
                headers=HEADERS,
                timeout=5,
            )
            if r.status_code == 200:
                payload = r.json()
                data = payload.get("data") if isinstance(payload, dict) else None
                if isinstance(data, dict) and data.get("lastPrice"):
                    raw_px = float(data["lastPrice"])
                    px_vnd = raw_px * 1000.0 if 0 < raw_px < 1000 else raw_px
                    prices[tk] = {
                        "price_vnd": px_vnd,
                        "vol_last": float(data.get("lastVol") or data.get("totalVol") or 0.0),
                        "source": "SSI iBoard",
                    }
        except Exception as exc:
            errors.append(f"{tk}: {exc}")

    if prices:
        return prices, f"Đã lấy giá thật cho {len(prices)}/{len(tickers)} mã."
    return (
        {},
        f"Chưa kết nối được API giá trực tiếp ({errors[0] if errors else 'không có phản hồi'}). Bạn có thể nạp giá thật qua file CSV ở thanh bên trái.",
    )


def build_investment_advice(
    tk: str,
    price_info: dict | None,
    bctc_row: dict | None,
    min_roe: float,
    max_de: float,
    max_pe: float,
    capital_vnd: float,
    max_weight_pct: float,
) -> dict:
    row = bctc_row or {}
    audit_status = str(row.get("audit_status") or "Chưa xác nhận")
    period = str(row.get("period") or "Chưa rõ kỳ")

    raw_price = price_info.get("price_vnd") if price_info else row.get("price_vnd")
    price_vnd = pd.to_numeric(raw_price, errors="coerce")
    eps_vnd = pd.to_numeric(row.get("eps_vnd"), errors="coerce")
    bvps_vnd = pd.to_numeric(row.get("bvps_vnd"), errors="coerce")
    roe_pct = pd.to_numeric(row.get("roe_pct"), errors="coerce")
    de_ratio = pd.to_numeric(row.get("debt_to_equity"), errors="coerce")
    wc_vnd = pd.to_numeric(row.get("working_capital_vnd"), errors="coerce")
    t_pe = pd.to_numeric(row.get("target_pe"), errors="coerce")
    t_pb = pd.to_numeric(row.get("target_pb"), errors="coerce")

    has_price = pd.notna(price_vnd) and float(price_vnd) > 0
    has_bctc = pd.notna(eps_vnd) or pd.notna(bvps_vnd) or pd.notna(roe_pct)

    pe_curr = (
        float(price_vnd) / float(eps_vnd)
        if (has_price and pd.notna(eps_vnd) and float(eps_vnd) > 0)
        else np.nan
    )
    pb_curr = (
        float(price_vnd) / float(bvps_vnd)
        if (has_price and pd.notna(bvps_vnd) and float(bvps_vnd) > 0)
        else np.nan
    )

    val_list = []
    if pd.notna(eps_vnd) and float(eps_vnd) > 0 and pd.notna(t_pe) and float(t_pe) > 0:
        val_list.append(float(eps_vnd) * float(t_pe))
    if pd.notna(bvps_vnd) and float(bvps_vnd) > 0 and pd.notna(t_pb) and float(t_pb) > 0:
        val_list.append(float(bvps_vnd) * float(t_pb))

    fair_vnd = float(np.mean(val_list)) if val_list else np.nan
    upside_pct = (
        (fair_vnd - float(price_vnd)) / float(price_vnd) * 100.0
        if (has_price and pd.notna(fair_vnd) and float(price_vnd) > 0)
        else np.nan
    )

    reasons = []
    is_audited = ("kiểm toán" in audit_status.lower()) or ("soát xét" in audit_status.lower())

    if not is_audited and has_bctc:
        reasons.append(f"BCTC đang ở trạng thái '{audit_status}' — nên đối chiếu thêm báo cáo kiểm toán chính thức.")
    if pd.notna(roe_pct) and float(roe_pct) < min_roe:
        reasons.append(f"ROE {float(roe_pct):.1f}% thấp hơn ngưỡng {min_roe:.1f}%.")
    if pd.notna(de_ratio) and float(de_ratio) > max_de:
        reasons.append(f"Nợ/VCSH {float(de_ratio):.2f} cao hơn mức trần {max_de:.2f}.")
    if pd.notna(pe_curr) and float(pe_curr) > max_pe:
        reasons.append(f"P/E {float(pe_curr):.1f}x cao hơn ngưỡng {max_pe:.1f}x.")

    if not has_price and not has_bctc:
        advice = "CHƯA ĐỦ DỮ LIỆU ĐỂ KHUYẾN NGHỊ"
        color = "#9CA3AF"
        summary = "Chưa có đủ giá thật và số liệu BCTC kiểm toán cho mã này; không đưa ra khuyến nghị vội."
    elif pd.notna(upside_pct) and upside_pct >= 15.0 and is_audited and not reasons:
        advice = "GỢI Ý CÂN NHẮC MUA / TÍCH LŨY DẦN"
        color = "#10B981"
        summary = f"Số liệu từ báo cáo ({audit_status}) cho vùng định giá tham chiếu cao hơn giá hiện tại {upside_pct:+.1f}% và đạt các bộ lọc cơ bản."
    elif reasons or (pd.notna(upside_pct) and upside_pct < -10.0):
        advice = "THẬN TRỌNG / CHƯA NÊN GIẢI NGÂN MẠNH"
        color = "#EF4444"
        summary = "Có chỉ số tài chính, trạng thái kiểm toán hoặc mức định giá cần cân nhắc kỹ trước khi đầu tư."
    else:
        advice = "THEO DÕI THÊM"
        color = "#FACC15"
        summary = "Nền tảng ở mức trung tính hoặc thiếu một phần dữ liệu định giá; nên theo dõi thêm báo cáo và diễn biến giá."

    max_budget_vnd = capital_vnd * (max_weight_pct / 100.0)
    est_shares = int(max_budget_vnd // float(price_vnd)) if has_price else 0

    return {
        "ticker": tk,
        "source": price_info.get("source") if price_info else ("CSV BCTC" if has_bctc else "Chưa có dữ liệu"),
        "audit_status": audit_status,
        "period": period,
        "price_vnd": float(price_vnd) if has_price else np.nan,
        "eps_vnd": float(eps_vnd) if pd.notna(eps_vnd) else np.nan,
        "bvps_vnd": float(bvps_vnd) if pd.notna(bvps_vnd) else np.nan,
        "pe_curr": float(pe_curr) if pd.notna(pe_curr) else np.nan,
        "pb_curr": float(pb_curr) if pd.notna(pb_curr) else np.nan,
        "roe_pct": float(roe_pct) if pd.notna(roe_pct) else np.nan,
        "de_ratio": float(de_ratio) if pd.notna(de_ratio) else np.nan,
        "wc_vnd": float(wc_vnd) if pd.notna(wc_vnd) else np.nan,
        "fair_vnd": fair_vnd,
        "upside_pct": upside_pct,
        "advice": advice,
        "color": color,
        "summary": summary,
        "reasons": reasons,
        "max_budget_vnd": max_budget_vnd,
        "est_shares": est_shares,
    }


with st.sidebar:
    st.title("📈 Cố Vấn Cổ Phiếu VN")
    selected_tk = st.selectbox("1️⃣ Chọn mã cổ phiếu:", options=TOP_10_VN, index=0)

    st.markdown("#### 📥 Nạp BCTC Kiểm Toán / Giá Thật (.csv)")
    up_file = st.file_uploader("Tải file CSV BCTC kiểm toán & giá thật", type=["csv"])
    if up_file is not None:
        try:
            df_in = pd.read_csv(up_file)
            if "ticker" in df_in.columns:
                df_in["ticker"] = df_in["ticker"].astype(str).str.upper().str.strip()
                st.session_state.bctc_df = df_in
                st.success("Đã cập nhật dữ liệu từ file CSV.")
        except Exception as e:
            st.error(f"Lỗi đọc file CSV: {e}")

    if st.button("🔄 Tải lại giá thật qua requests", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("#### 🛡️ Bộ Lọc Chỉ Số & Kỷ Luật Vốn")
    min_roe = st.slider("ROE tối thiểu (%):", min_value=0.0, max_value=40.0, value=12.0, step=1.0)
    max_de = st.slider("Nợ / Vốn chủ tối đa:", min_value=0.2, max_value=10.0, value=2.5, step=0.1)
    max_pe = st.slider("P/E tối đa (lần):", min_value=5.0, max_value=50.0, value=20.0, step=1.0)
    capital_vnd = st.number_input("Tổng vốn danh mục (VND):", min_value=1_000_000.0, max_value=100_000_000_000.0, value=100_000_000.0, step=5_000_000.0)
    max_weight_pct = st.slider("Trần tỷ trọng / mã (%):", min_value=5.0, max_value=50.0, value=15.0, step=5.0)

st.title("📈 Nhận Định Đầu Tư Cổ Phiếu VN Từ Giá Thật & BCTC Kiểm Toán")
st.caption(f"Cập nhật: {now_vn().strftime('%H:%M:%S %d/%m/%Y (UTC+7)')}")

live_prices, net_msg = fetch_vn_live_prices(TOP_10_VN)
st.info(net_msg)

bctc_map = {
    str(r.get("ticker", "")).upper().strip(): r.to_dict()
    for _, r in st.session_state.bctc_df.iterrows()
    if str(r.get("ticker", "")).strip()
}

advices = {
    tk: build_investment_advice(
        tk=tk,
        price_info=live_prices.get(tk),
        bctc_row=bctc_map.get(tk),
        min_roe=min_roe,
        max_de=max_de,
        max_pe=max_pe,
        capital_vnd=capital_vnd,
        max_weight_pct=max_weight_pct,
    )
    for tk in TOP_10_VN
}

cur = advices[selected_tk]
p_txt = f"{cur['price_vnd']:,.0f} VND" if pd.notna(cur["price_vnd"]) else "Chưa có giá thật"
fv_txt = f"{cur['fair_vnd']:,.0f} VND" if pd.notna(cur["fair_vnd"]) else "Chưa đủ số liệu BCTC"
up_txt = f"{cur['upside_pct']:+.1f}%" if pd.notna(cur["upside_pct"]) else "---"
pe_txt = f"{cur['pe_curr']:.1f}x" if pd.notna(cur["pe_curr"]) else "---"
pb_txt = f"{cur['pb_curr']:.2f}x" if pd.notna(cur["pb_curr"]) else "---"
roe_txt = f"{cur['roe_pct']:.1f}%" if pd.notna(cur["roe_pct"]) else "---"
de_txt = f"{cur['de_ratio']:.2f}" if pd.notna(cur["de_ratio"]) else "---"

st.markdown(
    f"""
    <div style="background:#0D1117; border:1px solid #2B3340; border-left:5px solid {cur['color']}; border-radius:12px; padding:16px 20px; margin-bottom:14px;">
        <div style="font-size:18px; font-weight:700; color:{cur['color']};">{selected_tk} • {cur['advice']}</div>
        <div style="color:#9CA3AF; font-size:12.5px; margin-top:4px;">Nguồn giá: <b>{cur['source']}</b> • Kiểm định: <b>{cur['audit_status']}</b> ({cur['period']})</div>
        <div style="color:#E5E7EB; margin-top:8px;">{cur['summary']}</div>
        <div style="margin-top:10px; font-size:14px;">
            Giá hiện tại: <b>{p_txt}</b> &nbsp;|&nbsp;
            Định giá tham chiếu BCTC: <b>{fv_txt}</b> &nbsp;|&nbsp;
            Biên độ kỳ vọng: <b>{up_txt}</b> &nbsp;|&nbsp;
            Hạn mức tối đa ({max_weight_pct:.0f}%): <b>{cur['max_budget_vnd']:,.0f} VND</b> (~{cur['est_shares']:,} CP)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Giá thị trường", p_txt)
m2.metric("Định giá tham chiếu", fv_txt, delta=up_txt if up_txt != "---" else None)
m3.metric("P/E / P/B", f"{pe_txt} / {pb_txt}")
m4.metric("ROE / Nợ-VCSH", f"{roe_txt} / {de_txt}")

if cur["reasons"]:
    st.warning("⚠️ **Điểm cần lưu ý trước khi ra quyết định:** " + " • ".join(cur["reasons"]))

tab_overview, tab_editor = st.tabs(["📊 Bảng Nhận Định Top 10", "✍️ Nhập / Xuất BCTC Kiểm Toán"])

rows_out = []
for tk, item in advices.items():
    rows_out.append(
        {
            "Mã": tk,
            "Kiểm định": item["audit_status"],
            "Giá (VND)": f"{item['price_vnd']:,.0f}" if pd.notna(item["price_vnd"]) else "Chưa có",
            "EPS": f"{item['eps_vnd']:,.0f}" if pd.notna(item["eps_vnd"]) else "---",
            "BVPS": f"{item['bvps_vnd']:,.0f}" if pd.notna(item["bvps_vnd"]) else "---",
            "P/E": f"{item['pe_curr']:.1f}x" if pd.notna(item["pe_curr"]) else "---",
            "ROE": f"{item['roe_pct']:.1f}%" if pd.notna(item["roe_pct"]) else "---",
            "Định giá BCTC": f"{item['fair_vnd']:,.0f}" if pd.notna(item["fair_vnd"]) else "---",
            "Kỳ vọng %": f"{item['upside_pct']:+.1f}%" if pd.notna(item["upside_pct"]) else "---",
            "Nhận định": item["advice"],
        }
    )
df_out = pd.DataFrame(rows_out)

with tab_overview:
    st.dataframe(df_out, use_container_width=True, hide_index=True)

with tab_editor:
    st.caption("Cập nhật số liệu từ BCTC kiểm toán và giá thật (nếu API bị chặn mạng trên Cloud) rồi bấm Áp dụng.")
    edited_bctc = st.data_editor(st.session_state.bctc_df, use_container_width=True, num_rows="dynamic")
    if st.button("💾 Áp dụng dữ liệu BCTC"):
        st.session_state.bctc_df = edited_bctc
        st.rerun()

    buf = io.StringIO()
    st.session_state.bctc_df.to_csv(buf, index=False)
    st.download_button(
        "⬇️ Tải mẫu BCTC kiểm toán (.csv)",
        data=buf.getvalue().encode("utf-8-sig"),
        file_name="vn_audited_bctc_template.csv",
        mime="text/csv",
    )aa
