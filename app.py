from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import streamlit as st

VN_TZ = timezone(timedelta(hours=7))

st.set_page_config(
    page_title="VN Top 10 Liquidity & Working Capital — vnstock",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    div[data-testid="stMetric"] {
        background-color: #141920;
        border: 1px solid #2B3340;
        padding: 12px 16px;
        border-radius: 10px;
    }
    .overview-box {
        background-color: #090E16;
        border: 1px solid #1F2D42;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 14px;
        color: #E5E7EB;
        line-height: 1.75;
    }
    .verdict-card {
        background-color: #0D1117;
        border: 1px solid #2B3340;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Pool ứng viên cổ phiếu thanh khoản lớn trên thị trường Việt Nam để truy vấn & xếp hạng Top 10 động
CANDIDATE_POOL = [
    "HPG", "FPT", "MWG", "SSI", "VND", "MBB", "TCB", "STB", "VPB", "SHB",
    "VIC", "VHM", "VRE", "VNM", "MSN", "DGC", "DIG", "PDR", "NVL", "KDH",
]


def now_vn() -> datetime:
    return datetime.now(VN_TZ)


def _find_col(df: pd.DataFrame, keywords: list[str]) -> str | None:
    if df is None or df.empty:
        return None
    for col in df.columns:
        c_low = str(col).lower()
        if any(k in c_low for k in keywords):
            return col
    return None


@st.cache_data(ttl=120, show_spinner="Đang truy vấn dữ liệu thật từ vnstock...")
def load_vnstock_universe(tickers: list[str], source: str = "VCI") -> tuple[pd.DataFrame, str]:
    """Lấy giá, thanh khoản và BCTC thật từ vnstock (hỗ trợ cả lớp mới v4-v6 và fallback Vnstock)."""
    try:
        from vnstock import Quote, Finance  # type: ignore

        mode = "unified"
    except Exception:
        try:
            from vnstock import Vnstock  # type: ignore

            mode = "legacy"
        except Exception as e:
            return pd.DataFrame(), f"Chưa thể import `vnstock`: {e}"

    records = []
    errors = []

    for tk in tickers:
        last_price = np.nan
        avg_vol = np.nan
        liquidity_val = np.nan
        ca_val = np.nan
        cl_val = np.nan
        wc_val = np.nan
        eps_val = np.nan
        bvps_val = np.nan
        roe_val = np.nan

        try:
            if mode == "unified":
                q = Quote(symbol=tk, source=source)
                hist = q.history(length="30d", interval="1D")
            else:
                st_obj = Vnstock().stock(symbol=tk, source=source)
                hist = st_obj.quote.history(length="30d", interval="1D")

            if hist is not None and not hist.empty:
                c_col = _find_col(hist, ["close", "giá đóng cửa", "price"])
                v_col = _find_col(hist, ["volume", "khối lượng", "vol"])
                if c_col:
                    closes = pd.to_numeric(hist[c_col], errors="coerce").dropna()
                    if not closes.empty:
                        last_price = float(closes.iloc[-1])
                if v_col:
                    vols = pd.to_numeric(hist[v_col], errors="coerce").dropna()
                    if not vols.empty:
                        avg_vol = float(vols.tail(20).mean())
                        if pd.notna(last_price):
                            liquidity_val = float(avg_vol * last_price)
        except Exception as e:
            errors.append(f"{tk} quote: {e}")

        try:
            if mode == "unified":
                fin = Finance(symbol=tk, source=source)
                bs = fin.balance_sheet(period="quarter", lang="vi")
                ratios = fin.ratio(period="quarter", lang="vi")
            else:
                st_obj = Vnstock().stock(symbol=tk, source=source)
                bs = st_obj.finance.balance_sheet(period="quarter", lang="vi")
                ratios = st_obj.finance.ratio(period="quarter", lang="vi")

            if bs is not None and not bs.empty:
                r_bs = bs.iloc[0]
                ca_col = _find_col(bs, ["tài sản ngắn hạn", "current assets", "tổng tài sản ngắn hạn"])
                cl_col = _find_col(bs, ["nợ ngắn hạn", "current liabilities", "tổng nợ ngắn hạn"])
                if ca_col and pd.notna(r_bs.get(ca_col)):
                    ca_val = float(pd.to_numeric(r_bs.get(ca_col), errors="coerce"))
                if cl_col and pd.notna(r_bs.get(cl_col)):
                    cl_val = float(pd.to_numeric(r_bs.get(cl_col), errors="coerce"))
                if pd.notna(ca_val) and pd.notna(cl_val):
                    wc_val = ca_val - cl_val

            if ratios is not None and not ratios.empty:
                r_rt = ratios.iloc[0]
                eps_col = _find_col(ratios, ["eps"])
                bvps_col = _find_col(ratios, ["bvps", "giá trị sổ sách"])
                roe_col = _find_col(ratios, ["roe"])
                if eps_col and pd.notna(r_rt.get(eps_col)):
                    eps_val = float(pd.to_numeric(r_rt.get(eps_col), errors="coerce"))
                if bvps_col and pd.notna(r_rt.get(bvps_col)):
                    bvps_val = float(pd.to_numeric(r_rt.get(bvps_col), errors="coerce"))
                if roe_col and pd.notna(r_rt.get(roe_col)):
                    roe_val = float(pd.to_numeric(r_rt.get(roe_col), errors="coerce"))
        except Exception as e:
            errors.append(f"{tk} finance: {e}")

        records.append(
            {
                "ticker": tk,
                "price_vnd": last_price,
                "avg_vol_20d": avg_vol,
                "liquidity_vnd": liquidity_val,
                "current_assets": ca_val,
                "current_liabilities": cl_val,
                "working_capital": wc_val,
                "eps": eps_val,
                "bvps": bvps_val,
                "roe": roe_val,
            }
        )

    df_out = pd.DataFrame(records)
    msg = f"Đã truy vấn {len(records)} mã qua `vnstock` ({mode}, source={source})."
    if errors and df_out["price_vnd"].isna().all() and df_out["working_capital"].isna().all():
        msg += f" Chi tiết lỗi: {errors[0]}"
    return df_out, msg


with st.sidebar:
    st.title("📊 VN Top 10 vnstock")
    vn_source = st.selectbox("Nguồn dữ liệu vnstock:", options=["VCI", "KBS", "TCBS"], index=0)
    rank_metric = st.selectbox(
        "Tiêu chí xếp hạng Top 10:",
        options=[
            "Kết hợp (Thanh khoản + Vốn lưu động)",
            "Vốn lưu động lớn nhất",
            "Thanh khoản (GTGD 20 phiên) lớn nhất",
        ],
        index=0,
    )
    target_pe = st.number_input("P/E kỳ vọng định giá BCTC:", min_value=3.0, max_value=50.0, value=14.0, step=0.5)
    target_pb = st.number_input("P/B kỳ vọng định giá BCTC:", min_value=0.3, max_value=10.0, value=1.8, step=0.1)

    if st.button("🔄 Làm mới dữ liệu vnstock", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

st.title("📊 Top 10 Cổ Phiếu Thanh Khoản & Vốn Lưu Động Lớn Nhất (vnstock)")

df_raw, status_msg = load_vnstock_universe(CANDIDATE_POOL, source=vn_source)
ts_vn = now_vn().strftime("%H:%M:%S %d/%m/%Y (UTC+7)")

if df_raw.empty:
    st.error(f"⚠️ {status_msg} — Vui lòng cài/kiểm tra `vnstock` trong môi trường chạy.")
    st.stop()

# Chuẩn hóa điểm xếp hạng dựa trên dữ liệu thực tế có sẵn
wc_series = df_raw["working_capital"].fillna(0.0)
liq_series = df_raw["liquidity_vnd"].fillna(0.0)

wc_rank = wc_series.rank(pct=True, method="average")
liq_rank = liq_series.rank(pct=True, method="average")

if rank_metric == "Vốn lưu động lớn nhất":
    df_raw["score"] = wc_series
    df_ranked = df_raw.sort_values(by=["working_capital", "liquidity_vnd"], ascending=[False, False], na_position="last")
elif rank_metric == "Thanh khoản (GTGD 20 phiên) lớn nhất":
    df_raw["score"] = liq_series
    df_ranked = df_raw.sort_values(by=["liquidity_vnd", "working_capital"], ascending=[False, False], na_position="last")
else:
    df_raw["score"] = 0.5 * wc_rank + 0.5 * liq_rank
    df_ranked = df_raw.sort_values(by=["score", "working_capital", "liquidity_vnd"], ascending=[False, False, False], na_position="last")

top10 = df_ranked.head(10).copy().reset_index(drop=True)
top10.insert(0, "Hạng", range(1, len(top10) + 1))

# Tính định giá tham chiếu từ EPS & BVPS thật (nếu có)
fair_vals = []
upside_vals = []
pe_vals = []
pb_vals = []

for _, r in top10.iterrows():
    p = r["price_vnd"]
    eps = r["eps"]
    bvps = r["bvps"]

    pe_curr = (p / eps) if (pd.notna(p) and pd.notna(eps) and eps > 0) else np.nan
    pb_curr = (p / bvps) if (pd.notna(p) and pd.notna(bvps) and bvps > 0) else np.nan

    cands = []
    if pd.notna(eps) and eps > 0:
        cands.append(eps * target_pe)
    if pd.notna(bvps) and bvps > 0:
        cands.append(bvps * target_pb)

    fv = float(np.mean(cands)) if cands else np.nan
    up = ((fv - p) / p * 100.0) if (pd.notna(fv) and pd.notna(p) and p > 0) else np.nan

    pe_vals.append(pe_curr)
    pb_vals.append(pb_curr)
    fair_vals.append(fv)
    upside_vals.append(up)

top10["pe_curr"] = pe_vals
top10["pb_curr"] = pb_vals
top10["fair_value"] = fair_vals
top10["upside_pct"] = upside_vals

valid_wc_cnt = int(top10["working_capital"].notna().sum())
valid_liq_cnt = int(top10["liquidity_vnd"].notna().sum())
valid_px_cnt = int(top10["price_vnd"].notna().sum())

st.markdown(
    f"""
    <div class="overview-box">
        <div style="display:flex; justify-content:space-between; flex-wrap:wrap; border-bottom:1px solid #1E293B; padding-bottom:6px; margin-bottom:8px;">
            <span style="font-size:16px; font-weight:700; color:#38BDF8;">BỨC TRANH TOP 10 CỔ PHIẾU (VNSTOCK)</span>
            <span style="color:#9CA3AF; font-size:12px;">Cập nhật: <b>{ts_vn}</b> • Tiêu chí: <b>{rank_metric}</b></span>
        </div>
        <div>
            • Trạng thái kết nối: <b>{status_msg}</b><br>
            • Độ phủ dữ liệu thật trong Top 10: Giá <b>{valid_px_cnt}/10</b> • Thanh khoản 20 phiên <b>{valid_liq_cnt}/10</b> • Vốn lưu động BCTC <b>{valid_wc_cnt}/10</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

selected_tk = st.selectbox("Chọn mã trong Top 10 để xem chi tiết BCTC & định giá:", options=top10["ticker"].tolist(), index=0)
cur = top10[top10["ticker"] == selected_tk].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Giá khớp lệnh gần nhất", f"{cur['price_vnd']:,.0f}" if pd.notna(cur["price_vnd"]) else "Chưa có")
c2.metric("Vốn lưu động (TSNH - NNH)", f"{cur['working_capital']:,.0f}" if pd.notna(cur["working_capital"]) else "Chưa có")
c3.metric("GTGD TB 20 phiên", f"{cur['liquidity_vnd']:,.0f}" if pd.notna(cur["liquidity_vnd"]) else "Chưa có")
c4.metric(
    "Định giá tham chiếu BCTC",
    f"{cur['fair_value']:,.0f}" if pd.notna(cur["fair_value"]) else "Chưa có",
    delta=f"{cur['upside_pct']:+.1f}%" if pd.notna(cur["upside_pct"]) else None,
)

st.markdown(
    f"""
    <div class="verdict-card">
        <b>Chi tiết chỉ số thật — {cur['ticker']} (Hạng #{int(cur['Hạng'])} Top 10):</b><br>
        • EPS: <b>{f"{cur['eps']:,.0f}" if pd.notna(cur['eps']) else "Chưa có"}</b> &nbsp;|&nbsp;
        BVPS: <b>{f"{cur['bvps']:,.0f}" if pd.notna(cur['bvps']) else "Chưa có"}</b> &nbsp;|&nbsp;
        ROE: <b>{f"{cur['roe']:.1f}%" if pd.notna(cur['roe']) else "Chưa có"}</b><br>
        • P/E hiện tại: <b>{f"{cur['pe_curr']:.1f}x" if pd.notna(cur['pe_curr']) else "Chưa có"}</b> &nbsp;|&nbsp;
        P/B hiện tại: <b>{f"{cur['pb_curr']:.2f}x" if pd.notna(cur['pb_curr']) else "Chưa có"}</b> &nbsp;|&nbsp;
        Tài sản ngắn hạn / Nợ ngắn hạn: <b>{f"{cur['current_assets']:,.0f}" if pd.notna(cur['current_assets']) else "---"} / {f"{cur['current_liabilities']:,.0f}" if pd.notna(cur['current_liabilities']) else "---"}</b>
    </div>
    """,
    unsafe_allow_html=True,
)

display_df = pd.DataFrame(
    {
        "Hạng": top10["Hạng"],
        "Mã": top10["ticker"],
        "Giá": top10["price_vnd"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "Chưa có"),
        "GTGD TB 20P": top10["liquidity_vnd"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "Chưa có"),
        "Vốn lưu động": top10["working_capital"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "Chưa có"),
        "EPS": top10["eps"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "Chưa có"),
        "BVPS": top10["bvps"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "Chưa có"),
        "ROE": top10["roe"].apply(lambda x: f"{x:.1f}%" if pd.notna(x) else "Chưa có"),
        "Định giá BCTC": top10["fair_value"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "Chưa có"),
        "Kỳ vọng %": top10["upside_pct"].apply(lambda x: f"{x:+.1f}%" if pd.notna(x) else "Chưa có"),
    }
)

st.dataframe(display_df, use_container_width=True, hide_index=True)

st.download_button(
    "⬇️ Xuất bảng Top 10 vnstock (.csv)",
    data=display_df.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"vn_top10_vnstock_{now_vn().strftime('%Y%m%d_%H%M%S')}.csv",
    mime="text/csv",
)
