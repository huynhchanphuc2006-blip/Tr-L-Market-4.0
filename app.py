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

# Top 10 mã thanh khoản & vốn lưu động lớn tiêu biểu để theo dõi
TOP_10_VN = ["HPG", "FPT", "MWG", "SSI", "MBB", "TCB", "STB", "VIC", "VHM", "VNM"]

# Bảng BCTC mẫu có cột trạng thái kiểm toán (người dùng nạp file CSV BCTC kiểm toán thật để đối chiếu)
DEFAULT_AUDITED_BCTC = pd.DataFrame(
    [
        {
            "ticker": "HPG",
            "audit_status": "Đã kiểm toán",
            "period": "BCTC năm kiểm toán",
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
    """Lấy giá & khối lượng thật qua requests từ các nguồn dữ liệu thị trường công khai."""
    prices: dict[str, dict] = {}
    errors: list[str] = []

    # Thử nguồn dữ liệu thị trường công khai qua requests (ví dụ SSI / CafeF / nguồn tương thích)
    for tk in tickers:
        got = False
        # Nguồn 1: SSI FastConnect / market snapshot công khai nếu có thể truy cập
        try:
            r = requests.get(
                f"https://iboard-api.ssi.com.vn/statistics/company/stock-price",
                params={"symbol": tk},
                headers=HEADERS,
                timeout=5,
            )
            if r.status_code == 200:
                payload = r.json()
                data = payload.get("data") if isinstance(payload, dict) else None
                if isinstance(data, dict) and data.get("lastPrice"):
                    prices[tk] = {
                        "price_vnd": float(data["lastPrice"]) * (1000.0 if float(data["lastPrice"]) < 1000 else 1.0),
                        "vol_last": float(data.get("lastVol") or data.get("totalVol") or 0.0),
                        "source": "SSI iBoard",
                    }
                    got = True
        except Exception as exc:
            errors.append(f"{tk} (SSI): {exc}")

        if got:
            continue

        # Nguồn 2: CafeF dữ liệu mã cổ phiếu nếu khả dụng
        try:
            r2 = requests.get(
                f"https://cafef.vn/du-lieu/hose/{tk.lower()}.chn",
                headers=HEADERS,
                timeout=5,
            )
            if r2.status_code == 200 and r2.text:
                # Chỉ đánh dấu đã kết nối thành công nếu có dữ liệu; không tự suy đoán nếu cấu trúc đổi
                errors.append(f"{tk} (CafeF): cần parser HTML/JSON riêng theo mã")
        except Exception as exc:
            errors.append(f"{tk} (CafeF): {exc}")

    if prices:
        return prices, f"Đã lấy giá thật cho {len(prices)}/{len(tickers)} mã."
    return {}, f"Chưa kết nối được API giá trực tiếp trên môi trường này ({errors[0] if errors else 'không có phản hồi'}). Bạn có thể nạp giá thật qua file CSV ở thanh bên trái."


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

    price_vnd = pd.to_numeric(price_info.get("price_vnd") if price_info else row.get("price_vnd"), errors="coerce")
    eps_vnd = pd.to_numeric(row.get("eps_vnd"), errors="coerce")
    bvps_vnd = pd.to_numeric(row.get("bvps_vnd"), errors="coerce")
    roe_pct = pd.to_numeric(row.get("roe_pct"), errors="coerce")
    de_ratio = pd.to_numeric(row.get("debt_to_equity"), errors="coerce")
    wc_vnd = pd.to_numeric(row.get("working_capital_vnd"), errors="coerce")
    t_pe = pd.to_numeric(row.get("target_pe"), errors="coerce")
    t_pb = pd.to_numeric(row.get("target_pb"), errors="coerce")

    has_price = pd.notna(price_vnd) and float(price_vnd) > 0
    has_bctc = pd.notna(eps_vnd) or pd.notna(bvps_vnd) or pd.notna(roe_pct)

    pe_curr = (float(price_vnd) / float(eps_vnd)) if (has_price and pd.notna(eps_vnd) and float(eps_vnd) > 0) else np.nan
    pb_curr = (float(price_vnd) / float(bvps_vnd)) if (has_price and pd.notna(bvps_vnd) and float(bvps_vnd) > 0) else np.nan

    val_list = []
    if pd.notna(eps_vnd) and float(eps_vnd) > 0 and pd.notna(t_pe) and float(t_pe) > 0:
        val_list.append(float(eps_vnd) * float(t_pe))
    if pd.notna(bvps_vnd) and float(bvps_vnd) > 0 and pd.notna(t_pb) and float(t_pb) > 0:
        val_list.append(float(bvps_vnd) * float(t_pb))

    fair_vnd = float(np.mean(val_list)) if val_list else np.nan
    upside_pct = ((fair_vnd - float(price_vnd)) / float(price_vnd) * 100.0) if (has_price and pd.notna(fair_vnd) and float(price_vnd) > 0) else np.nan

    reasons = []
    is_audited = "kiểm toán" in audit_status.lower() or "soát xét" in audit_status.lower()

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
        "fair_vnd": fair_
