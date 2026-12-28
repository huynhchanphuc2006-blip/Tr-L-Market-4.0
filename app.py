from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import streamlit as st

VN_TZ = timezone(timedelta(hours=7))

st.set_page_config(
    page_title="Bước 1 — Tự Động Cập Nhật Giá Top 10",
    page_icon="🔄",
    layout="wide",
)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json, text/plain, */*",
}

# Top 10 mã có quy mô vốn lưu động & thanh khoản lớn tiêu biểu
TOP_10_LIQUID_WC = ["GAS", "VNM", "HPG", "FPT", "MWG", "SSI", "KDH", "MBB", "TCB", "STB"]


def now_vn_str() -> str:
    return datetime.now(VN_TZ).strftime("%H:%M:%S %d/%m/%Y (UTC+7)")


@st.cache_data(ttl=25, show_spinner=False)
def fetch_top10_prices(tickers: list[str], nonce: int) -> tuple[dict[str, dict], str]:
    _ = nonce
    results: dict[str, dict] = {}
    errors: list[str] = []

    with requests.Session() as sess:
        sess.headers.update(HEADERS)
        for tk in tickers:
            try:
                resp = sess.get(
                    "https://iboard-api.ssi.com.vn/statistics/company/stock-price",
                    params={"symbol": tk},
                    timeout=3.5,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    data = payload.get("data") if isinstance(payload, dict) else None
                    if isinstance(data, dict) and data.get("lastPrice") is not None:
                        raw_px = float(data["lastPrice"])
                        if raw_px > 0:
                            px_vnd = raw_px * 1000.0 if raw_px < 1000.0 else raw_px
                            vol = float(data.get("lastVol") or data.get("totalVol") or 0.0)
                            results[tk] = {
                                "price_vnd": px_vnd,
                                "vol": vol,
                                "gtgd_est": px_vnd * vol,
                                "source": "SSI iBoard",
                                "updated_at": now_vn_str(),
                            }
                            continue
                errors.append(f"{tk} (HTTP {resp.status_code})")
            except Exception as exc:
                errors.append(f"{tk} ({type(exc).__name__})")

    if results:
        msg = f"Đã cập nhật {len(results)}/{len(tickers)} mã lúc {now_vn_str()}."
        if errors:
            msg += f" ({len(errors)} mã chưa phản hồi ở lần quét này)."
        return results, msg

    return (
        {},
        f"Chưa lấy được giá trực tiếp lúc {now_vn_str()} ({errors[0] if errors else 'mất kết nối'}). Đang giữ giá gần nhất nếu có.",
    )


if "nonce" not in st.session_state:
    st.session_state.nonce = 0
if "price_memory" not in st.session_state:
    st.session_state.price_memory = {}

with st.sidebar:
    st.title("🔄 Cấu Hình Cập Nhật Giá")
    auto_on = st.toggle("Tự động cập nhật mỗi 30 giây", value=True)
    if st.button("⚡ Cập nhật ngay", use_container_width=True):
        st.session_state.nonce += 1
        st.cache_data.clear()
        st.rerun()


@st.fragment(run_every=30 if auto_on else None)
def price_board_fragment() -> None:
    st.title("🔄 Tự Động Cập Nhật Giá Top 10 Cổ Phiếu (Vốn Lưu Động & Thanh Khoản Lớn)")
    st.caption(f"Thời gian hệ thống: {now_vn_str()}")

    fresh, status_msg = fetch_top10_prices(TOP_10_LIQUID_WC, st.session_state.nonce)
    if fresh:
        st.session_state.price_memory.update(fresh)

    st.info(status_msg)

    rows = []
    for idx, tk in enumerate(TOP_10_LIQUID_WC, start=1):
        info = st.session_state.price_memory.get(tk)
        if info and pd.notna(info.get("price_vnd")):
            px = float(info["price_vnd"])
            vol = float(info.get("vol") or 0.0)
            gtgd = float(info.get("gtgd_est") or 0.0)
            rows.append(
                {
                    "STT": idx,
                    "Mã": tk,
                    "Giá hiện tại (VND)": f"{px:,.0f}",
                    "Khối lượng": f"{vol:,.0f}" if vol > 0 else "---",
                    "Giá trị GD ước tính (VND)": f"{gtgd:,.0f}" if gtgd > 0 else "---",
                    "Nguồn": info.get("source", "---"),
                    "Lần cập nhật": info.get("updated_at", "---"),
                }
            )
        else:
            rows.append(
                {
                    "STT": idx,
                    "Mã": tk,
                    "Giá hiện tại (VND)": "Chưa có",
                    "Khối lượng": "---",
                    "Giá trị GD ước tính (VND)": "---",
                    "Nguồn": "---",
                    "Lần cập nhật": "---",
                }
            )

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


price_board_fragment()
