from datetime import datetime, timezone, timedelta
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
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://iboard.ssi.com.vn/",
}

TOP_10_LIQUID_WC = ["GAS", "VNM", "HPG", "FPT", "MWG", "SSI", "KDH", "MBB", "TCB", "STB"]


def now_vn_str() -> str:
    return datetime.now(VN_TZ).strftime("%H:%M:%S %d/%m/%Y (UTC+7)")


def _normalize_vnd(val: float) -> float:
    return val * 1000.0 if 0 < val < 1000.0 else val


def _try_fetch_one(sess: requests.Session, tk: str) -> dict | None:
    """Thử lần lượt các endpoint công khai cho 1 mã cổ phiếu; trả về dict hoặc None."""
    # 1. Thử endpoint SSI iBoard mới hơn (nếu có)
    candidates = [
        ("SSI iBoard v2", f"https://iboard-query.ssi.com.vn/stock/{tk}", None),
        ("Simplize API", f"https://api.simplize.vn/api/company/price-overview/{tk.lower()}", None),
        ("VNDirect DStock", "https://finfo-api.vndirect.com.vn/v4/stock_prices", {"q": f"code:{tk}", "size": 1}),
    ]

    for src_name, url, params in candidates:
        try:
            r = sess.get(url, params=params, timeout=4.0)
            if r.status_code != 200:
                continue
            payload = r.json()
            if not isinstance(payload, dict):
                continue

            # Parse Simplize dạng {"data": {"priceClose": ..., "volume": ...}}
            data = payload.get("data")
            if isinstance(data, dict):
                raw_px = data.get("priceClose") or data.get("lastPrice") or data.get("price")
                raw_vol = data.get("volume") or data.get("lastVol") or data.get("totalVolume") or 0.0
                if raw_px is not None and float(raw_px) > 0:
                    px = _normalize_vnd(float(raw_px))
                    vol = float(raw_vol or 0.0)
                    return {
                        "price_vnd": px,
                        "vol": vol,
                        "gtgd_est": px * vol,
                        "source": src_name,
                        "updated_at": now_vn_str(),
                    }

            # Parse VNDirect dạng {"data": [{"close": ..., "matchPrice": ..., "accumulatedVol": ...}]}
            if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                item = data[0]
                raw_px = item.get("matchPrice") or item.get("close") or item.get("adClose")
                raw_vol = item.get("accumulatedVol") or item.get("nmVolume") or 0.0
                if raw_px is not None and float(raw_px) > 0:
                    px = _normalize_vnd(float(raw_px))
                    vol = float(raw_vol or 0.0)
                    return {
                        "price_vnd": px,
                        "vol": vol,
                        "gtgd_est": px * vol,
                        "source": src_name,
                        "updated_at": now_vn_str(),
                    }
        except Exception:
            continue

    return None


@st.cache_data(ttl=25, show_spinner=False)
def fetch_top10_prices(tickers: list[str], nonce: int) -> tuple[dict[str, dict], str]:
    _ = nonce
    results: dict[str, dict] = {}
    missing: list[str] = []

    with requests.Session() as sess:
        sess.headers.update(HEADERS)
        for tk in tickers:
            info = _try_fetch_one(sess, tk)
            if info is not None:
                results[tk] = info
            else:
                missing.append(tk)

    if results:
        msg = f"Đã cập nhật {len(results)}/{len(tickers)} mã lúc {now_vn_str()}."
        if missing:
            msg += f" Chưa lấy được: {', '.join(missing)}."
        return results, msg

    return (
        {},
        f"Các endpoint công khai hiện chưa trả dữ liệu trực tiếp cho máy chủ lúc {now_vn_str()}. Đang giữ giá gần nhất nếu có.",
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
