import streamlit as st
import pandas as pd
import numpy as np
import ccxt
from datetime import datetime, timezone

st.set_page_config(page_title="AUREN AI TRADER", page_icon="◆", layout="wide")

st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#070707,#17130a);color:#f3e7c2}
h1,h2,h3 {color:#dfbd62!important}
div[data-testid="stMetric"] {background:#17140d;border:1px solid #80672e;padding:12px;border-radius:12px}
.goldline {height:2px;background:linear-gradient(90deg,#594313,#e5c66b,#594313);margin:8px 0 18px}
div.stButton>button {border:1px solid #b18b36;border-radius:9px}
</style>
""", unsafe_allow_html=True)

st.title("◆ AUREN AI TRADER")
st.caption("FINAL BUILD • CRYPTO MARKET SCANNER • PAPER-TRADING LAB")
st.markdown('<div class="goldline"></div>', unsafe_allow_html=True)
st.warning("نسخه آزمایشی و آموزشی است: فقط داده عمومی بازار را می‌خواند و بک‌تست/شبیه‌سازی انجام می‌دهد. سفارش واقعی ثبت نمی‌کند و نباید کلید API یا اطلاعات حساب صرافی وارد کنی.")

SYMBOLS = [
    "BTC/USDT","ETH/USDT","BNB/USDT","SOL/USDT","XRP/USDT",
    "ADA/USDT","DOGE/USDT","TRX/USDT","AVAX/USDT","LINK/USDT",
    "DOT/USDT","LTC/USDT","BCH/USDT","UNI/USDT","ATOM/USDT",
    "ETC/USDT","FIL/USDT","NEAR/USDT","APT/USDT","ARB/USDT"
]

@st.cache_data(ttl=60, show_spinner=False)
def get_data(symbol, timeframe, limit):
    ex = ccxt.binance({"enableRateLimit": True, "timeout": 20000})
    rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume"])
    df["time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.drop(columns=["timestamp"])

def indicators(src):
    d = src.copy()
    c = d.close
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["ema50"] = c.ewm(span=50, adjust=False).mean()
    d["ema100"] = c.ewm(span=100, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - 100/(1+rs)
    fast = c.ewm(span=12, adjust=False).mean()
    slow = c.ewm(span=26, adjust=False).mean()
    d["macd"] = fast - slow
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    d["vol_avg"] = d.volume.rolling(20).mean()
    d["atr"] = pd.concat([
        d.high-d.low,
        (d.high-c.shift()).abs(),
        (d.low-c.shift()).abs()
    ], axis=1).max(axis=1).rolling(14).mean()
    return d

def ensemble_signal(row):
    # Transparent rule-based ensemble, not a trained or predictive AI model.
    scores = []
    scores.append(1 if row.ema20 > row.ema50 else -1)
    scores.append(1 if row.close > row.ema100 else -1)
    scores.append(1 if row.macd > row.macd_signal else -1)
    scores.append(1 if 50 <= row.rsi <= 68 else (-1 if row.rsi < 40 or row.rsi > 75 else 0))
    vol_ok = pd.notna(row.vol_avg) and row.volume >= row.vol_avg
    scores.append(1 if vol_ok and row.close >= row.open else 0)
    score = int(sum(scores))
    if score >= 3:
        label = "روند مثبت / بررسی"
    elif score <= -3:
        label = "روند منفی"
    else:
        label = "خنثی / انتظار"
    return score, label

def backtest(df, cash_start, fee_pct, allocation_pct, stop_pct, target_pct):
    d = df.dropna(subset=["rsi","ema100","atr"]).reset_index(drop=True).copy()
    cash = float(cash_start)
    qty = 0.0
    entry_price = 0.0
    entry_fee = 0.0
    entry_time = None
    trades, equity_rows = [], []
    for i in range(1, len(d)):
        prev, cur = d.iloc[i-1], d.iloc[i]
        px = float(cur.open)
        score, _ = ensemble_signal(prev)
        exit_reason, exit_px = None, None

        if qty:
            stop_px = entry_price*(1-stop_pct/100) if stop_pct > 0 else None
            target_px = entry_price*(1+target_pct/100) if target_pct > 0 else None
            # Conservative OHLC assumption: stop wins if both barriers hit in one candle.
            if stop_px is not None and float(cur.low) <= stop_px:
                exit_reason, exit_px = "حد ضرر فرضی", stop_px
            elif target_px is not None and float(cur.high) >= target_px:
                exit_reason, exit_px = "هدف سود فرضی", target_px
            elif score <= -2:
                exit_reason, exit_px = "ضعیف‌شدن امتیاز", px

            if exit_reason:
                gross = qty*exit_px
                fee_out = gross*fee_pct/100
                cash += gross-fee_out
                pnl = (exit_px-entry_price)*qty-entry_fee-fee_out
                trades.append({"زمان ورود":entry_time,"زمان خروج":cur.time,
                               "قیمت ورود":entry_price,"قیمت خروج":exit_px,
                               "سود/زیان خالص":pnl,"دلیل خروج":exit_reason})
                qty, entry_price, entry_fee, entry_time = 0.0, 0.0, 0.0, None

        if qty == 0 and score >= 3 and 50 <= float(prev.rsi) <= 68:
            budget = min(cash, cash*allocation_pct/100)
            if budget > 0 and px > 0:
                qty = budget/(px*(1+fee_pct/100))
                entry_fee = qty*px*fee_pct/100
                cash -= qty*px+entry_fee
                entry_price, entry_time = px, cur.time

        equity_rows.append({"زمان":cur.time,"ارزش حساب":cash+qty*float(cur.close)})

    if qty and len(d):
        last = d.iloc[-1]
        exit_px = float(last.close)
        gross = qty*exit_px
        fee_out = gross*fee_pct/100
        cash += gross-fee_out
        pnl = (exit_px-entry_price)*qty-entry_fee-fee_out
        trades.append({"زمان ورود":entry_time,"زمان خروج":last.time,
                       "قیمت ورود":entry_price,"قیمت خروج":exit_px,
                       "سود/زیان خالص":pnl,"دلیل خروج":"پایان داده"})
        if equity_rows:
            equity_rows[-1]["ارزش حساب"] = cash

    tdf = pd.DataFrame(trades)
    edf = pd.DataFrame(equity_rows)
    final_value = float(edf["ارزش حساب"].iloc[-1]) if not edf.empty else float(cash_start)
    if not edf.empty:
        drawdown = (edf["ارزش حساب"]/edf["ارزش حساب"].cummax()-1)*100
        max_dd = float(drawdown.min())
    else:
        max_dd = 0.0
    wins = int((tdf["سود/زیان خالص"] > 0).sum()) if not tdf.empty else 0
    return tdf, edf, final_value, max_dd, wins

with st.sidebar:
    st.header("تنظیمات")
    page = st.radio("بخش", ["نمای کلی بازار","آزمایش استراتژی"])
    tf = st.selectbox("بازه زمانی", ["15m","1h","4h","1d"], index=1)
    chosen = st.multiselect("ارزهای اسکن", SYMBOLS, default=SYMBOLS[:10])
    bars = st.slider("تعداد کندل تاریخی", 150, 1000, 500, 50)
    st.divider()
    st.caption("داده‌ها از API عمومی Binance دریافت می‌شوند.")
    if st.button("پاک‌کردن کش و تازه‌سازی"):
        st.cache_data.clear()
        st.rerun()

if page == "نمای کلی بازار":
    st.subheader("اسکن چندعاملی بازار")
    st.write("امتیاز ترکیبی از EMA، روند بلندتر، MACD، RSI و حجم ساخته می‌شود. این موتور قانون‌محور است و مدل یادگیری ماشین یا پیش‌بینی قطعی نیست.")
    if not chosen:
        st.info("حداقل یک ارز انتخاب کن.")
        st.stop()
    results, failed, charts = [], [], {}
    bar = st.progress(0)
    for i, sym in enumerate(chosen):
        try:
            raw = get_data(sym, tf, bars)
            raw = raw.iloc[:-1]  # remove possibly incomplete candle
            d = indicators(raw)
            last = d.iloc[-1]
            score, label = ensemble_signal(last)
            results.append({"نماد":sym,"قیمت":float(last.close),"RSI":round(float(last.rsi),1),
                             "امتیاز":score,"ارزیابی":label,
                             "تغییر کندل آخر (%)":round((last.close/raw.iloc[-2].close-1)*100,2)})
            charts[sym] = d
        except Exception as exc:
            failed.append(f"{sym}: {str(exc)[:100]}")
        bar.progress((i+1)/len(chosen))
    bar.empty()
    if results:
        table = pd.DataFrame(results).sort_values("امتیاز", ascending=False)
        x,y,z = st.columns(3)
        x.metric("نمادهای موفق در دریافت داده",len(table))
        y.metric("ارزیابی مثبت",int((table["امتیاز"]>=3).sum()))
        z.metric("زمان بررسی UTC",datetime.now(timezone.utc).strftime("%H:%M:%S"))
        st.dataframe(table,use_container_width=True,hide_index=True)
        sym = st.selectbox("نمودار یک نماد",list(charts.keys()))
        cd = charts[sym].set_index("time")[["close","ema20","ema50","ema100"]]
        st.line_chart(cd,use_container_width=True)
    else:
        st.error("داده‌ای دریافت نشد؛ اتصال اینترنت یا محدودیت دسترسی به صرافی را بررسی کن.")
    if failed:
        with st.expander("خطاهای دریافت داده"):
            for msg in failed: st.write(msg)

else:
    st.subheader("بک‌تست و معاملات فرضی")
    st.write("سیگنال هر کندل کامل‌شده بررسی و در بازشدن کندل بعدی شبیه‌سازی می‌شود. کارمزد لحاظ می‌شود؛ لغزش قیمت و محدودیت نقدشوندگی به‌طور کامل مدل نشده‌اند.")
    sym = st.selectbox("نماد بک‌تست",SYMBOLS,index=0)
    initial = st.number_input("موجودی فرضی (USDT)",100.0,1000000.0,1000.0,100.0)
    fee = st.number_input("کارمزد هر سمت (%)",0.0,1.0,0.1,0.01)
    alloc = st.slider("درصد موجودی تخصیص‌یافته به هر معامله",1,50,10)
    stop = st.slider("حد ضرر فرضی (%)؛ صفر خاموش",0.0,20.0,3.0,0.5)
    target = st.slider("هدف سود فرضی (%)؛ صفر خاموش",0.0,40.0,6.0,0.5)
    if st.button("اجرای بک‌تست",type="primary"):
        try:
            with st.spinner("دریافت تاریخچه و اجرای آزمایش..."):
                raw = get_data(sym,tf,bars).iloc[:-1]
                data = indicators(raw)
                tdf,edf,final,dd,wins = backtest(data,initial,fee,alloc,stop,target)
                st.session_state["result"] = (sym,tf,initial,tdf,edf,final,dd,wins)
        except Exception as exc:
            st.error(f"خطا: {str(exc)[:200]}")
    if "result" in st.session_state:
        sym0,tf0,initial0,tdf,edf,final,dd,wins = st.session_state["result"]
        pnl = final-initial0
        count = len(tdf)
        a,b,c,d = st.columns(4)
        a.metric("ارزش نهایی فرضی",f"${final:,.2f}",f"{pnl/initial0*100:+.2f}%")
        b.metric("سود/زیان خالص",f"${pnl:,.2f}")
        c.metric("معاملات بسته‌شده",count)
        d.metric("بیشترین افت سرمایه",f"{dd:.2f}%")
        if count:
            st.metric("نرخ برد تاریخی",f"{wins/count*100:.1f}%")
            st.dataframe(tdf,use_container_width=True,hide_index=True)
            st.download_button("دانلود گزارش CSV",tdf.to_csv(index=False).encode("utf-8-sig"),
                               "auren_paper_trades.csv","text/csv")
        else:
            st.info("در بازه انتخابی معامله‌ای ایجاد نشده است.")
        if not edf.empty:
            st.line_chart(edf.set_index("زمان")["ارزش حساب"],use_container_width=True)

st.markdown('<div class="goldline"></div>',unsafe_allow_html=True)
st.caption("AUREN AI TRADER FINAL • Research and simulation only • No live order execution")
