"""Streamlit dashboard: replays a synthetic patient through the backend API.
Synthetic-data research prototype. Not a medical device."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="SAE early-warning prototype", layout="wide")
ROOT = Path(__file__).resolve().parents[1]
PATIENTS = [f"PT{n}" for n in range(2401, 2407)]
WINDOW, HORIZON_MIN = 72, 720

st.warning("SYNTHETIC DATA. Research prototype, not a medical device. The score is a simulated risk score for a "
           "simulated event. No diagnosis, medication or treatment advice.")
st.title("Simulated SAE early-warning replay")

ss = st.session_state
ss.setdefault("idx", {})
ss.setdefault("running", False)
ss.setdefault("last_pid", None)
ss.setdefault("reveal", False)
ss.setdefault("error", None)

api = st.sidebar.text_input("Backend URL", "http://127.0.0.1:8000").rstrip("/")
pid = st.sidebar.selectbox("Patient", PATIENTS)
speed = st.sidebar.select_slider("Speed (readings per second)", options=[1, 2, 5, 10, 20], value=1)
st.sidebar.caption("One reading = 5 simulated minutes.")
if ss.last_pid != pid:
    ss.running, ss.last_pid = False, pid
ss.idx.setdefault(pid, 0)


def call(method, path, **kw):
    try:
        return requests.request(method, api + path, timeout=5, **kw)
    except requests.exceptions.RequestException:
        st.error(f"Backend not reachable at {api}. Start it in another terminal: "
                 "python -m uvicorn backend.api:app --port 8000")
        st.stop()


@st.cache_data
def load(p):
    df = pd.read_csv(ROOT / "data" / "live" / f"synthetic_live_{p}.csv", dtype={"patient_id": "string"})
    return df, json.loads(df.to_json(orient="records"))


@st.cache_data
def onset_of(p):                      # read only for the retrospective review, never by the backend
    a = pd.read_csv(ROOT / "data" / "metadata" / "audit.csv", dtype={"patient_id": "string"}).set_index("patient_id")
    return int(a.loc[p, "onset_minute_or_zero"])


def fmt(m):
    m = int(m)
    return f"{m // 60} h {m % 60:02d} min"


def advance(n):
    recs = load(pid)[1]
    i = ss.idx[pid]
    for _ in range(n):
        if i >= len(recs):
            break
        r = call("POST", "/readings", json=recs[i])
        if r.status_code != 200:
            ss.running = False
            ss.error = f"Backend rejected reading {i + 1}: {r.json().get('detail', r.text)}"
            break
        i += 1
    ss.idx[pid] = i


def backend_received():
    r = call("GET", f"/patients/{pid}/status")
    return r.json()["readings_received"] if r.status_code == 200 else 0


def do_reset():
    call("POST", f"/patients/{pid}/reset")          # a 404 here just means the backend has not seen this patient
    ss.idx[pid], ss.running, ss.reveal, ss.error = 0, False, False, None


with st.sidebar.expander("Model information"):
    mi = call("GET", "/model/info").json()
    st.write(mi["model"])
    st.write(f"Validation: AP {mi['validation']['ap']:.3f}, AUROC {mi['validation']['auroc']:.3f}")
    lo, hi = mi["test"]["ap_95_interval"]
    st.write(f"Test: AP {mi['test']['ap']:.3f} (95% interval {lo:.3f} to {hi:.3f}), "
             f"AUROC {mi['test']['auroc']:.3f}, prevalence {mi['test']['prevalence']:.3f}")
    st.write(f"Alert rule: {mi['alert_policy']['consecutive']} consecutive scores at or above "
             f"{mi['alert_policy']['threshold']}, cooldown {mi['alert_policy']['cooldown_minutes']} min")
    st.caption(mi["disclaimer"])

recs_n = len(load(pid)[1])
finished = ss.idx[pid] >= recs_n
in_sync = backend_received() == ss.idx[pid]
if not in_sync:
    st.warning("The dashboard and the backend disagree about this patient (the backend was restarted, or another "
               "client posted readings). Press Reset patient.")
if ss.error:
    st.error(ss.error)

b1, b2, b3, b4 = st.columns(4)
if b1.button("Start / Resume", disabled=finished or not in_sync):
    ss.running = True
if b2.button("Pause"):
    ss.running = False
if b3.button("Skip warm-up", disabled=finished or not in_sync or ss.idx[pid] >= WINDOW - 1):
    advance(WINDOW - 1 - ss.idx[pid])
b4.button("Reset patient", on_click=do_reset)


def render():
    df, recs = load(pid)
    n = ss.idx[pid]
    if n == 0:
        st.info("Press Start / Resume. One reading arrives per second (5 simulated minutes).")
        return
    s = call("GET", f"/patients/{pid}/status").json()
    minute = int(df.minutes_since_sepsis.iloc[n - 1])
    done = n >= len(recs)
    revealed = bool(ss.reveal) and done

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Patient", pid)
    m2.metric("Simulated time since sepsis onset", fmt(minute))
    m3.metric("Readings in window", f"{s['readings_in_window']} / {WINDOW}")
    m4.metric("Simulated risk score", f"{s['latest_score']:.3f}" if s["ready"] and s["latest_score"] is not None
              else "not available yet")
    if not s["ready"]:
        st.progress(min(1.0, s["readings_in_window"] / WINDOW),
                    text=f"Building the 6-hour history: {s['readings_in_window']} of {WINDOW} readings. "
                         "No risk score is shown until the window is full.")
    else:
        st.caption(f"Alert rule: score at or above {s['threshold']} for 3 consecutive readings, at most one alert "
                   f"per hour. Currently {s['consecutive_above_threshold']} consecutive above the threshold.")
        al = s["alerts"]
        if al and al[-1] == s["simulated_minute"]:
            st.error(f"SIMULATED ALERT raised now ({fmt(al[-1])}).")
        elif al:
            st.info(f"Last simulated alert at {fmt(al[-1])} ({len(al)} so far).")

    hist = pd.DataFrame(call("GET", f"/patients/{pid}/history").json()["history"])
    fig = go.Figure()
    if len(hist):
        fig.add_scatter(x=hist.minute / 60, y=hist.score, mode="lines", name="risk score",
                        line=dict(color="#2874a6"))
        a = hist[hist.alert]
        if len(a):
            fig.add_scatter(x=a.minute / 60, y=a.score, mode="markers", name="alert",
                            marker=dict(color="#c0392b", size=11, symbol="x"))
    fig.add_hline(y=s["threshold"], line_dash="dash", line_color="gray", annotation_text="alert threshold")
    if revealed and onset_of(pid):
        t = onset_of(pid)
        fig.add_vrect(x0=(t - HORIZON_MIN) / 60, x1=t / 60, fillcolor="orange", opacity=0.15, line_width=0,
                      annotation_text="12 h before simulated onset")
        fig.add_vline(x=t / 60, line_color="#c0392b", annotation_text="simulated onset")
    fig.update_layout(title="Simulated risk score over time", xaxis_title="hours since sepsis onset",
                      yaxis_title="simulated risk score (0 to 1)", xaxis_range=[0, 36], yaxis_range=[0, 1],
                      height=330, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, key="score_chart")

    w = df.iloc[max(0, n - WINDOW): n]
    cols = [("heart_rate_bpm", "Heart rate (bpm)"), ("map_mmhg", "MAP (mmHg)"), ("spo2_pct", "SpO2 (%)"),
            ("eeg_alpha_delta_ratio", "EEG alpha/delta ratio"), ("eeg_spectral_entropy", "EEG spectral entropy"),
            ("ecg_rmssd_ms", "RMSSD (ms)")]
    sub = make_subplots(rows=2, cols=3, subplot_titles=[c[1] for c in cols])
    for k, (c, _) in enumerate(cols):
        sub.add_scatter(x=w.minutes_since_sepsis / 60, y=w[c], mode="lines", showlegend=False,
                        row=k // 3 + 1, col=k % 3 + 1)
    sub.update_layout(title="Last 6 hours of readings (hours since sepsis onset)", height=380,
                      margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(sub, key="signals_chart")
    
    ex = s.get("explanation")
    if s["ready"] and ex:
        st.subheader("Why this score? Contribution by signal group")
        c = ex["contributions"]
        fig_e = go.Figure(go.Bar(x=list(c.values()), y=list(c.keys()), orientation="h",
                                 marker_color=["#c0392b" if v > 0 else "#2874a6" for v in c.values()]))
        fig_e.update_layout(height=230, xaxis_title="contribution to the log-odds (right raises the score)",
                            margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_e, key="explain_chart")
        total = sum(c.values()) + ex["intercept"]
        st.caption(f"The four groups sum to {sum(c.values()):+.2f}. Adding the baseline {ex['intercept']:+.2f} gives "
                   f"log-odds {total:+.2f}, which is the score {s['latest_score']:.3f}. This shows how the simulated "
                   "model combined its inputs, not a medical cause.")
        st.write("Largest single contributions (mean72_ = six-hour mean): " +
                 "; ".join(f"{t['feature']} ({t['value']:+.2f})" for t in ex["top_features"]))

    last = df.iloc[n - 1]
    left, right = st.columns(2)
    left.subheader("Patient, treatment and laboratory values")
    left.table(pd.DataFrame({"value": [
        f"{int(last.age_years)} years", "male" if last.sex_male == 1 else "female", int(last.comorbidity_count),
        "on" if last.mechanical_ventilation == 1 else "off", f"{int(last.sedation_level_sim_0_3)} (simulated 0-3)",
        "on" if last.vasopressor_exposure == 1 else "off", f"{last.lactate_mmol_l} mmol/L",
        f"{last.glucose_mg_dl} mg/dL", f"{last.creatinine_mg_dl} mg/dL"]},
        index=["Age", "Sex", "Comorbidities", "Mechanical ventilation", "Sedation", "Vasopressor",
               "Lactate (carried value)", "Glucose (carried value)", "Creatinine (carried value)"]).astype(str))
    right.subheader("Latest vital signs and signal summaries")
    right.table(pd.DataFrame({"value": [
        f"{last.heart_rate_bpm} bpm", f"{last.sbp_mmhg} / {last.dbp_mmhg} mmHg", f"{last.map_mmhg} mmHg",
        f"{last.spo2_pct} %", f"{last.respiratory_rate_bpm} /min", f"{last.temperature_c} C",
        f"{last.eeg_delta_rel_power}", f"{last.eeg_mean_coherence}", f"{last.ecg_rmssd_ms} ms"]},
        index=["Heart rate", "Blood pressure", "MAP", "SpO2", "Respiratory rate", "Temperature",
               "EEG delta fraction", "EEG coherence", "RMSSD"]).astype(str))

    if done:
        st.subheader("Replay finished")
        st.checkbox("Reveal the simulated outcome (retrospective review)", key="reveal")
        if revealed:
            t, al = onset_of(pid), s["alerts"]
            if t == 0:
                st.success(f"No simulated event during follow-up. Alerts raised: {len(al)} (all of them false).")
            else:
                timely = [x for x in al if 0 < t - x <= HORIZON_MIN]
                early = [x for x in al if t - x > HORIZON_MIN]
                st.write(f"Simulated onset at {fmt(t)}. The replay ended {t - minute} minutes before it.")
                if timely:
                    st.success(f"First timely alert at {fmt(timely[0])}: lead time {(t - timely[0]) / 60:.1f} h.")
                else:
                    st.error("Missed event: no alert within the 12 hours before onset.")
                if early:
                    st.info(f"{len(early)} alert(s) came more than 12 h before onset "
                            "(counted as false under the strict rule).")


@st.fragment(run_every=1.0 if ss.running else None)
def live():
    if ss.running:
        advance(speed)
        if ss.idx[pid] >= recs_n or not ss.running:
            ss.running = False
            st.rerun()
    render()


live()