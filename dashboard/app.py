"""Failure-monitor dashboard (task 07, Rasha): a real robot video with the risk rising and the alarm firing.

Run (project environment, from the project folder):
    1. the API, in one terminal:      uvicorn serving.api:app --port 8000      (after python serving/monitor.py once)
    2. the dashboard, in another:     streamlit run dashboard/app.py
"Made-up example" needs neither the API nor any data, so the page can be checked on a clean machine.

What it shows for a real-arm attempt (development data until the lockbox opens on Dec 1):
    - the top and front camera videos, played together;
    - the ML risk at each check (the frozen model: one check at 5 s; the held-out scores: 2, 4, 5, 6 and 8 s) with
      its alarm threshold (10% false alarms), filling in as the video plays; the best rule's alarms
      (R1, given the task) on the same timeline;
    - the alarm moment for each, and the true outcome when the video ends;
    - the sensors that raised the ML risk most (from the model itself); the heading says whether there was an alarm.
ML risk source: the deployed model through the API (readings streamed step by step, as the robot would), or the
evaluation's held-out scores (the model had never seen the attempt's policy). See dashboard/README.md.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import data as D  # noqa: E402

st.set_page_config(page_title="Robot failure monitor", layout="wide")


# ================================================================ the synced player (HTML + JS in the browser)
def player_html(info: dict, top: bytes | None, front: bytes | None) -> str:
    """Two videos, the risk timeline and the alarm banners, all driven by one clock (the top video, or a timer
    when there is no video)."""
    vid = {k: (f"data:video/mp4;base64,{base64.b64encode(v).decode()}" if v else "") for k, v in
           (("top", top), ("front", front))}
    payload = json.dumps({k: info[k] for k in ("ml", "rule", "ml_first_alarm", "rule_first_alarm", "seconds",
                                               "success", "ml_label", "rule_label")})
    videos = "".join(
        f'<div class="v"><div class="cap">{name} camera</div><video id="{k}" src="{vid[k]}" muted playsinline '
        f'preload="auto"></video></div>' if vid[k] else
        f'<div class="v"><div class="cap">{name} camera</div><div class="novid">no video for this attempt</div></div>'
        for k, name in (("top", "Top"), ("front", "Front")))
    return """
<style>
  body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#1f2328}
  #wrap{max-width:1200px}                          /* bounds the videos' and the chart's height: see HEIGHT */
  .row{display:flex;gap:10px}.v{flex:1;position:relative}.cap{font-size:12px;color:#57606a;margin:2px 0}
  video{width:100%;border-radius:6px;background:#000}
  .novid{height:200px;border:1px dashed #bbb;border-radius:6px;display:flex;align-items:center;justify-content:center;color:#888}
  .bar{display:flex;gap:8px;align-items:center;margin:8px 0}
  button{font-size:14px;padding:5px 12px;border-radius:6px;border:1px solid #d0d7de;background:#f6f8fa;cursor:pointer}
  #clock{font-variant-numeric:tabular-nums;font-size:14px;color:#57606a}
  .ban{display:none;padding:6px 10px;border-radius:6px;font-weight:600;font-size:14px}
  #mlban{background:#ffebe9;color:#a40e26;border:1px solid #ff818266}
  #ruleban{background:#fff8c5;color:#7d4e00;border:1px solid #d4a72c66}
  #outban{font-size:15px}
  .ok{background:#dafbe1;color:#116329;border:1px solid #4ac26b66}.bad{background:#ffebe9;color:#a40e26;border:1px solid #ff818266}
  #chart{display:block;width:100%;max-height:320px}
  svg text{font-size:13px;fill:#57606a}
</style>
<div id="wrap"><div class="row">""" + videos + """</div>
<div class="bar"><button id="play">&#9654; Play</button><button id="restart">&#8634; Restart</button>
  <span id="clock">0.0 s</span>
  <span id="mlban" class="ban"></span><span id="ruleban" class="ban"></span><span id="outban" class="ban"></span></div>
<svg id="chart" viewBox="0 0 700 255" preserveAspectRatio="xMinYMin meet"></svg></div>
<script>
const I = """ + payload + """;
const vTop = document.getElementById('top'), vFront = document.getElementById('front');
const T = Math.max(I.seconds, 8.5), W = 700, L = 52, R = 12, y0 = 28, y1 = 165, ry = 228;
const X = t => L + (W - L - R) * t / T, Y = r => y1 - (y1 - y0) * Math.max(0, Math.min(1, r));
const svg = document.getElementById('chart'), NS = 'http://www.w3.org/2000/svg';
function el(n, a, txt){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;svg.appendChild(e);return e;}
// axes
el('line',{x1:L,y1:y1,x2:W-R,y2:y1,stroke:'#d0d7de'}); el('line',{x1:L,y1:y0,x2:L,y2:y1,stroke:'#d0d7de'});
for (let s=0;s<=T;s+=2){el('line',{x1:X(s),y1:y1,x2:X(s),y2:y1+4,stroke:'#d0d7de'});el('text',{x:X(s)-6,y:y1+16},s+' s');}
el('text',{x:4,y:y0+4},'risk 1'); el('text',{x:4,y:y1},'0');
el('text',{x:L,y:12},I.ml_label);
if (T > 8) el('rect',{x:X(8),y:y0,width:X(T)-X(8),height:y1-y0,fill:'#f6f8fa'}), el('text',{x:X(8)+6,y:y1-8},'no checks after 8 s');
el('text',{x:4,y:ry+4},'rule'); el('text',{x:L,y:ry-14},I.rule_label);
el('line',{x1:L,y1:ry,x2:W-R,y2:ry,stroke:'#eaeef2'});
// ML points (hidden until their time), threshold ticks, rule markers
const mlPts = [], ruleMk = [];
let prev = null;
for (const c of I.ml){
  el('line',{x1:X(c.t)-14,y1:Y(c.threshold),x2:X(c.t)+14,y2:Y(c.threshold),stroke:'#a40e26','stroke-dasharray':'3,2'});
  const g = [];
  if (prev) g.push(el('line',{x1:X(prev.t),y1:Y(prev.risk),x2:X(c.t),y2:Y(c.risk),stroke:'#0969da','stroke-width':2,visibility:'hidden'}));
  g.push(el('circle',{cx:X(c.t),cy:Y(c.risk),r:6,fill:c.alarm?'#cf222e':'#0969da',visibility:'hidden'}));
  g.push(el('text',{x:X(c.t)-12,y:Y(c.risk)-10,visibility:'hidden'},c.risk.toFixed(2)));
  mlPts.push([c.t,g]); prev = c;
}
el('text',{x:W-R-250,y:12},'- - alarm threshold (10% false alarms)');
for (const c of I.rule){
  ruleMk.push([c.t, el('circle',{cx:X(c.t),cy:ry,r:7,fill:c.alarm?'#bf8700':'#fff',stroke:'#bf8700','stroke-width':2,visibility:'hidden'})]);
}
const cur = el('line',{x1:L,y1:y0-6,x2:L,y2:ry+10,stroke:'#1f2328','stroke-width':1.5});
// clock: the top video if there is one, else a timer
let t0 = null, tPaused = 0, running = false;
function now(){ if (vTop && vTop.src) return vTop.currentTime; return running ? tPaused + (performance.now()-t0)/1000 : tPaused; }
function show(id, txt, cls){const b=document.getElementById(id);b.textContent=txt;b.style.display='inline-block';if(cls)b.className='ban '+cls;}
function hide(id){document.getElementById(id).style.display='none';}
function draw(){
  const t = Math.min(now(), T);
  cur.setAttribute('x1',X(t)); cur.setAttribute('x2',X(t));
  document.getElementById('clock').textContent = t.toFixed(1)+' s';
  for (const [ct,g] of mlPts) for (const e of g) e.setAttribute('visibility', t >= ct ? 'visible':'hidden');
  for (const [ct,e] of ruleMk) e.setAttribute('visibility', t >= ct ? 'visible':'hidden');
  (I.ml_first_alarm!==null && t>=I.ml_first_alarm) ? show('mlban','ML alarm at '+I.ml_first_alarm+' s: stop the robot') : hide('mlban');
  (I.rule_first_alarm!==null && t>=I.rule_first_alarm) ? show('ruleban','Rule alarm at '+I.rule_first_alarm+' s') : hide('ruleban');
  const end = (vTop && vTop.src) ? vTop.ended || t >= I.seconds - 0.05 : t >= I.seconds;
  end ? show('outban', 'True outcome: ' + (I.success ? 'SUCCESS' : 'FAILURE'), I.success ? 'ok':'bad') : hide('outban');
  if (!(vTop && vTop.src) && running && t >= I.seconds){ running=false; tPaused=I.seconds; btn.innerHTML='&#9654; Play'; }
  requestAnimationFrame(draw);
}
const btn = document.getElementById('play');
btn.onclick = () => {
  if (vTop && vTop.src){
    if (vTop.paused){ vTop.play(); if(vFront&&vFront.src){vFront.currentTime=vTop.currentTime;vFront.play();} btn.innerHTML='&#10073;&#10073; Pause'; }
    else { vTop.pause(); if(vFront&&vFront.src) vFront.pause(); btn.innerHTML='&#9654; Play'; }
  } else {
    if (!running){ if (tPaused>=I.seconds) tPaused=0; t0=performance.now(); running=true; btn.innerHTML='&#10073;&#10073; Pause'; }
    else { tPaused=now(); running=false; btn.innerHTML='&#9654; Play'; }
  }
};
document.getElementById('restart').onclick = () => {
  if (vTop && vTop.src){ vTop.currentTime=0; if(vFront&&vFront.src) vFront.currentTime=0; }
  tPaused=0; t0=performance.now();
};
if (vTop && vTop.src){
  vTop.addEventListener('ended', () => { btn.innerHTML='&#9654; Play'; });
  setInterval(() => { if (vFront && vFront.src && Math.abs(vFront.currentTime-vTop.currentTime)>0.15) vFront.currentTime=vTop.currentTime; }, 500);
}
requestAnimationFrame(draw);
</script>"""


HEIGHT = {"video": 760, "none": 620}               # px: the player at its full width; narrower needs less


def sensors_heading(t_show: int | None, t_exp: int | None, alarmed: bool) -> str:
    """Says whether there was an alarm, and the check the table explains."""
    if t_show is None:
        return "Sensors behind the ML risk"
    if not alarmed:
        return f"Sensors that raised the risk most at {t_show} s (no alarm)"
    if t_show == t_exp:
        return f"Sensors behind the ML alarm at {t_show} s"
    return f"Sensors that raised the risk most at {t_show} s"


# ================================================================ page
st.title("Robot failure monitor")
st.caption("Early failure warnings for robot pick-and-place: the risk rises, the alarm fires, the robot can stop "
           "and try again.")

with st.sidebar:
    source = st.radio("Attempt", ["Real arm (SO-101)", "Made-up example"], index=0)
    api_url = st.text_input("API address", "http://127.0.0.1:8000")

if source == "Made-up example":
    info = D.made_up()
    info.update(ml_label="ML risk (made-up numbers)", rule_label="Best rule's alarms (made-up)")
    st.info("Made-up numbers to check the page. No data or API is used.")
    components.html(player_html(info, None, None), height=HEIGHT["none"], scrolling=True)
    st.subheader("Sensors behind the ML alarm (made-up)")
    st.dataframe(info["sensors"].rename(columns={"plain": "sensor", "push": "raised the risk by"}),
                 hide_index=True, use_container_width=True)
    st.stop()

A = D.attempts()
with st.sidebar:
    only_video = st.checkbox("Only attempts with downloaded videos", value=bool(A.videos.any()))
    pol = st.selectbox("Policy", ["all"] + sorted(A.policy.unique()))
    out = st.selectbox("Outcome", ["all", "failure", "success"])
    sel = A[(A.videos | (not only_video)) & ((A.policy == pol) | (pol == "all"))]
    if out != "all":
        sel = sel[sel.success == (out == "success")]
    if sel.empty:
        st.warning("No attempt matches. Download videos with scripts/download_data.py --videos, or untick the box.")
        st.stop()
    label = {r.episode: f"episode {r.episode} · {r.policy} · {r.seconds:.0f} s" for r in sel.itertuples()}
    ep = st.selectbox("Attempt", list(label), format_func=label.get)
    ml_source = st.radio("ML risk from", ["The API (deployed model)", "Held-out evaluation scores"], index=0)
    st.caption("The outcome is hidden until the video ends.")

row = A[A.episode == ep].iloc[0]
st.markdown(f"**Task:** {row.task} &nbsp;·&nbsp; **Policy:** {row.policy} &nbsp;·&nbsp; **Length:** {row.seconds:.1f} s")

ho = D.heldout(ep)
if ml_source.startswith("The API"):
    if D.api_health(api_url) is None:
        st.error(f"The API is not answering at {api_url}. Start it with `uvicorn serving.api:app --port 8000` "
                 "(after `python serving/monitor.py` once), or choose the held-out scores.")
        st.stop()
    with st.spinner("Streaming the attempt to the API, one step at a time..."):
        r = st.session_state.get(("api", ep, api_url)) or D.api_risk(ep, api_url)
        st.session_state[("api", ep, api_url)] = r
    ml, ml_first = r["checks"], r["first_alarm"]
    times = ", ".join(f"{c['t']:g}" for c in ml)
    ml_label = (f"ML risk, API (M3_gbt_grip, deployed; checked at {times} s)" if ml else
                "ML risk, API: the attempt ended before the model's check")
    st.caption(f"Sent {r['steps_sent']} steps to the API (20 per second of robot time); median round trip "
               f"{r['latency_ms_median']:.1f} ms. This is a development attempt: the deployed model was trained on "
               "development data that includes it, so its risk here is optimistic. The held-out scores are what "
               "the evaluation counts.")
else:
    ml, ml_first = ho["ml"], ho["ml_first_alarm"]
    ml_label = "ML risk, held out (M3_gbt_grip never saw this policy)"
    st.caption("Scores from the evaluation, where this attempt's policy was left out of training (unseen-policy "
               "folds), with that fold's 10%-false-alarm threshold.")

info = {"ml": ml, "rule": ho["rule"], "ml_first_alarm": ml_first, "rule_first_alarm": ho["rule_first_alarm"],
        "seconds": float(row.seconds), "success": bool(row.success), "ml_label": ml_label,
        "rule_label": "Best rule R1 (gripper fully shut, threshold per task), held out: filled = alarm"}
with st.spinner("Preparing the videos..."):
    top, front = (D.clip(ep, v) for v in ("top", "front"))
components.html(player_html(info, top.read_bytes() if top else None, front.read_bytes() if front else None),
                height=HEIGHT["video" if top else "none"], scrolling=True)

t_exp = int(ml_first) if ml_first is not None else max(c["t"] for c in ml) if ml else None
t_show = D.deployed_check(t_exp) if t_exp is not None else None
if t_show is not None and row.seconds < t_show:
    t_show = None
st.subheader(sensors_heading(t_show, t_exp, ml_first is not None))
if t_show is None:
    st.write("The attempt ended before the deployed model's check, so there is no risk to explain.")
else:
    t_exp = int(t_exp)
    if t_show != t_exp:
        why = f"at its own check ({t_show} s; the deployed model has no check at {t_exp} s)"
    else:
        why = f"at the alarm ({t_exp} s)" if ml_first is not None else f"at the last check ({t_exp} s; no alarm)"
    top_s = D.top_sensors(ep, t_show)
    note = "" if ml_source.startswith("The API") else (
        " The held-out fold models are not saved, so this explains the deployed model; "
        "its numbers can differ from the held-out risk above.")
    st.caption(f"The features that raised the deployed model's risk most {why}, from the model's own SHAP values "
               "(log-odds; larger = pushed harder towards 'failure')." + note)
    st.dataframe(top_s[["plain", "push", "value"]].rename(columns={"plain": "sensor", "push": "raised the risk by",
                                                                   "value": "value"}).round(3),
                 hide_index=True, use_container_width=True)

with st.expander("All checks for this attempt"):
    st.dataframe(pd.DataFrame([{"time (s)": c["t"], "ML risk": round(c["risk"], 3),
                                "ML threshold": round(c["threshold"], 3), "ML alarm": c["alarm"],
                                **({"calibrated probability": round(c["probability"], 3)}
                                   if c.get("probability") is not None else {})} for c in ml]), hide_index=True)
    if any(c.get("probability") is not None for c in ml):
        st.caption("The probability is calibrated on these robot policies, most of whose attempts fail; a factory "
                   "cell fails far less often.")
    st.dataframe(pd.DataFrame([{"time (s)": c["t"], "rule score": round(c["risk"], 3),
                                "rule threshold": round(c["threshold"], 3), "rule alarm": c["alarm"]}
                               for c in ho["rule"]]), hide_index=True)
