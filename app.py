"""
Graphene Raman report: web front end for raman_wip.py.
Drop WITec .wip files, get the same PDF report and Excel file as the command line.
No AI and no external services: everything runs on this server.

Run locally:  streamlit run app.py

Developed by Yazan Sarhan, Technion (yazan.sarhan@campus.technion.ac.il)
"""
import io
import os
import re
import tempfile
import threading
import time
import zipfile

import streamlit as st

import raman_wip as rw

st.set_page_config(page_title="Graphene Raman report", layout="centered")


@st.cache_resource
def report_lock():
    """one report at a time per server (the analysis keeps some module-level state)"""
    return threading.Lock()


LOCK = report_lock()
LAYERS = [("substrate", "#d9d9d9"), ("1L", "#8fd0ff"), ("2L", "#2b8cd6"), ("3L", "#0d4f8f"), ("4L+", "#061f3d")]

st.markdown(
    """
    <style>
      .block-container {max-width: 760px; padding-top: 2.4rem;}
      .strip {display: flex; height: 8px; border-radius: 3px; overflow: hidden; margin: 0.4rem 0 0.2rem 0;}
      .strip div {flex: 1;}
      .strip-labels {display: flex; font-size: 0.75rem; color: #4a5a70; margin-bottom: 1.2rem;}
      .strip-labels div {flex: 1;}
      .muted {color: #4a5a70; font-size: 0.93rem; margin: 0;}
      .res {font-size: 0.92rem; margin: 0.1rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown("## Graphene Raman report")
st.markdown('<p class="muted">Drop the WITec .wip files of one measurement session. You get the full PDF '
            "report and an Excel file with every fitted value. Files are processed on this server only "
            "and deleted afterwards.</p>", unsafe_allow_html=True)
st.markdown('<div class="strip">' + "".join(f'<div style="background:{c}"></div>' for _, c in LAYERS) + "</div>"
            '<div class="strip-labels">' + "".join(f"<div>{n}</div>" for n, _ in LAYERS) + "</div>",
            unsafe_allow_html=True)

st.markdown("#### Sample")
c1, c2 = st.columns(2)
material = c1.selectbox("Material", ["Graphene"], disabled=True,
                        help="Only graphene is supported for now. MoS2, WS2 and hBN will be added later.")
substrate = c2.selectbox("Substrate", ["SiO2/Si"], disabled=True,
                         help="Only graphene transferred to SiO2/Si is supported for now.")
st.caption("Fixed to graphene on SiO2/Si for now. Other materials and substrates will be added here.")
st.info("Doping is reported as **hole concentration** (p-type graphene), the usual case for CVD graphene on "
        "SiO2/Si in air. Electron-doped (n-type) samples are not supported: their doping values would be wrong.")

files = st.file_uploader("WITec files (.wip)", type=["wip"], accept_multiple_files=True,
                         help="One file per device. Files of a few hundred MB are fine.")

names, use_singles = [], []
with st.expander("Report details", expanded=True):
    title = st.text_input("Title", value="Raman Spectroscopy of Graphene Devices")
    c1, c2 = st.columns([2, 1])
    authors = c1.text_input("Authors", placeholder="Name Surname, Name Surname")
    affiliation = c2.text_input("Affiliation", placeholder="Technion")
    if files:
        files = sorted(files, key=lambda f: f.name)
        st.caption("Device names (in this order in the report)")
        for k, f in enumerate(files, 1):
            c1, c2 = st.columns([3, 2])
            names.append(c1.text_input(f.name, value=f"Device {k}", key=f"dev_{f.name}"))
            use_singles.append(c2.checkbox("Include single spectra", value=True, key=f"sg_{f.name}",
                                           help="Untick to leave out test or focusing shots in this file"))
    maps = st.checkbox("Include area maps (a few minutes per map)", value=True)
    methods = st.checkbox("Include methods and equations pages", value=False)

if "result" not in st.session_state:
    st.session_state.result = None

go = st.button("Create report", type="primary", disabled=not files, use_container_width=True)

if go and files:
    st.session_state.result = None
    if not LOCK.acquire(blocking=False):
        st.warning("Another report is being created right now. Try again in a few minutes.")
    else:
        bar = st.progress(0.0, text="Saving files")
        t0 = time.time()

        def on_progress(frac, msg):
            el = time.time() - t0
            eta = f", about {max(1, round((el / frac - el) / 60))} min left" if 0.05 < frac < 0.99 else ""
            bar.progress(min(max(frac, 0.0), 1.0), text=f"{msg}{eta}")

        try:
            with tempfile.TemporaryDirectory() as tmp:
                paths = []
                for f in files:
                    p = os.path.join(tmp, re.sub(r"[^A-Za-z0-9_.-]", "_", f.name))
                    with open(p, "wb") as fh:
                        fh.write(f.getbuffer())
                    paths.append(p)
                out = os.path.join(tmp, "out")
                rw.PROGRESS = on_progress
                res = rw.run_report(paths, out, title=title, authors=authors, affiliation=affiliation,
                                    device_names=names, maps=maps, methods=methods, singles=use_singles,
                                    material=material, substrate=substrate)
                with open(res["pdf"], "rb") as fh:
                    pdf = fh.read()
                with open(res["xlsx"], "rb") as fh:
                    xlsx = fh.read()
                zbuf = io.BytesIO()
                with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
                    for fn in sorted(os.listdir(out)):
                        if fn.endswith(".png"):
                            z.write(os.path.join(out, fn), fn)
            st.session_state.result = dict(pdf=pdf, xlsx=xlsx, png=zbuf.getvalue(), results=res["results"],
                                           minutes=(time.time() - t0) / 60, title=title)
            bar.progress(1.0, text="Done")
        except Exception as e:
            bar.empty()
            st.error(f"The report could not be created: {e}")
        finally:
            rw.PROGRESS = None
            LOCK.release()

r = st.session_state.result
if r:
    st.success(f"Report ready in {r['minutes']:.1f} min.")
    base = re.sub(r"[^A-Za-z0-9]+", "_", r["title"]).strip("_") or "Raman_report"
    c1, c2, c3 = st.columns(3)
    c1.download_button("PDF report", r["pdf"], f"{base}.pdf", "application/pdf", use_container_width=True)
    c2.download_button("Excel data", r["xlsx"], f"{base}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)
    c3.download_button("Figures (zip)", r["png"], f"{base}_figures.zip", "application/zip",
                       use_container_width=True)
    st.markdown("#### Results")
    for dev, lines in r["results"].items():
        st.markdown(f"**{dev}**")
        for ln in lines:
            st.markdown(f'<p class="res">{ln}</p>', unsafe_allow_html=True)

st.markdown("---")
st.caption("Lorentzian fits, arPLS background, Si calibration, layer number from the 2D band and optical "
           "contrast, strain and doping with the 532 nm reference point of Gebeyehu et al. 2024 (slopes from Lee et al. 2012). No AI is used; the same file always gives "
           "the same report.")
st.markdown(
    '<p style="font-size:0.85rem;color:#061f3d;margin-top:0.8rem">'
    "Developed by <b>Yazan Sarhan</b>, Technion &nbsp;|&nbsp; "
    '<a href="mailto:yazan.sarhan@campus.technion.ac.il" style="color:#2b8cd6;text-decoration:none">'
    "yazan.sarhan@campus.technion.ac.il</a></p>",
    unsafe_allow_html=True,
)
