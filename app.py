import simpy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import math

# -----------------------------
# Config
# -----------------------------
st.set_page_config(page_title="Simulasi Antrean Rumah Sakit", layout="wide")
plt.rcParams["figure.figsize"] = (10, 5)

DATA_PATH = "Hospital Data.csv"
REQUIRED_COLS = ["Patient Admission Date", "Patient Waittime"]

# -----------------------------
# Data helpers
# -----------------------------
@st.cache_data
def load_local_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def preprocess_real_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Kolom wajib tidak ditemukan: {missing}. Kolom tersedia: {list(df.columns)}")

    admission_raw = df["Patient Admission Date"].astype(str).str.strip()
    df["admission_dt"] = pd.to_datetime(admission_raw, dayfirst=True, errors="coerce")

    df = (
        df.dropna(subset=["admission_dt"])
          .sort_values("admission_dt")
          .reset_index(drop=True)
    )

    if len(df) < 3:
        raise ValueError("Data terlalu sedikit setelah parsing tanggal.")
    return df

def interarrival_per_day(df: pd.DataFrame, gap_cutoff_minutes: int) -> tuple[pd.Series, float, float]:
    """
    Interarrival dihitung per-hari agar tidak ikut loncatan antar-hari.
    Lalu dibuang gap > cutoff.
    """
    tmp = df.copy()
    tmp["date_only"] = tmp["admission_dt"].dt.date

    diffs = []
    for _, g in tmp.groupby("date_only"):
        g = g.sort_values("admission_dt")
        d = g["admission_dt"].diff().dt.total_seconds() / 60.0
        diffs.append(d)

    inter = pd.concat(diffs, ignore_index=True).dropna()
    inter = inter[(inter > 0) & np.isfinite(inter)]
    inter_clean = inter[inter <= gap_cutoff_minutes]

    if len(inter_clean) == 0:
        raise ValueError("Interarrival kosong setelah dibersihkan. Naikkan gap cutoff (mis. 480/720).")

    mean_inter = float(inter_clean.mean())
    lam_per_min = 1.0 / mean_inter
    return inter_clean, mean_inter, lam_per_min

def waittime_real(df: pd.DataFrame) -> pd.Series:
    w = pd.to_numeric(df["Patient Waittime"], errors="coerce").dropna()
    w = w[np.isfinite(w)]
    return w

# -----------------------------
# Distributions
# -----------------------------
def exp_interarrival(mean_minutes: float) -> float:
    lam = 1.0 / mean_minutes
    return random.expovariate(lam)

def uniform_service(min_minutes: float, max_minutes: float) -> float:
    return random.uniform(min_minutes, max_minutes)

# -----------------------------
# SimPy simulation (TA-14 compliant)
# - Generator kedatangan
# - Proses layanan: Datang -> Request -> Delay -> Release -> Pergi
# - Logging: arrival, start, finish, queue time
# - Utilization: time-weighted (lebih benar)
# - Warm-up: buang data sebelum warmup (untuk metrik/plot)
# -----------------------------
def run_sim(
    capacity: int,
    sim_time: int,
    seed: int,
    mean_interarrival: float,
    service_min: float,
    service_max: float,
    monitor_step: int = 1,
    warmup: int = 0,
):
    random.seed(seed)
    np.random.seed(seed)

    env = simpy.Environment()
    server = simpy.Resource(env, capacity=capacity)

    events = []
    monitor = []

    # time-weighted utilization
    busy_area = 0.0
    last_t = 0.0

    def patient(env, pid):
        arrival = env.now
        with server.request() as req:
            yield req
            start = env.now
            wait = start - arrival

            stime = uniform_service(service_min, service_max)
            yield env.timeout(stime)

            finish = env.now
            system_time = finish - arrival

        # Logging lengkap (sesuai TA-14)
        events.append({
            "patient_id": pid,
            "arrival_time": arrival,
            "start_service": start,
            "finish_time": finish,
            "waiting_time": wait,
            "service_time": stime,
            "system_time": system_time
        })

    def generator(env):
        i = 0
        while True:
            i += 1
            env.process(patient(env, f"Patient {i}"))
            yield env.timeout(exp_interarrival(mean_interarrival))

    def monitor_proc(env):
        nonlocal busy_area, last_t
        while True:
            now = env.now
            dt = now - last_t
            if dt > 0:
                busy_area += server.count * dt
                last_t = now

            monitor.append({
                "time": now,
                "queue_length": len(server.queue),
                "in_service": server.count,
            })
            yield env.timeout(monitor_step)

    env.process(generator(env))
    env.process(monitor_proc(env))
    env.run(until=sim_time)

    df_e = pd.DataFrame(events)
    df_m = pd.DataFrame(monitor)

    # Warm-up filter: pakai arrival_time untuk analisis antrian yang fair
    if warmup > 0 and len(df_e):
        df_e_m = df_e[df_e["arrival_time"] >= warmup].copy()
    else:
        df_e_m = df_e.copy()

    if warmup > 0 and len(df_m):
        df_m_m = df_m[df_m["time"] >= warmup].copy()
    else:
        df_m_m = df_m.copy()

    # time-weighted util over window [0, sim_time]
    avg_util_overall = busy_area / (server.capacity * sim_time) if server.capacity > 0 else np.nan

    # kalau pakai warm-up, hitung util approx dengan time-weighted juga (lebih rapi):
    # kita estimasi ulang dari monitor (time-weighted diskrit)
    if warmup > 0 and len(df_m_m) > 1 and server.capacity > 0:
        # reconstruct approximate busy_area after warmup from monitor samples
        t = df_m_m["time"].values
        in_service = df_m_m["in_service"].values
        area = 0.0
        for i in range(len(t) - 1):
            dt = t[i+1] - t[i]
            if dt > 0:
                area += in_service[i] * dt
        window = (t[-1] - t[0]) if (t[-1] - t[0]) > 0 else (sim_time - warmup)
        avg_util = area / (server.capacity * window) if window > 0 else np.nan
    else:
        avg_util = avg_util_overall

    metrics = {
        "capacity": capacity,
        "n_patients_served": int(len(df_e_m)),
        "avg_waiting_time": float(df_e_m["waiting_time"].mean()) if len(df_e_m) else np.nan,
        "max_waiting_time": float(df_e_m["waiting_time"].max()) if len(df_e_m) else np.nan,
        "avg_service_time": float(df_e_m["service_time"].mean()) if len(df_e_m) else np.nan,
        "avg_system_time": float(df_e_m["system_time"].mean()) if len(df_e_m) else np.nan,
        "avg_utilization": float(avg_util),
        "left_in_queue_end": int(len(server.queue)),
        "in_service_end": int(server.count),
    }
    return df_e, df_m, metrics, df_e_m, df_m_m

def run_replications(capacity: int, n_rep: int, base_seed: int, **kwargs) -> pd.DataFrame:
    rows = []
    for k in range(n_rep):
        _, _, met, _, _ = run_sim(capacity=capacity, seed=base_seed + k, **kwargs)
        rows.append(met)
    return pd.DataFrame(rows)

# -----------------------------
# UI
# -----------------------------
st.title("Simulasi Antrean Rumah Sakit (TA-14)")
st.caption("Output: ringkasan parameter, stabilitas (ρ), metrik utama, histogram waiting time, panjang antrean, replikasi.")

with st.sidebar:
    st.header("Sumber Parameter")
    source = st.radio(
        "Pilih sumber parameter",
        ["Asumsi TP (Eksponensial + Uniform)", "Dari dataset (Hospital Data.csv)"],
        index=0
    )

    st.divider()
    st.subheader("Parameter Kedatangan & Layanan")

    gap_cutoff = None
    if source.startswith("Asumsi"):
        mean_interarrival = st.selectbox("Mean interarrival (menit)", [5.0, 6.0, 7.0, 8.0, 10.0], index=1)
        service_min = st.selectbox("Service min (menit)", [10.0, 15.0, 20.0], index=1)
        service_max = st.selectbox("Service max (menit)", [25.0, 30.0, 35.0, 40.0], index=1)
    else:
        gap_cutoff = st.selectbox("Gap cutoff (menit) untuk bersihkan jeda panjang", [120, 240, 480, 720, 1440], index=1)
        service_min = st.selectbox("Service min (menit)", [10.0, 15.0, 20.0], index=1)
        service_max = st.selectbox("Service max (menit)", [25.0, 30.0, 35.0, 40.0], index=1)
        st.caption("Mean interarrival dihitung otomatis dari dataset (per-hari + cutoff).")

    if service_max <= service_min:
        st.error("Service max harus lebih besar dari service min.")
        st.stop()

    st.divider()
    st.subheader("Simulasi")
    sim_time = st.selectbox("Waktu simulasi (menit)", [1000, 2000, 3000, 5000, 10000], index=1)
    warmup = st.selectbox("Warm-up (menit)", [0, 200, 500, 1000], index=1)

    if warmup >= sim_time:
        st.error("Warm-up harus lebih kecil dari waktu simulasi.")
        st.stop()

    st.divider()
    st.subheader("Kapasitas (What-if)")
    cap_a = st.selectbox("Skenario A", [1, 2, 3, 4, 5, 6], index=0)
    cap_b = st.selectbox("Skenario B", [c for c in [1, 2, 3, 4, 5, 6] if c >= cap_a], index=0)

    st.divider()
    st.subheader("Replikasi (opsional)")
    do_rep = st.checkbox("Aktifkan replikasi", value=True)
    n_rep = st.selectbox("Jumlah replikasi", [5, 10, 20, 30], index=1, disabled=not do_rep)
    base_seed = st.selectbox("Base seed", [7, 21, 42, 99, 123, 2024], index=2)

    st.divider()
    run_btn = st.button("Jalankan Simulasi", type="primary")

# -----------------------------
# Main
# -----------------------------
if not run_btn:
    st.info("Atur parameter di sidebar lalu klik **Jalankan Simulasi**.")
    st.stop()

wait_real = None
inter_clean = None

if source.startswith("Dari dataset"):
    try:
        df_raw = load_local_csv(DATA_PATH)
        df_real = preprocess_real_data(df_raw)
        inter_clean, mean_interarrival, lam_per_min = interarrival_per_day(df_real, int(gap_cutoff))
        wait_real = waittime_real(df_real)
        st.info(f"Mode: Dataset (data dibaca: {df_real.shape[0]} baris)")
    except FileNotFoundError:
        st.error("File 'Hospital Data.csv' tidak ditemukan. Pastikan satu folder dengan app.py.")
        st.stop()
    except Exception as e:
        st.error(f"Error saat membaca dataset: {e}")
        st.stop()
else:
    lam_per_min = 1.0 / float(mean_interarrival)
    st.info("Mode: Asumsi TP (parameter tidak diambil dari dataset).")

# -----------------------------
# Ringkasan parameter + rho
# -----------------------------
mean_service = (service_min + service_max) / 2.0
arrival_rate = 1.0 / float(mean_interarrival)     # lambda per menit
mu_per_server = 1.0 / mean_service                # mu per menit per server
rho_A = arrival_rate / (cap_a * mu_per_server)
rho_B = arrival_rate / (cap_b * mu_per_server)
cap_min_stable = math.floor((arrival_rate / mu_per_server) + 0.999999)  # ceil w/o float issues

st.subheader("Ringkasan Parameter")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean interarrival (menit)", f"{mean_interarrival:.2f}")
c2.metric("Lambda (per menit)", f"{lam_per_min:.5f}")
c3.metric("Perkiraan kedatangan/jam", f"{lam_per_min*60:.2f}")
c4.metric("Service time (menit)", f"{service_min:.0f}–{service_max:.0f}")

st.subheader("Stabilitas Sistem (ρ)")
st.write(f"- Skenario A (cap={cap_a}): **ρ={rho_A:.2f}** → {'OVERLOAD' if rho_A >= 1 else 'Stabil'}")
st.write(f"- Skenario B (cap={cap_b}): **ρ={rho_B:.2f}** → {'OVERLOAD' if rho_B >= 1 else 'Stabil'}")
st.write(f"Kapasitas minimal agar stabil (ρ < 1) untuk parameter ini: **{cap_min_stable}**")

if rho_B >= 1:
    st.warning("Skenario B masih OVERLOAD. Ini bukan error—artinya sistem memang macet untuk parameter ini.")

# -----------------------------
# Run sims
# -----------------------------
st.subheader("Hasil Simulasi (Metrik Utama)")
with st.spinner("Menjalankan simulasi..."):
    dfA, monA, metA, dfA_eff, monA_eff = run_sim(
        capacity=int(cap_a),
        sim_time=int(sim_time),
        seed=int(base_seed),
        mean_interarrival=float(mean_interarrival),
        service_min=float(service_min),
        service_max=float(service_max),
        warmup=int(warmup),
    )
    dfB, monB, metB, dfB_eff, monB_eff = run_sim(
        capacity=int(cap_b),
        sim_time=int(sim_time),
        seed=int(base_seed),
        mean_interarrival=float(mean_interarrival),
        service_min=float(service_min),
        service_max=float(service_max),
        warmup=int(warmup),
    )

metrics_table = pd.DataFrame(
    [metA, metB],
    index=[f"Skenario A (cap={cap_a})", f"Skenario B (cap={cap_b})"]
)[["n_patients_served", "avg_waiting_time", "max_waiting_time", "avg_utilization", "left_in_queue_end"]]
st.dataframe(metrics_table, use_container_width=True)

# -----------------------------
# Histograms (pakai data setelah warm-up untuk lebih stabil)
# -----------------------------
st.subheader("Histogram Waiting Time (Simulasi)")
col1, col2 = st.columns(2)

with col1:
    fig = plt.figure()
    plt.hist(dfA_eff["waiting_time"] if len(dfA_eff) else dfA["waiting_time"], bins=30, edgecolor="black")
    plt.title(f"Skenario A (cap={cap_a})")
    plt.xlabel("Menit")
    plt.ylabel("Frekuensi")
    plt.grid(True)
    st.pyplot(fig)

with col2:
    fig = plt.figure()
    plt.hist(dfB_eff["waiting_time"] if len(dfB_eff) else dfB["waiting_time"], bins=30, edgecolor="black")
    plt.title(f"Skenario B (cap={cap_b})")
    plt.xlabel("Menit")
    plt.ylabel("Frekuensi")
    plt.grid(True)
    st.pyplot(fig)

if wait_real is not None and len(wait_real) > 0:
    st.subheader("Histogram Waiting Time (Data Nyata)")
    fig = plt.figure()
    plt.hist(wait_real, bins=30, edgecolor="black")
    plt.title("Data Nyata (Patient Waittime)")
    plt.xlabel("Menit")
    plt.ylabel("Frekuensi")
    plt.grid(True)
    st.pyplot(fig)

# -----------------------------
# Queue length vs time (gunakan monitor setelah warm-up)
# -----------------------------
st.subheader("Panjang Antrean vs Waktu")
col3, col4 = st.columns(2)

with col3:
    fig = plt.figure()
    mA = monA_eff if len(monA_eff) else monA
    plt.plot(mA["time"], mA["queue_length"])
    plt.title(f"Skenario A (cap={cap_a})")
    plt.xlabel("Menit")
    plt.ylabel("Queue length")
    plt.grid(True)
    st.pyplot(fig)

with col4:
    fig = plt.figure()
    mB = monB_eff if len(monB_eff) else monB
    plt.plot(mB["time"], mB["queue_length"])
    plt.title(f"Skenario B (cap={cap_b})")
    plt.xlabel("Menit")
    plt.ylabel("Queue length")
    plt.grid(True)
    st.pyplot(fig)

# -----------------------------
# (Opsional) Fitting interarrival jika mode dataset
# -----------------------------
if inter_clean is not None and len(inter_clean) > 10:
    st.subheader("Fitting Interarrival (Dataset) vs PDF Eksponensial")
    x = inter_clean.values
    fig = plt.figure()
    plt.hist(x, bins=30, density=True, edgecolor="black")
    plt.title("Interarrival: Data Nyata (clean) vs Eksponensial")
    plt.xlabel("Interarrival (menit)")
    plt.ylabel("Density")
    xs = np.linspace(0, max(1, np.percentile(x, 99)), 300)
    lam = 1.0 / float(mean_interarrival)
    pdf = lam * np.exp(-lam * xs)
    plt.plot(xs, pdf)
    plt.grid(True)
    st.pyplot(fig)

# -----------------------------
# (Opsional) Phase portrait: queue_length vs utilization approx (dari in_service)
# -----------------------------
st.subheader("Phase Portrait (Queue Length vs Utilization)")
col5, col6 = st.columns(2)

with col5:
    fig = plt.figure()
    mA = monA_eff if len(monA_eff) else monA
    utilA = (mA["in_service"] / float(cap_a)).clip(0, 1) if len(mA) else []
    plt.scatter(mA["queue_length"], utilA, s=8)
    plt.title(f"Skenario A (cap={cap_a})")
    plt.xlabel("Queue length")
    plt.ylabel("Utilization (approx)")
    plt.grid(True)
    st.pyplot(fig)

with col6:
    fig = plt.figure()
    mB = monB_eff if len(monB_eff) else monB
    utilB = (mB["in_service"] / float(cap_b)).clip(0, 1) if len(mB) else []
    plt.scatter(mB["queue_length"], utilB, s=8)
    plt.title(f"Skenario B (cap={cap_b})")
    plt.xlabel("Queue length")
    plt.ylabel("Utilization (approx)")
    plt.grid(True)
    st.pyplot(fig)

# -----------------------------
# Kesimpulan (kualitatif)
# -----------------------------
st.subheader("Kesimpulan Singkat")
avgA = float(metA["avg_waiting_time"]) if np.isfinite(metA["avg_waiting_time"]) else np.nan
avgB = float(metB["avg_waiting_time"]) if np.isfinite(metB["avg_waiting_time"]) else np.nan
delta = avgA - avgB if (np.isfinite(avgA) and np.isfinite(avgB)) else np.nan

st.write(f"- Rata-rata waiting time A: **{avgA:.2f} menit**" if np.isfinite(avgA) else "- Rata-rata waiting time A: **NaN**")
st.write(f"- Rata-rata waiting time B: **{avgB:.2f} menit**" if np.isfinite(avgB) else "- Rata-rata waiting time B: **NaN**")
st.write(f"- Penurunan rata-rata: **{delta:.2f} menit**" if np.isfinite(delta) else "- Penurunan rata-rata: **NaN**")

if rho_A >= 1 and rho_B >= 1:
    st.info("Keduanya masih overload. B lebih baik, tapi sistem tetap tidak stabil tanpa menaikkan kapasitas/ubah parameter.")
elif np.isfinite(delta) and delta > 5:
    st.success("Skenario B memberi penurunan waiting time cukup besar (layak dipertimbangkan jika biaya tambahan sebanding).")
else:
    st.info("Penurunan relatif kecil. Pertimbangkan perbaikan proses selain menambah kapasitas.")

# -----------------------------
# Replications (ringkas + mean/std)
# -----------------------------
if do_rep:
    st.subheader("Replikasi (Ringkas)")
    with st.spinner("Menjalankan replikasi..."):
        repA = run_replications(
            capacity=int(cap_a),
            n_rep=int(n_rep),
            base_seed=int(base_seed),
            sim_time=int(sim_time),
            mean_interarrival=float(mean_interarrival),
            service_min=float(service_min),
            service_max=float(service_max),
            warmup=int(warmup),
        )
        repB = run_replications(
            capacity=int(cap_b),
            n_rep=int(n_rep),
            base_seed=int(base_seed),
            sim_time=int(sim_time),
            mean_interarrival=float(mean_interarrival),
            service_min=float(service_min),
            service_max=float(service_max),
            warmup=int(warmup),
        )

    def summarize_rep(df: pd.DataFrame) -> pd.DataFrame:
        cols = ["avg_waiting_time", "avg_utilization", "left_in_queue_end"]
        return pd.DataFrame({
            "mean": df[cols].mean(),
            "std": df[cols].std(ddof=1),
        })

    sumA = summarize_rep(repA)
    sumB = summarize_rep(repB)

    out = pd.concat({"Skenario A": sumA, "Skenario B": sumB}, axis=0)
    st.dataframe(out, use_container_width=True)
