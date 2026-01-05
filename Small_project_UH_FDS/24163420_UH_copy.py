import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------- Settings -------------------
STUDENT_ID = "24163420"

BUS_TOTAL_2022   = 703_444_216
TRAM_TOTAL_2022  = 802_612_335
METRO_TOTAL_2022 = 1_025_314_200

MODE_TOTALS_2022 = {
    "Bus": BUS_TOTAL_2022,
    "Tram": TRAM_TOTAL_2022,
    "Metro": METRO_TOTAL_2022,
}
TOTAL_2022_ALL = sum(MODE_TOTALS_2022.values())

# ------------------- Load data -------------------
df2019 = pd.read_csv(r"C:\Users\lenovo\Downloads\2019data2.csv")
df2022 = pd.read_csv(r"C:\Users\lenovo\Downloads\2022data2.csv")

df2019["Date"] = pd.to_datetime(df2019["Date"])
df2022["Datetime"] = pd.to_datetime(df2022["Date and time"])
df2022["Date"] = df2022["Datetime"].dt.floor("D")


def safe_col(df, name):
    return df[name].fillna(0) if name in df.columns else 0


# -------- 2019 daily totals --------
df2019["Bus total"] = safe_col(df2019, "Bus pax number peak") + safe_col(
    df2019, "Bus pax number offpeak"
)
df2019["Tram total"] = safe_col(df2019, "Tram pax number peak") + safe_col(
    df2019, "Tram pax number offpeak"
)
df2019["Metro total"] = safe_col(df2019, "Metro pax number peak") + safe_col(
    df2019, "Metro pax number offpeak"
)
df2019["Total passengers"] = df2019[["Bus total", "Tram total", "Metro total"]].sum(
    axis=1
)

df2019_daily = df2019.sort_values("Date").copy()
df2019_daily["DayOfYear"] = df2019_daily["Date"].dt.dayofyear
df2019_daily["Weekday"] = df2019_daily["Date"].dt.dayofweek

# -------- 2022 daily totals (sample) --------
daily2022 = (
    df2022.groupby("Date")
    .size()
    .reset_index(name="Total passengers")
    .sort_values("Date")
)
daily2022["DayOfYear"] = daily2022["Date"].dt.dayofyear
daily2022["Weekday"] = daily2022["Date"].dt.dayofweek

# -------- Normalise to known 2022 totals --------
total2019 = df2019_daily["Total passengers"].sum()
total2022 = daily2022["Total passengers"].sum()
scale2019 = TOTAL_2022_ALL / total2019
scale2022 = TOTAL_2022_ALL / total2022

df2019_daily["Total_normalised"] = df2019_daily["Total passengers"] * scale2019
daily2022["Total_normalised"] = daily2022["Total passengers"] * scale2022


# -------- Fourier smoothing --------
def fourier_smooth(y, n_terms=8):
    y = np.asarray(y)
    n = len(y)
    F = np.fft.rfft(y)
    F_simplified = np.zeros_like(F)
    F_simplified[: min(n_terms, len(F))] = F[: min(n_terms, len(F))]
    return np.fft.irfft(F_simplified, n=n)


smooth2019 = fourier_smooth(df2019_daily["Total_normalised"].values)
smooth2022 = fourier_smooth(daily2022["Total_normalised"].values)

# =========================================================
# Figure 1 – Daily scatter + Fourier-smoothed curves
# =========================================================
plt.figure(figsize=(10, 6))

plt.scatter(
    df2019_daily["DayOfYear"],
    df2019_daily["Total_normalised"],
    s=10,
    alpha=0.6,
    color="navy",
    label="2019 daily (scatter)",
)
plt.scatter(
    daily2022["DayOfYear"],
    daily2022["Total_normalised"],
    s=10,
    alpha=0.6,
    color="darkorange",
    label="2022 daily (scatter)",
)
plt.plot(
    df2019_daily["DayOfYear"],
    smooth2019,
    color="navy",
    linewidth=2,
    label="2019 smoothed (Fourier, 8 terms)",
)
plt.plot(
    daily2022["DayOfYear"],
    smooth2022,
    color="darkorange",
    linewidth=2,
    label="2022 smoothed (Fourier, 8 terms)",
)

plt.xticks(
    [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 365],
    [
        "1 Jan",
        "1 Feb",
        "1 Mar",
        "1 Apr",
        "1 May",
        "1 Jun",
        "1 Jul",
        "1 Aug",
        "1 Sep",
        "1 Oct",
        "1 Nov",
        "1 Dec",
        "31 Dec",
    ],
    rotation=45,
)

plt.xlabel("Day of the year (1 = 1 Jan, 365 = 31 Dec)")
plt.ylabel("Total passengers per day")
plt.title("Figure 1: Daily public transport passengers (2019 vs 2022)")
plt.legend(fontsize=9)
plt.text(
    0.02,
    0.95,
    f"Student ID: {STUDENT_ID}",
    transform=plt.gca().transAxes,
    fontsize=9,
    va="top",
    ha="left",
)
plt.tight_layout()
plt.show()

# =========================================================
# Figure 2 – Average passengers per weekday + X,Y,Z
# =========================================================
weekday_order = list(range(7))
mean2019 = (
    df2019_daily.groupby("Weekday")["Total passengers"]
    .mean()
    .reindex(weekday_order)
)
mean2022 = (
    daily2022.groupby("Weekday")["Total passengers"]
    .mean()
    .reindex(weekday_order)
)

weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
x = np.arange(7)

df2022["Weekday"] = df2022["Date"].dt.dayofweek
weekend_data_2022 = df2022[df2022["Weekday"] >= 5]

total_mode_counts = df2022["Mode"].value_counts()
weekend_mode_counts = weekend_data_2022["Mode"].value_counts()

scale_factor = {
    mode: MODE_TOTALS_2022[mode] / total_mode_counts[mode]
    for mode in MODE_TOTALS_2022
}

X = weekend_mode_counts.get("Bus", 0) * scale_factor.get("Bus", 0)
Y = weekend_mode_counts.get("Tram", 0) * scale_factor.get("Tram", 0)
Z = weekend_mode_counts.get("Metro", 0) * scale_factor.get("Metro", 0)

width = 0.35
fig, ax1 = plt.subplots(figsize=(10, 6))

b1 = ax1.bar(x - width / 2, mean2019.values, width, color="seagreen", label="2019")
ax1.set_xticks(x, weekday_labels)
ax1.set_xlabel("Day of the week")
ax1.set_ylabel("Average passengers per day (2019)")

ax2 = ax1.twinx()
b2 = ax2.bar(x + width / 2, mean2022.values, width, color="gold", label="2022")
ax2.set_ylabel("Average passengers per day (2022)")

fig.suptitle("Figure 2: Average Passengers per Weekday (2019 vs 2022)", y=0.9)

info_text = f"Weekend journeys 2022 (scaled):\nX ≈ {X:,.0f}\nY ≈ {Y:,.0f}\nZ ≈ {Z:,.0f}"
ax2.text(0.02, 0.95, info_text, transform=ax2.transAxes, fontsize=9, va="top", ha="left")
ax2.text(
    0.98,
    0.86,
    f"Student ID: {STUDENT_ID}",
    transform=ax2.transAxes,
    fontsize=9,
    va="top",
    ha="right",
)

ax1.legend([b1, b2], ["2019", "2022"], loc="upper right")
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# =========================================================
# Figure 3 – Metro price vs distance (regression)
# =========================================================
metro_trips = df2022[df2022["Mode"] == "Metro"].copy()
x_dist = metro_trips["Distance"].values
y_price = metro_trips["Price"].values

m, c = np.polyfit(x_dist, y_price, 1)
x_line = np.linspace(x_dist.min(), x_dist.max(), 100)
y_line = m * x_line + c

plt.figure(figsize=(8, 6))
plt.scatter(x_dist, y_price, s=10, alpha=0.5, color="teal", label="Metro journeys (2022)")
plt.plot(x_line, y_line, color="crimson", linewidth=2, label="Linear fit")

plt.text(
    0.98,
    0.15,
    f"Price = {m:.3f} * Distance + {c:.3f}",
    transform=plt.gca().transAxes,
    fontsize=9,
    va="top",
    ha="right",
)
plt.legend(loc="upper right", bbox_to_anchor=(0.98, 0.30))
plt.text(
    0.98,
    0.05,
    f"Student ID: {STUDENT_ID}",
    transform=plt.gca().transAxes,
    fontsize=9,
    va="bottom",
    ha="right",
)

plt.xlabel("Distance (km)")
plt.ylabel("Price (Euro)")
plt.title("Figure 3: Metro price vs distance with linear regression (2022)")
plt.tight_layout()
plt.show()

# =========================================================
# Figure 4 – Total journeys by mode (2019 vs 2022)
# =========================================================
bus2019_total = df2019_daily["Bus total"].sum()
tram2019_total = df2019_daily["Tram total"].sum()
metro2019_total = df2019_daily["Metro total"].sum()

modes = ["Bus", "Tram", "Metro"]
tot2019 = [bus2019_total, tram2019_total, metro2019_total]
tot2022 = [BUS_TOTAL_2022, TRAM_TOTAL_2022, METRO_TOTAL_2022]

x_modes = np.arange(len(modes))
width = 0.35

plt.figure(figsize=(8, 6))
plt.bar(x_modes - width / 2, tot2019, width, color="steelblue", label="2019")
plt.bar(x_modes + width / 2, tot2022, width, color="lime", label="2022")
plt.xticks(x_modes, modes)
plt.xlabel("Mode of transport")
plt.ylabel("Total number of journeys (passenger journeys)")
plt.title("Figure 4: Total journeys by bus, tram and metro (2019 vs 2022)")
plt.legend(loc="upper left", bbox_to_anchor=(0.02, 0.95))
plt.text(
    0.02,
    0.98,
    f"Student ID = {STUDENT_ID}",
    transform=plt.gca().transAxes,
    fontsize=10,
    va="top",
    ha="left",
)
plt.tight_layout()
plt.show()
