#!/usr/bin/env python3
"""Rebuild the report plots from the archived CSVs using Ghostscript."""
import csv
from math import log10, log2
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
OUTPUT = REPORT / "figures"
TRACK_COUNTS = (1000, 10000, 100000)
THREAD_COUNTS = (1, 2, 4, 8, 16, 32, 64, 128)


def read_csv(relative_path):
    with (ROOT / relative_path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def select(rows, **keys):
    return [row for row in rows if all(row[key] == str(value) for key, value in keys.items())]


def unique(rows, **keys):
    row, = select(rows, **keys)
    return row


class Plot:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.ps = [
            "%!PS-Adobe-3.0",
            f"<< /PageSize [{width} {height}] >> setpagedevice",
            "1 setlinejoin 1 setlinecap",
        ]

    def label(self, x, y, value, size=11, align="left", bold=False, gray=0.11):
        value = str(value).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        text = f"({value})"
        offset = {"left": "pop 0", "center": "-2 div", "right": "neg"}[align]
        font = "Helvetica-Bold" if bold else "Helvetica"
        self.ps.append(
            f"{gray} setgray /{font} findfont {size} scalefont setfont "
            f"{text} dup stringwidth pop {offset} {x} add {y} moveto show"
        )

    def line(self, points, gray=0.15, width=1.6, dash=()):
        (x, y), *tail = points
        pattern = " ".join(str(value) for value in dash)
        segments = " ".join(f"{px} {py} lineto" for px, py in tail)
        self.ps.append(f"{gray} setgray {width} setlinewidth [{pattern}] 0 setdash "
                       f"newpath {x} {y} moveto {segments} stroke [] 0 setdash")

    def rect(self, x, y, width, height, gray):
        self.ps.append(f"{gray} setgray {x} {y} {width} {height} rectfill")

    def point(self, x, y, shape="circle", gray=0.15):
        self.ps += ["0.99 setgray", f"newpath {x} {y} 3.2 0 360 arc fill", f"{gray} setgray"]
        if shape == "square":
            self.ps.append(f"{x-2.8} {y-2.8} 5.6 5.6 rectfill")
        elif shape == "triangle":
            self.ps.append(f"newpath {x} {y+3.7} moveto {x-3.5} {y-2.9} lineto "
                           f"{x+3.5} {y-2.9} lineto closepath fill")
        else:
            self.ps.append(f"newpath {x} {y} 2.55 0 360 arc fill")

    def save(self, name):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "figure.ps"
            source.write_text("\n".join([*self.ps, "showpage", "%%EOF", ""]), encoding="ascii")
            subprocess.run(["gs", "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pnggray",
                            "-dGraphicsAlphaBits=4", "-dTextAlphaBits=4", "-r180",
                            f"-sOutputFile={OUTPUT / name}", str(source)], check=True)


def draw_scaling(matcher):
    plot = Plot(590, 218)
    left, bottom, width, height = 55, 43, 343, 146
    x = lambda p: left + log2(p)*width/7
    y = lambda speed: bottom + log2(speed)*height/7
    for count in THREAD_COUNTS:
        plot.line([(left, y(count)), (left+width, y(count))], 0.82, .6)
        plot.label(left-9, y(count)-3, count, 9, "right")
        plot.label(x(count), bottom-15, count, 9, "center")
    plot.label(left, 198, "Speedup (x)", 11, bold=True)
    plot.label(left+width/2, 9, "OpenMP threads", 11, "center")
    plot.line([(x(1), y(1)), (x(128), y(128))], .55, 1.25, (5, 4))
    for mode, style, gray in (("global", "square", 0.35), ("components", "circle", 0.06)):
        field = f"{mode}_total_ms"
        data = [unique(matcher, tracks=100000, backend="cpu", threads=p) for p in THREAD_COUNTS]
        elapsed = [float(row[field]) for row in data]
        points = [(x(p), y(elapsed[0]/t)) for p,t in zip(THREAD_COUNTS, elapsed)]
        plot.line(points, gray, 1.8, (3, 2) if mode == "global" else ())
        for xx,yy in points:
            plot.point(xx,yy,style,gray)
    for j,(label,gray,dash,shape) in enumerate((
        ("Ideal T(1)/T(p) = p", .55, (5,4), None),
        ("CPU / global", .35, (3,2), "square"),
        ("CPU / components", .06, (), "circle"),
    )):
        pos=163-j*24
        plot.line([(435,pos),(464,pos)],gray,1.6,dash)
        if shape:
            plot.point(449,pos,shape,gray)
        plot.label(471,pos-3,label,10)
    plot.save("cpu-scaling.png")


def run_time_series(tuning, matcher, original):
    values = {name: [] for name in (
        "CPU 1 thread", "CPU best tested", "CUDA-thread hybrid",
        "Warp hybrid / global", "Warp hybrid / components", "Warp hybrid / final fixed split",
    )}
    for count in TRACK_COUNTS:
        cpu = select(tuning, tracks=count, backend="cpu")
        values["CPU 1 thread"].append(float(unique(cpu, threads=1, variant="components")["total_ms"]))
        values["CPU best tested"].append(min(float(r["total_ms"]) for r in cpu))
        values["CUDA-thread hybrid"].append(min(float(r["median_ms_per_frame"])
                                                 for r in select(original, tracks=count, backend="hybrid")))
        m = unique(matcher, tracks=count, backend="hybrid-warp", threads=1)
        values["Warp hybrid / global"].append(float(m["global_total_ms"]))
        values["Warp hybrid / components"].append(float(m["components_total_ms"]))
        final = unique(tuning, tracks=count, backend="hybrid-warp", threads=1, variant="combined")
        values["Warp hybrid / final fixed split"].append(float(final["total_ms"]))
    return values


def draw_sizes(series):
    plot=Plot(590,244)
    left,bottom,width,height=55,42,320,164
    lo,hi=log10(0.20),log10(1000)
    x=lambda n:left+width*(log10(n)-3)/2
    y=lambda t:bottom+height*(log10(t)-lo)/(hi-lo)
    for time in (0.3,1,3,10,30,100,300,1000):
        plot.line([(left,y(time)),(left+width,y(time))],.82,.65)
        plot.label(left-9,y(time)-3,time,9,"right")
    for count in TRACK_COUNTS:
        plot.label(x(count),bottom-15,f"{count:,}",10,"center")
    plot.label(left,219,"Median tracker time (ms/frame)",11,bold=True)
    plot.label(215,9,"Synthetic tracks",11,"center")
    styles=[
        (.54,(8,4),"triangle"),(.32,(3,3),"square"),(.48,(2,5),"circle"),
        (.24,(8,2,2,2),"triangle"),(.46,(1,3),"square"),(.04,(),"circle"),
    ]
    for j,((name,times),(gray,dash,shape)) in enumerate(zip(series.items(),styles)):
        points=[(x(size),y(time)) for size,time in zip(TRACK_COUNTS,times)]
        plot.line(points,gray,1.6,dash)
        for xx,yy in points:
            plot.point(xx,yy,shape,gray)
        pos=191-j*23
        plot.line([(396,pos),(425,pos)],gray,1.6,dash)
        plot.point(410,pos,shape,gray)
        plot.label(432,pos-3,name,10)
    plot.save("runtime-by-size.png")


def draw_phases(tuned_raw, trace_mean):
    final = select(tuned_raw, tracks=100000, backend="hybrid-warp", threads=1,
                   matcher_threads=64, recovery_sort=1, early_radius=1)
    ordered = sorted(final, key=lambda row: float(row["total_ms"]))
    median_row = ordered[len(ordered)//2]
    plot = Plot(590, 172)
    start, width = 49, 473
    scale = width / 20
    x = lambda time: start + scale*time
    app_phases = (
        ("Forecast", "forecast_ms", .57), ("Matching", "match_ms", .13),
        ("Update", "update_ms", .40), ("Management", "manage_ms", .73),
    )
    trace_phases = (
        ("Host remainder", "host_other_ms", .78), ("Host CUDA wait", "host_wait_only_ms", .46),
        ("H2D", "gpu_h2d_ms", .62), ("Kernels", "gpu_kernel_ms", .12),
        ("D2H", "gpu_d2h_ms", .32),
    )
    panels = (
        ("A. Unprofiled tracker stages (job 3618970)", median_row, app_phases, 125, 107, 2),
        ("B. Nsight Systems timeline (job 3625525)", trace_mean, trace_phases, 58, 18, 3),
    )
    for heading, row, phases, bar, legend, precision in panels:
        plot.label(start, bar+25, heading, 11, bold=True)
        for tick in (0, 5, 10, 15, 20):
            plot.line([(x(tick), bar-4), (x(tick), bar+18)], .72, .65)
        time = 0.0
        for index, (label, column, gray) in enumerate(phases):
            duration = float(row[column])
            plot.rect(x(time), bar, scale*duration, 16, gray)
            time += duration
            offset = start + index*112
            plot.rect(offset, legend-2, 11, 9, gray)
            plot.label(offset+16, legend-1, f"{label} {duration:.{precision}f}", 9)
        plot.label(580, bar+4, f"{time:.2f} ms", 10, "right", bold=True)
    for tick in (0, 5, 10, 15, 20):
        plot.label(x(tick), 41, tick, 9, "center")
    plot.label(532, 41, "ms/frame", 9)
    plot.save("final-frame-phases.png")


def main():
    OUTPUT.mkdir(exist_ok=True)
    matcher=read_csv("3617744/matcher/summary.csv")
    tuning=read_csv("3618970/tuning/summary.csv")
    original=read_csv("3610233/comparison/tracker_summary.csv")
    draw_scaling(matcher)
    series=run_time_series(tuning,matcher,original)
    draw_sizes(series)
    trace_mean = unique(read_csv("3625525/report-evidence/trace/mean.csv"), frame=30)
    draw_phases(read_csv("3618970/tuning/measurements.csv"), trace_mean)
    print("| Tracker curve | 1,000 | 10,000 | 100,000 |")
    print("|---|---:|---:|---:|")
    for name,times in series.items():
        print("| "+" | ".join([name,*(f"{time:.3f}" for time in times)])+" |")


if __name__ == "__main__":
    main()
