"""Time the benchmark programs on the benchmark inputs and check that their barcodes agree.

Each workload (input, homology dimension, threshold) is run once as a warm-up and then REPS
times, rotating the order of the programs in every round. Every run goes through bench/bin/timer,
which reports wall time, user time and peak resident memory. The barcodes of all programs must
agree with that of the first program as float32 values, and repeated runs of a program must give
the same barcode; otherwise the run stops.

A program given as NAME@T is bench/bin/NAME run with --threads T. On Linux every run is pinned: a
run without @T to one CPU, a run with T threads to the first T CPUs of BENCH_CPUS (a
comma-separated list; default: the CPUs the runner may use, in increasing order). Programs with
more threads than CPUs are left out.

With --count, the counting builds (bench/bin/<program>-count, where they exist) are run once per
workload, untimed, and the counters that they print ("WORK {...}" lines) are recorded.

Results go to OUT (default bench/results/<UTC time>-<host>):
  metadata.json  date, host, CPU, OS, compiler, flags, commit, input and binary checksums
  raw.json       every timed run
  summary.md     median wall time and peak memory per workload and program, the speed-up of
                 the programs run with several numbers of threads, and the work
  summary.csv    the same medians, one row per workload and program
  work.json      the work of the counting builds
  barcodes.json  the barcode of every workload (the same for all programs); with --digests, for
                 every workload the number of bars and the SHA-256 of json.dumps of the barcode

The programs are called as
  PROGRAM --format binary --dim DIM [--threshold T] INPUT

A workload is [input, dimension, threshold] for the distance matrix data/INPUT.bin, or
[input, dimension, threshold, "point-cloud"] for the point cloud data/INPUT.txt, which is run
only by the programs that read point clouds without a distance matrix (upstream Ripser and
ripser-forest-sparse). A fifth entry lists programs that cannot run the workload. The first
program that runs a workload is the reference for its barcode.

Usage: python3 -I bench/run.py --programs a,b,c --workloads FILE [--reps N] [--out DIR]
                               [--bin DIR] [--data DIR] [--count] [--digests] [--timeout SECONDS]
       python3 -I bench/run.py --summarize DIR   (rewrite summary.md and summary.csv of a run)
"""
import argparse, datetime, hashlib, json, os, platform, re, socket, statistics, struct, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--programs')
parser.add_argument('--summarize', metavar='DIR', help='only rewrite the summaries of an earlier run')
parser.add_argument('--workloads')
parser.add_argument('--reps', type=int, default=5)
parser.add_argument('--out')
parser.add_argument('--bin', default=str(root / 'bench/bin'))
parser.add_argument('--data', default=str(root / 'bench/data'))
parser.add_argument('--count', action='store_true')
parser.add_argument('--digests', action='store_true',
                    help='barcodes.json with the number of bars and a SHA-256 per workload, not the bars')
parser.add_argument('--timeout', type=float, default=float(os.environ.get('BENCH_TIMEOUT', 900)))
args = parser.parse_args()


def write_summaries(out_dir):
    metadata = json.loads((out_dir / 'metadata.json').read_text())
    rows = json.loads((out_dir / 'raw.json').read_text())
    work = json.loads((out_dir / 'work.json').read_text()) if (out_dir / 'work.json').exists() else {}
    programs = list(metadata['programs'])
    summary = []
    for w in dict.fromkeys(r['workload'] for r in rows):
        for program in programs:
            sample = [r for r in rows if r['workload'] == w and r['program'] == program]
            if sample:
                summary.append(dict(workload=w, program=program,
                                    wall=statistics.median(r['wall'] for r in sample),
                                    rss_mib=statistics.median(r['rss_kib'] for r in sample) / 1024))
    with open(out_dir / 'summary.csv', 'w') as f:
        f.write('workload,program,median_wall_s,median_peak_rss_mib\n')
        for s in summary:
            f.write(f'{s["workload"]},{s["program"]},{s["wall"]:.4f},{s["rss_mib"]:.1f}\n')
    with open(out_dir / 'summary.md', 'w') as f:
        f.write(f'# Benchmark {metadata["date"]}\n\n{metadata["cpu"]}, {metadata["os"]}, commit '
                f'{metadata["commit"]}{" (dirty)" if metadata["dirty"] else ""}; median of '
                f'{metadata["reps"]} runs after one warm-up, pinned to CPU {metadata["pinned_cpu"]}'
                + (f'; NAME@T is NAME with T threads, pinned to the first T of the CPUs '
                   f'{metadata["cpus"]}' if any('@' in p for p in programs) else '') + '.\n\n')
        for title, key, fmt in (('Median wall time (s)', 'wall', '{:.4f}'),
                                ('Median peak memory (MiB)', 'rss_mib', '{:.1f}')):
            f.write(f'## {title}\n\n| workload | ' + ' | '.join(programs) + ' |\n'
                    + '|---' * (len(programs) + 1) + '|\n')
            for w in dict.fromkeys(s['workload'] for s in summary):
                values = {s['program']: s[key] for s in summary if s['workload'] == w}
                f.write(f'| {w} | ' + ' | '.join(fmt.format(values[p]) if p in values else ''
                                                for p in programs) + ' |\n')
            f.write('\n')
        threaded = dict.fromkeys(p.split('@')[0] for p in programs if '@' in p)
        for base in threaded:
            counts = sorted(int(p.split('@')[1]) for p in programs if p.split('@')[0] == base and '@' in p)
            if 1 not in counts:
                continue
            user = {(r['workload'], r['program']): [] for r in rows}
            for r in rows:
                user[r['workload'], r['program']].append(r['user'])
            f.write(f'## {base}: speed-up over one thread, and processor time relative to one thread\n\n'
                    '| workload | ' + ' | '.join(f'{c} threads' for c in counts[1:]) + ' |\n'
                    + '|---' * len(counts) + '|\n')
            for w in dict.fromkeys(s['workload'] for s in summary):
                wall = {s['program']: s['wall'] for s in summary if s['workload'] == w}
                cells = []
                for c in counts[1:]:
                    p1, pc = f'{base}@1', f'{base}@{c}'
                    cells.append(f'{wall[p1] / wall[pc]:.2f} ({statistics.median(user[w, pc]) / max(1e-9, statistics.median(user[w, p1])):.2f})'
                                 if p1 in wall and pc in wall else '')
                f.write(f'| {w} | ' + ' | '.join(cells) + ' |\n')
            f.write('\n')
        # one table per set of counters, with the counters that are not always 0
        tables = {}
        for key, v in work.items():
            tables.setdefault(tuple(v), []).append((*key.rsplit('/', 1), v))
        for names, entries in tables.items():
            shown = [c for c in names if any(e[2][c] for e in entries)]
            f.write('## Work of the counting builds of ' + ', '.join(dict.fromkeys(e[1] for e in entries))
                    + '\n\n| workload | program | ' + ' | '.join(shown) + ' |\n'
                    + '|---' * (len(shown) + 2) + '|\n')
            for w, p, counters in entries:
                f.write(f'| {w} | {p} | ' + ' | '.join(str(counters[c]) for c in shown) + ' |\n')
            f.write('\n')


if args.summarize:
    write_summaries(Path(args.summarize).resolve())
    sys.exit()

programs = args.programs.split(',')
workloads = json.loads(Path(args.workloads).read_text())
bin_dir, data_dir = Path(args.bin).resolve(), Path(args.data).resolve()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
out_dir = Path(args.out or root / 'bench/results' / f'{stamp}-{socket.gethostname()}').resolve()
out_dir.mkdir(parents=True, exist_ok=True)

if hasattr(os, 'sched_setaffinity'):
    cpus = ([int(c) for c in os.environ['BENCH_CPUS'].split(',')] if os.environ.get('BENCH_CPUS')
            else sorted(os.sched_getaffinity(0)))
    cpu = int(os.environ.get('BENCH_CPU', cpus[0]))
    os.sched_setaffinity(0, {cpu})
else:
    cpus, cpu = None, None


def threads_of(program):
    return int(program.split('@')[1]) if '@' in program else None


def pin(program):
    """the CPUs of a run of program: called in the child process before it starts"""
    if cpus is None:
        return None
    count = threads_of(program)
    chosen = set(cpus[:count]) if count else {cpu}
    return lambda: os.sched_setaffinity(0, chosen)


if cpus is not None:
    skipped = [p for p in programs if (threads_of(p) or 1) > len(cpus)]
    if skipped:
        print(f'left out (more threads than the {len(cpus)} CPUs available): {", ".join(skipped)}', flush=True)
        programs = [p for p in programs if p not in skipped]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def input_path(name, fmt=None):
    return data_dir / (f'{name}.txt' if fmt == 'point-cloud' else f'{name}.bin')


def reads(program, fmt):
    """can the program read inputs of this format?"""
    return fmt is None or program.split('@')[0] in ('ripser-upstream', 'ripser-forest-sparse')


def command(program, name, dim, threshold, fmt=None):
    data = str(input_path(name, fmt))
    binary = str(bin_dir / program.split('@')[0])
    cmd = [binary, '--format', fmt or 'binary', '--dim', str(dim), data]
    if threads_of(program):
        cmd += ['--threads', str(threads_of(program))]
    return cmd + (['--threshold', str(threshold)] if threshold is not None else [])


def f32(x):
    return struct.unpack('f', struct.pack('f', float(x)))[0]


def barcode(output):
    bars, d = [], None
    for line in output.splitlines():
        if 'persistence intervals in dim' in line:
            d = int(line.split()[-1][:-1])
        m = re.search(r'\[([^,]+),([^)]*)\)', line)
        if m and d is not None:
            bars.append((d, f32(m[1]), f32(m[2]) if m[2].strip() else float('inf')))
    return sorted(bars)


def cpu_model():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    try:
        return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return platform.processor()


def git(*a):
    p = subprocess.run(['git', '-C', str(root)] + list(a), capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


inputs = sorted({(w[0], w[3] if len(w) > 3 else None) for w in workloads}, key=str)
metadata = dict(
    date=stamp, host=socket.gethostname(), cpu=cpu_model(), pinned_cpu=cpu, cpus=cpus,
    os=platform.platform(), python=platform.python_version(),
    commit=git('rev-parse', 'HEAD'), dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
    build_info=(bin_dir / 'BUILD_INFO').read_text() if (bin_dir / 'BUILD_INFO').exists() else None,
    programs={p: sha256(bin_dir / p.split('@')[0]) for p in programs},
    inputs={n: sha256(input_path(n, fmt)) for n, fmt in inputs},
    workloads=workloads, reps=args.reps, timeout=args.timeout,
    commands={p: ' '.join(command(p, 'INPUT', 'DIM', 'T')) for p in programs})
(out_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2))
print(f'results in {out_dir}', flush=True)

rows, barcodes = [], {}
all_programs = programs
for name, dim, threshold, *rest in workloads:
    fmt = rest[0] if rest else None
    programs = [p for p in all_programs if reads(p, fmt) and p not in (rest[1] if len(rest) > 1 else [])]
    workload = f'{name} H{dim}' + (f' t{threshold}' if threshold is not None else '')
    for rnd in range(-1, args.reps):
        k = (rnd + 1) % len(programs)
        for program in programs[k:] + programs[:k]:
            cmd = [str(bin_dir / 'timer')] + command(program, name, dim, threshold, fmt)
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, preexec_fn=pin(program))
            if p.returncode:
                sys.exit(f'{program} failed on {workload} with exit code {p.returncode}:\n{p.stderr[-2000:]}')
            wall, user, rss = re.search(r'MEASURE ([0-9.]+) ([0-9.]+) ([0-9]+)', p.stderr).groups()
            bars = barcode(p.stdout)
            if (workload, program) in barcodes and bars != barcodes[workload, program]:
                sys.exit(f'{program} gave different barcodes in two runs on {workload}')
            barcodes[workload, program] = bars
            if rnd >= 0:
                rows.append(dict(workload=workload, input=name, dim=dim, threshold=threshold,
                                 program=program, round=rnd, wall=float(wall), user=float(user),
                                 rss_kib=int(rss) // (1024 if sys.platform == 'darwin' else 1)))
        (out_dir / 'raw.json').write_text(json.dumps(rows, indent=1))
        print(f'{workload}: round {rnd + 1} of {args.reps} done' if rnd >= 0 else f'{workload}: warm-up done',
              flush=True)
    reference = barcodes[workload, programs[0]]
    for program in programs[1:]:
        if barcodes[workload, program] != reference:
            sys.exit(f'barcode of {program} differs from that of {programs[0]} on {workload}')
    for program in programs:
        sample = [r for r in rows if r['workload'] == workload and r['program'] == program]
        wall = statistics.median(r['wall'] for r in sample)
        rss = statistics.median(r['rss_kib'] for r in sample) / 1024
        print(f'  {program:38s} {wall:9.4f} s {rss:9.1f} MiB', flush=True)
    print(f'  barcodes agree ({len(reference)} bars)', flush=True)

work = {}
if args.count:
    for name, dim, threshold, *rest in workloads:
        fmt = rest[0] if rest else None
        programs = [p for p in all_programs if reads(p, fmt) and p not in (rest[1] if len(rest) > 1 else [])]
        workload = f'{name} H{dim}' + (f' t{threshold}' if threshold is not None else '')
        for program in programs:
            counting = bin_dir / f'{program.split("@")[0]}-count'
            if not counting.exists():
                continue
            cmd = command(program, name, dim, threshold, fmt)
            cmd[0] = str(counting)
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, preexec_fn=pin(program))
            if p.returncode:
                sys.exit(f'{counting.name} failed on {workload}:\n{p.stderr[-2000:]}')
            if barcode(p.stdout) != barcodes[workload, programs[0]]:
                sys.exit(f'barcode of {counting.name} differs on {workload}')
            totals = [json.loads(m[1]) for m in re.finditer(r'^WORK (\{.*\})$', p.stderr, re.M)]
            if totals:
                work[f'{workload}/{program}'] = totals[-1]
    (out_dir / 'work.json').write_text(json.dumps(work, indent=1))

first = {}
for (w, p), b in barcodes.items():
    first.setdefault(w, b)
if args.digests:
    first = {w: dict(bars=len(b), sha256=hashlib.sha256(json.dumps(b).encode()).hexdigest()) for w, b in first.items()}
(out_dir / 'barcodes.json').write_text(json.dumps(first, indent=1 if args.digests else None))
write_summaries(out_dir)
print(f'all barcodes agree; summary in {out_dir / "summary.md"}', flush=True)
