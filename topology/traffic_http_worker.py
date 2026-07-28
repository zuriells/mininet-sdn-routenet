#!/usr/bin/env python3

import argparse
import math
import random
import socket
import time
import urllib.parse
import urllib.request


# Pesos tipo Zipf: muchisimas peticiones pequenas (ratones) y pocas descargas
# grandes (elefantes). La distribucion de tamano de flujo en redes reales es de
# cola pesada: ~90% de flujos diminutos, pero los pocos grandes cargan la
# mayoria de los bytes.
PATH_WEIGHTS = {
    "light": [
        ("", 7),
        ("index.html", 7),
        ("news.html", 5),
        ("api/status.json", 2),
        ("media/banner.txt", 1),
        ("downloads/file_100k.bin", 1),
    ],
    "normal": [
        ("", 5),
        ("index.html", 5),
        ("news.html", 5),
        ("catalog.html", 4),
        ("api/status.json", 3),
        ("media/banner.txt", 2),
        ("downloads/report.txt", 1),
        ("downloads/file_100k.bin", 2),
        ("downloads/file_1m.bin", 1),
    ],
    "heavy": [
        ("", 3),
        ("index.html", 3),
        ("news.html", 4),
        ("catalog.html", 5),
        ("api/status.json", 4),
        ("media/banner.txt", 3),
        ("downloads/report.txt", 2),
        ("downloads/blob.txt", 1),
        ("downloads/file_100k.bin", 3),
        ("downloads/file_1m.bin", 2),
        ("downloads/file_5m.bin", 1),
    ],
    "server": [
        ("api/status.json", 4),
        ("catalog.html", 3),
        ("downloads/report.txt", 2),
        ("", 1),
        ("downloads/file_100k.bin", 1),
    ],
    "inet": [
        ("", 3),
        ("catalog.html", 5),
        ("api/status.json", 4),
        ("downloads/report.txt", 3),
        ("downloads/blob.txt", 2),
        ("media/banner.txt", 1),
        ("downloads/file_1m.bin", 2),
        ("downloads/file_5m.bin", 1),
    ],
}

PROFILE_DEFAULTS = {
    "light":  {"sleep_min":  2.5, "sleep_max":  6.0, "burst_min":  3, "burst_max":  6},
    "normal": {"sleep_min":  1.3, "sleep_max":  3.3, "burst_min":  6, "burst_max":  9},
    "heavy":  {"sleep_min":  0.5, "sleep_max":  1.3, "burst_min":  9, "burst_max": 15},
    "server": {"sleep_min":  4.0, "sleep_max": 10.0, "burst_min":  3, "burst_max":  6},
    "inet":   {"sleep_min":  0.25, "sleep_max": 0.8, "burst_min":  6, "burst_max": 12},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Generador de trafico HTTP 90/10 para Mininet.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--external-urls", required=True)
    parser.add_argument("--internal-urls", required=True)
    parser.add_argument("--profile", choices=sorted(PROFILE_DEFAULTS), default="normal")
    parser.add_argument("--external-share", type=float, default=0.9)
    parser.add_argument("--sleep-min", type=float, default=None)
    parser.add_argument("--sleep-max", type=float, default=None)
    parser.add_argument("--startup-jitter-max", type=float, default=45.0)
    parser.add_argument("--phase-cycle", type=float, default=1200.0,
                        help="duracion (s) del ciclo diurno comprimido; cada worker arranca con offset de fase aleatorio")
    parser.add_argument("--burst-min", type=int, default=None)
    parser.add_argument("--burst-max", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--log-file", required=True)
    return parser.parse_args()


def parse_weighted_urls(raw_value):
    weighted = []
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        url = item
        weight = 1
        if "|" in item:
            url, weight_raw = item.rsplit("|", 1)
            try:
                weight = max(1, int(weight_raw))
            except ValueError:
                weight = 1
        weighted.append((url, weight))
    return weighted


def weighted_choice(weighted_items):
    population = [item for item, _ in weighted_items]
    weights = [weight for _, weight in weighted_items]
    return random.choices(population, weights=weights, k=1)[0]


def choose_url(external_urls, internal_urls, external_share):
    if random.random() < external_share:
        return weighted_choice(external_urls), "external"
    return weighted_choice(internal_urls), "internal"


def choose_path(profile):
    choices = PATH_WEIGHTS.get(profile, PATH_WEIGHTS["normal"])
    return weighted_choice(choices)


def current_phase_multiplier(elapsed, cycle_len=1200.0, phase_offset=0.0):
    """Ciclo 'diurno' comprimido. phase_offset (aleatorio por worker) evita que
    todos los hosts 'respiren' sincronizados: sin offset, los 570 workers
    entran en pico a la vez y el agregado son olas globales artificiales
    (ademas del thundering herd de arranque)."""
    cycle = (elapsed + phase_offset) % cycle_len
    frac = cycle / cycle_len
    if frac < 0.25:
        return "warmup", 1.3
    if frac < 0.50:
        return "peak", 0.30
    if frac < 0.75:
        return "recovery", 1.6
    return "steady", 1.0


def heavy_tailed_sleep(median, sigma=1.0, cap_factor=8.0):
    """Pausa lognormal acotada. Pausas de cola pesada (en vez de uniformes)
    producen trafico agregado autosimilar/rafagoso a toda escala, como el real
    (Willinger et al.); uniform() da un agregado tipo Poisson, demasiado plano."""
    t = random.lognormvariate(math.log(max(median, 1e-3)), sigma)
    return min(t, median * cap_factor)


def send_dns_like(dns_targets, log, name):
    """Consulta 'tipo DNS': 1-2 datagramas UDP pequenos al puerto 53 de un
    servidor aleatorio antes de una rafaga HTTP (como la resolucion previa a
    abrir una pagina). Fire-and-forget: el valor es el micro-trafico de flujos
    UDP cortos que existe en cualquier red real, no la respuesta."""
    if not dns_targets:
        return
    target = random.choice(dns_targets)
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        for _ in range(random.randint(1, 2)):
            payload = bytes(random.getrandbits(8) for _ in range(random.randint(48, 120)))
            sock.sendto(payload, (target, 53))
        sock.close()
    except OSError:
        pass


def join_url(base_url, path):
    if not path:
        return base_url
    return base_url.rstrip("/") + "/" + path.lstrip("/")


def main():
    args = parse_args()
    defaults = PROFILE_DEFAULTS[args.profile]
    sleep_min = defaults["sleep_min"] if args.sleep_min is None else args.sleep_min
    sleep_max = defaults["sleep_max"] if args.sleep_max is None else args.sleep_max
    burst_min = defaults["burst_min"] if args.burst_min is None else args.burst_min
    burst_max = defaults["burst_max"] if args.burst_max is None else args.burst_max

    external_urls = parse_weighted_urls(args.external_urls)
    internal_urls = parse_weighted_urls(args.internal_urls)
    # IPs de los servidores (de las URLs) para el micro-trafico tipo DNS
    dns_targets = []
    for url, _w in external_urls + internal_urls:
        host = urllib.parse.urlparse(url).hostname
        if host and host not in dns_targets:
            dns_targets.append(host)
    started_at = time.time()
    phase_offset = random.uniform(0.0, args.phase_cycle)

    with open(args.log_file, "a", encoding="utf-8") as log:
        log.write(f"worker_start name={args.name} profile={args.profile}\n")
        log.flush()
        if args.startup_jitter_max > 0:
            time.sleep(random.uniform(0.0, args.startup_jitter_max))
        while True:
            phase, multiplier = current_phase_multiplier(
                time.time() - started_at, args.phase_cycle, phase_offset)
            if random.random() < 0.8:
                send_dns_like(dns_targets, log, args.name)
            burst_size = random.randint(burst_min, burst_max)
            for _ in range(burst_size):
                base_url, kind = choose_url(external_urls, internal_urls, args.external_share)
                url = join_url(base_url, choose_path(args.profile))
                request_started = time.time()
                ok = 0
                try:
                    with urllib.request.urlopen(url, timeout=args.timeout) as response:
                        response.read()
                    ok = 1
                except Exception:
                    ok = 0
                elapsed = time.time() - request_started
                log.write(
                    f"{time.time():.3f} {args.name} profile={args.profile} phase={phase} "
                    f"kind={kind} ok={ok} url={url} elapsed={elapsed:.3f}\n"
                )
                log.flush()
                if burst_size > 1:
                    time.sleep(random.uniform(0.05, 0.20))
            median = 0.5 * (sleep_min + sleep_max) * multiplier
            time.sleep(heavy_tailed_sleep(median))


if __name__ == "__main__":
    main()
