#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import random
import threading
import time
import _thread
from pathlib import Path

from mininet.cli import CLI
from mininet.link import TCLink
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import Host, OVSSwitch, RemoteController

from topologia_30_servicios import SERVER_PLAN, write_http_content


SERVER_SWITCH = "s8"
SLOW_SWITCHES = {"s26", "s27", "s28", "s29"}

GROUPS = [
    ["s1", "s2", "s3", "s4", "s5", "s6"],
    ["s7", "s8", "s9", "s10", "s11", "s12", "s13"],
    ["s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21"],
    ["s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29"],
]
GROUP_UPLINKS = ["s1", "s7", "s14", "s22"]
INTER_GROUP_LINKS = [
    ("s2", "s8"),
    ("s9", "s15"),
    ("s16", "s23"),
    ("s24", "s3"),
]
GROUP3_SWITCHES = set(GROUPS[3])
INET_HOSTS = [
    ("inet1", "s30", "203.0.113.10/24"),
    ("inet2", "s30", "203.0.113.11/24"),
    ("inet3", "s30", "203.0.113.12/24"),
    ("inet4", "s30", "203.0.113.13/24"),
    ("inet5", "s30", "203.0.113.14/24"),
]

IPERF_BW_RANGES = {
    "light":  (2000, 5000),
    "normal": (5000, 10000),
    "heavy":  (10000, 20000),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hosts-per-switch", type=int, default=30)
    parser.add_argument("--group3-hosts-per-switch", type=int, default=40)
    parser.add_argument("--auto-web-traffic", action="store_true")
    parser.add_argument("--collect-dataset", action="store_true")
    parser.add_argument("--tc-links", action="store_true", help="aplicar limites fisicos de BW por tipo de switch")
    parser.add_argument("--link-bw-mbps", type=int, default=100, help="capacidad nominal de enlaces estandar en Mbps")
    parser.add_argument("--slow-link-bw-mbps", type=int, default=10, help="capacidad de enlaces en switches lentos en Mbps")
    parser.add_argument("--inet-delay-min-ms", type=int, default=20,
                        help="retardo minimo (ms) del enlace de los hosts inet (simulan servidores externos via Internet)")
    parser.add_argument("--inet-delay-max-ms", type=int, default=80,
                        help="retardo maximo (ms) del enlace de los hosts inet")
    parser.add_argument("--dataset-dir", default="$REPO_ROOT/datasets")
    parser.add_argument("--run-id", default=f"run-{int(time.time())}")
    parser.add_argument("--run-seconds", type=int, default=3600)
    parser.add_argument("--controller-ip", default=os.environ.get("ROUTENET_CONTROLLER_IP", "127.0.0.1"))
    parser.add_argument("--controller-port", type=int, default=6653)
    parser.add_argument("--topo-wait-seconds", type=int, default=60,
                        help="segundos post-conexion para que el controlador descubra la topologia via LLDP")
    parser.add_argument("--warmup-seconds", type=int, default=45,
                        help="segundos de calentamiento (workers corriendo) antes de iniciar la ventana de medicion")
    parser.add_argument("--http-jitter-max", type=float, default=90.0,
                        help="jitter maximo de arranque para workers HTTP (s); reparte el "
                             "thundering herd de arranque (570 workers disparando a la vez "
                             "picaba load1>48 y abortaba el guardarrail)")
    parser.add_argument("--mode", choices=["stp", "routenet"], default="routenet",
                        help="modo del experimento (solo para metadatos); siempre usa OVSSwitch+RemoteController")
    parser.add_argument("--udp-probe", action="store_true",
                        help="lanzar sondas UDP con timestamp (ground-truth delay/jitter por flujo y ventana para entrenar RouteNet-Gauss)")
    parser.add_argument("--probe-port", type=int, default=9001)
    parser.add_argument("--probe-pps", type=float, default=100.0, help="paquetes/seg por flujo de sonda")
    parser.add_argument("--probe-pkt-size", type=int, default=200, help="bytes por paquete de sonda")
    parser.add_argument("--probe-window", type=float, default=1.0, help="duracion de ventana de agregacion (s)")
    parser.add_argument("--probes-only", action="store_true",
                        help="recolectar SOLO con sondas UDP (sin HTTP/iperf masivo): modo ligero y seguro para entrenar Gauss")
    parser.add_argument("--probe-max-senders", type=int, default=0,
                        help="nro maximo de clientes que emiten sondas (0 = todos); se muestrean al azar para no saturar")
    parser.add_argument("--probe-flows", type=int, default=0,
                        help="numero TOTAL de flujos de sonda a generar (0 = usar --probe-max-senders, modo 1-flujo-por-host)")
    parser.add_argument("--probe-pct-external", type=float, default=90.0,
                        help="%% de flujos de sonda hacia la red externa (inet*, servidores externos)")
    parser.add_argument("--probe-pct-internal", type=float, default=9.0,
                        help="%% de flujos de sonda hacia servidores internos (srv*)")
    parser.add_argument("--probe-pct-host", type=float, default=1.0,
                        help="%% de flujos de sonda host-host (mismo segmento de clientes)")
    parser.add_argument("--probe-flows-per-sender", type=int, default=4,
                        help="flujos por host emisor (se agrupan en un proceso multisender para no agotar RAM)")
    parser.add_argument("--max-launch-workers", type=int, default=32,
                        help="concurrencia al lanzar procesos en hosts; evita el fork-storm que tumbo la maquina")
    parser.add_argument("--launch-chunk-sleep", type=float, default=0.5,
                        help="pausa (s) entre tandas de lanzamiento para que el kernel respire")
    parser.add_argument("--max-load-factor", type=float, default=4.0,
                        help="guardarrail: aborta la corrida si load1 supera nucleos*factor (0 = desactivado)")
    return parser.parse_args()


def build_run_metadata(args):
    return {
        "run_id": args.run_id,
        "run_seconds": args.run_seconds,
        "auto_web_traffic": args.auto_web_traffic,
        "controller_ip": args.controller_ip,
        "controller_port": args.controller_port,
        "groups": GROUPS,
        "group_uplinks": GROUP_UPLINKS,
        "host_count": 21 * args.hosts_per_switch + 8 * args.group3_hosts_per_switch,
        "hosts_per_switch": args.hosts_per_switch,
        "group3_hosts_per_switch": args.group3_hosts_per_switch,
        "nominal_link_bw_mbps": args.link_bw_mbps,
        "server_switch": SERVER_SWITCH,
        "server_switch_bw_mbps": args.link_bw_mbps,
        "slow_switches": sorted(SLOW_SWITCHES),
        "slow_switches_access_bw_mbps": args.slow_link_bw_mbps,
        "mode": args.mode,
        "physical_tc_links": args.tc_links,
        "inet_delay_ms_range": [args.inet_delay_min_ms, args.inet_delay_max_ms],
        "iperf_proto_mix": "tcp 80% / voip-udp 20% (clientes), tcp (servidores/inet)",
        "server_count": len(SERVER_PLAN),
        "server_plan": SERVER_PLAN,
        "started_at": time.time(),
    }


def profile_for_host(index):
    r = index % 10
    if r == 0:
        return "light"
    if r in (1, 2, 3):
        return "heavy"
    return "normal"


def build_weighted_urls(pairs):
    return ",".join(f"http://{ip.split('/')[0]}|{weight}" for ip, weight in pairs)


def parse_traffic_logs(traffic_dir):
    summary = {
        "expected_nodes": 0,
        "active_nodes": 0,
        "total_requests": 0,
        "external_requests": 0,
        "internal_requests": 0,
        "external_share": 0.0,
        "internal_share": 0.0,
        "by_profile": {},
        "by_phase": {},
    }
    for log_file in sorted(traffic_dir.glob("*.log")):
        summary["expected_nodes"] += 1
        lines = [ln.strip() for ln in log_file.read_text(encoding="utf-8").splitlines() if " elapsed=" in ln]
        if not lines:
            continue
        summary["active_nodes"] += 1
        for line in lines:
            summary["total_requests"] += 1
            if " kind=external " in line:
                summary["external_requests"] += 1
            elif " kind=internal " in line:
                summary["internal_requests"] += 1
            parts = line.split()
            profile = "desconocido"
            phase = "desconocida"
            for part in parts:
                if part.startswith("profile="):
                    profile = part.split("=", 1)[1]
                elif part.startswith("phase="):
                    phase = part.split("=", 1)[1]
            summary["by_profile"][profile] = summary["by_profile"].get(profile, 0) + 1
            summary["by_phase"][phase] = summary["by_phase"].get(phase, 0) + 1
    if summary["total_requests"] > 0:
        summary["external_share"] = summary["external_requests"] * 100.0 / summary["total_requests"]
        summary["internal_share"] = summary["internal_requests"] * 100.0 / summary["total_requests"]
    return summary


def prepare_content_root(base_dir, host_name):
    target = Path(base_dir) / "http_content" / host_name
    write_http_content(target)
    return target


def _make_tc_opts(bw_mbps):
    return {"cls": TCLink, "bw": bw_mbps, "use_tbf": True, "latency_ms": 10}


def core_link_opts(sw1, sw2, args):
    if not args.tc_links:
        return {}
    return _make_tc_opts(args.link_bw_mbps)


def access_link_opts(sw_name, args):
    if not args.tc_links:
        return {}
    if sw_name in SLOW_SWITCHES:
        return _make_tc_opts(args.slow_link_bw_mbps)
    return _make_tc_opts(args.link_bw_mbps)


def inet_link_opts(args, idx):
    """Enlace de un host inet (simula un servidor EXTERNO al otro lado de
    Internet). Se le agrega retardo de propagacion realista (20-80 ms, estilo
    RTT de Internet), determinista por host para que sea reproducible. Sin
    esto, 'Internet' queda a ~0 ms del switch central, y el 90% del trafico
    (externo) viaja con latencias de LAN — irreal y ademas le esconde a
    RouteNet la diversidad de retardos que debe aprender. El retardo aplica
    aunque no haya --tc-links (netem delay no requiere limitar tasa)."""
    lo, hi = args.inet_delay_min_ms, args.inet_delay_max_ms
    span = max(0, hi - lo)
    delay_ms = lo + (idx * 17) % (span + 1)
    opts = {"cls": TCLink, "delay": f"{delay_ms}ms"}
    if args.tc_links:
        opts.update(_make_tc_opts(args.link_bw_mbps))
        opts["delay"] = f"{delay_ms}ms"
    return opts


def add_core_topology(net, args):
    switches = {}
    for idx in range(1, 31):
        name = f"s{idx}"
        switches[name] = net.addSwitch(name)

    for uplink in GROUP_UPLINKS:
        net.addLink(switches[uplink], switches["s30"], **core_link_opts(uplink, "s30", args))

    for group, uplink in zip(GROUPS, GROUP_UPLINKS):
        peripherals = [sw for sw in group if sw != uplink]
        for sw in peripherals:
            net.addLink(switches[uplink], switches[sw], **core_link_opts(uplink, sw, args))
        for left, right in zip(peripherals, peripherals[1:] + [peripherals[0]]):
            net.addLink(switches[left], switches[right], **core_link_opts(left, right, args))

    for left, right in INTER_GROUP_LINKS:
        net.addLink(switches[left], switches[right], **core_link_opts(left, right, args))

    return switches


def add_clients(net, switches, hosts_per_switch, group3_hosts_per_switch, args):
    clients = []
    host_id = 1
    for sw_idx in range(1, 30):
        sw_name = f"s{sw_idx}"
        link_opts = access_link_opts(sw_name, args)
        count = group3_hosts_per_switch if sw_name in GROUP3_SWITCHES else hosts_per_switch
        for _ in range(count):
            name = f"h{host_id}"
            ip = f"10.0.{host_id // 254}.{(host_id % 254) + 1}/16"
            host = net.addHost(name, cls=Host, ip=ip, defaultRoute="via 10.0.255.254")
            net.addLink(host, switches[sw_name], **link_opts)
            clients.append((host, name, ip))
            host_id += 1
    return clients


def add_servers(net, switches, args):
    servers = []
    for name, sw_name, ip in SERVER_PLAN:
        link_opts = access_link_opts(sw_name, args)
        host = net.addHost(name, cls=Host, ip=ip, defaultRoute="via 148.228.16.254")
        net.addLink(host, switches[sw_name], **link_opts)
        servers.append((host, name, ip))
    return servers


def add_internet_hosts(net, switches, args):
    internet = []
    for idx, (name, sw_name, ip) in enumerate(INET_HOSTS):
        link_opts = inet_link_opts(args, idx)
        host = net.addHost(name, cls=Host, ip=ip, defaultRoute="via 203.0.113.254")
        net.addLink(host, switches[sw_name], **link_opts)
        internet.append((host, name, ip))
    return internet


def add_router(net, switches, args):
    router = net.addHost("r1", cls=Host, ip="10.0.255.254/16")
    net.addLink(router, switches["s30"], **access_link_opts("s30", args))
    return router


def configure_router(router):
    router.cmd("ip addr add 148.228.16.254/24 dev r1-eth0 2>/dev/null || true")
    router.cmd("ip addr add 203.0.113.254/24 dev r1-eth0 2>/dev/null || true")
    router.cmd("sysctl -w net.ipv4.ip_forward=1 >/dev/null 2>&1")


def start_http_services(servers, internet_hosts, run_dir):
    for host, name, _ip in servers + internet_hosts:
        content_root = prepare_content_root(run_dir, name)
        host.cmd(f"pkill -f 'http.server 80 --directory {content_root}' >/dev/null 2>&1 || true")
        host.cmd(f"python3 -m http.server 80 --directory {content_root} >/tmp/{name}.http.log 2>&1 &")


# Concurrencia de lanzamiento (ajustable desde main via --max-launch-workers).
# El default historico (128) forkeaba cientos de procesos a la vez -> fork-storm
# que dispara load avg a ~850 y thrashing de swap, colgando la maquina.
_LAUNCH_MAX_WORKERS = 32
_LAUNCH_CHUNK_SLEEP = 0.5


def _dispatch_cmds(host_cmd_pairs, max_workers=None, chunk_sleep=None):
    """Lanza comandos por host en TANDAS para no forkear cientos de procesos a la vez."""
    if max_workers is None:
        max_workers = _LAUNCH_MAX_WORKERS
    if chunk_sleep is None:
        chunk_sleep = _LAUNCH_CHUNK_SLEEP

    def _run(pair):
        host, cmd = pair
        host.cmd(cmd)

    pairs = list(host_cmd_pairs)
    for i in range(0, len(pairs), max_workers):
        chunk = pairs[i:i + max_workers]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_run, chunk))
        if chunk_sleep and (i + max_workers) < len(pairs):
            time.sleep(chunk_sleep)


def start_workers(clients, servers, internet_hosts, run_dir, http_jitter_max=15.0):
    traffic_dir = Path(run_dir) / "traffic_logs"
    traffic_dir.mkdir(parents=True, exist_ok=True)

    external_weighted = build_weighted_urls(
        [
            ("203.0.113.10/24", 5),
            ("203.0.113.11/24", 4),
            ("203.0.113.12/24", 3),
            ("203.0.113.13/24", 2),
            ("203.0.113.14/24", 1),
        ]
    )
    internal_weighted = build_weighted_urls(
        [(ip, 4 if idx < 12 else 1) for idx, (_name, _sw, ip) in enumerate(SERVER_PLAN)]
    )

    to_launch = []
    processes = []

    for host, name, _ip in clients:
        host_index = int(name[1:])
        profile = profile_for_host(host_index)
        log_file = traffic_dir / f"{name}.log"
        cmd = (
            f"python3 $REPO_ROOT/traffic_http_worker.py "
            f"--name {name} "
            f"--external-urls '{external_weighted}' "
            f"--internal-urls '{internal_weighted}' "
            f"--profile {profile} "
            f"--startup-jitter-max {http_jitter_max} "
            f"--log-file {log_file} "
            f">/tmp/{name}.worker.out 2>&1 &"
        )
        to_launch.append((host, cmd))
        processes.append((host, name))

    for host, name, _ip in servers:
        log_file = traffic_dir / f"{name}.log"
        cmd = (
            f"python3 $REPO_ROOT/traffic_http_worker.py "
            f"--name {name} "
            f"--external-urls '{external_weighted}' "
            f"--internal-urls '{internal_weighted}' "
            f"--profile server "
            f"--startup-jitter-max {http_jitter_max} "
            f"--log-file {log_file} "
            f">/tmp/{name}.worker.out 2>&1 &"
        )
        to_launch.append((host, cmd))
        processes.append((host, name))

    for host, name, _ip in internet_hosts:
        log_file = traffic_dir / f"{name}.log"
        cmd = (
            f"python3 $REPO_ROOT/traffic_http_worker.py "
            f"--name {name} "
            f"--external-urls '{external_weighted}' "
            f"--internal-urls '{internal_weighted}' "
            f"--profile inet "
            f"--external-share 0.0 "
            f"--startup-jitter-max {http_jitter_max} "
            f"--log-file {log_file} "
            f">/tmp/{name}.worker.out 2>&1 &"
        )
        to_launch.append((host, cmd))
        processes.append((host, name))

    print(f"*** Lanzando {len(to_launch)} workers HTTP en paralelo...")
    _dispatch_cmds(to_launch)
    print(f"*** Workers HTTP lanzados.")
    return processes


def stop_workers(processes):
    _dispatch_cmds(
        [(host, "pkill -f $REPO_ROOT/traffic_http_worker.py >/dev/null 2>&1 || true")
         for host, _name in processes]
    )


def start_iperf_servers(servers, internet_hosts):
    all_hosts = servers + internet_hosts
    _dispatch_cmds([(h, "pkill -f 'iperf3 -s' >/dev/null 2>&1 || true") for h, _, _ in all_hosts])
    # iperf3 -s sin -1: servidor persistente que acepta conexiones sucesivas sin reiniciar.
    # iperf3 -s -1 moría tras una conexión y durante el reinicio (~ms) todos los clientes
    # que llegaban recibían "Connection refused", causando >70% de fallos de iperf.
    _dispatch_cmds([
        (h, f"iperf3 -s >/tmp/{n}.iperf3s.log 2>&1 &")
        for h, n, _ in all_hosts
    ])


def start_iperf_workers(clients, servers, internet_hosts, run_dir, hosts_per_switch=30, group3_hosts_per_switch=40):
    iperf_dir = Path(run_dir) / "iperf_logs"
    iperf_dir.mkdir(parents=True, exist_ok=True)

    target_ips = ",".join(
        ip.split("/")[0]
        for _, _, ip in servers + internet_hosts
    )

    to_launch = []
    processes = []

    def _switch_for_host(host_index):
        hps = hosts_per_switch
        g3hps = group3_hosts_per_switch
        cumulative = 0
        for s in range(1, 30):
            sw_name = f"s{s}"
            cnt = g3hps if sw_name in GROUP3_SWITCHES else hps
            if host_index <= cumulative + cnt:
                return sw_name
            cumulative += cnt
        return "s29"

    for host, name, _ip in clients:
        host_index = int(name[1:])
        sw_name = _switch_for_host(host_index)
        is_group3 = sw_name in GROUP3_SWITCHES

        if is_group3:
            interval_min, interval_max = 0.5, 2.0
            flow_dur, jitter = 60, 90.0
        else:
            interval_min, interval_max = 1.0, 4.0
            flow_dur, jitter = 45, 90.0

        profile = profile_for_host(host_index)
        bw_min, bw_max = IPERF_BW_RANGES.get(profile, (5000, 5000))
        log_file = iperf_dir / f"{name}.log"
        # Proto realista: el trafico real es ~90% TCP; se deja ~20% de hosts
        # con flujos UDP pequenos tipo VoIP (64-128 kbps). El UDP CBR de
        # 2-20 Mbps del worker anterior no existe en redes reales.
        proto = "voip" if host_index % 5 == 0 else "tcp"
        # Bucle bash ligero (~4 MB compartido) en vez de python3 iperf_worker.py
        # (~17 MB). A 570 clientes: ~0.4 GB de RAM en vez de ~5.2 GB.
        cmd = (
            f"bash $REPO_ROOT/iperf_loop.sh "
            f"{name} '{target_ips}' {bw_min} {bw_max} {flow_dur} "
            f"{interval_min} {interval_max} {jitter} {log_file} {proto} "
            f">/tmp/{name}.iperf.out 2>&1 &"
        )
        to_launch.append((host, cmd))
        processes.append((host, name))

    for host, name, _ip in servers + internet_hosts:
        if name.startswith("inet"):
            profile = "heavy"
            interval_min, interval_max = 0.5, 2.0
            flow_dur, jitter = 60, 90.0
        else:
            profile = "normal"
            interval_min, interval_max = 1.0, 4.0
            flow_dur, jitter = 45, 90.0
        bw_min, bw_max = IPERF_BW_RANGES.get(profile, (10000, 20000))
        log_file = iperf_dir / f"{name}.log"
        cmd = (
            f"bash $REPO_ROOT/iperf_loop.sh "
            f"{name} '{target_ips}' {bw_min} {bw_max} {flow_dur} "
            f"{interval_min} {interval_max} {jitter} {log_file} tcp "
            f">/tmp/{name}.iperf.out 2>&1 &"
        )
        to_launch.append((host, cmd))
        processes.append((host, name))

    print(f"*** Lanzando {len(to_launch)} workers iperf en paralelo...")
    _dispatch_cmds(to_launch)
    print(f"*** Workers iperf lanzados.")
    return processes


def stop_iperf(processes):
    _dispatch_cmds([(h, "pkill -f iperf_loop.sh >/dev/null 2>&1 || true") for h, _ in processes])
    _dispatch_cmds([(h, "pkill -f iperf3 >/dev/null 2>&1 || true") for h, _ in processes])
    _dispatch_cmds([(h, "pkill -f iperf_worker.py >/dev/null 2>&1 || true") for h, _ in processes])


def build_host_switch_map(args):
    """Mapa nombre_host -> switch de acceso (misma asignacion que add_clients/
    add_servers/add_internet_hosts). Lo consume gauss_training/build_gauss_dataset.py
    para reconstruir el camino de cada flujo por SWITCH (los nombres del
    controlador pueden estar mal etiquetados; el switch es la verdad)."""
    host_switch = {"r1": "s30"}
    host_id = 1
    for sw_idx in range(1, 30):
        sw_name = f"s{sw_idx}"
        count = args.group3_hosts_per_switch if sw_name in GROUP3_SWITCHES else args.hosts_per_switch
        for _ in range(count):
            host_switch[f"h{host_id}"] = sw_name
            host_id += 1
    for name, sw_name, _ip in SERVER_PLAN:
        host_switch[name] = sw_name
    for name, sw_name, _ip in INET_HOSTS:
        host_switch[name] = sw_name
    return host_switch


def build_prop_delays_map(args):
    """host -> retardo de propagacion one-way (ms) de su enlace de acceso.

    Solo los hosts inet tienen delay netem configurado (misma formula que
    inet_link_opts); el resto de enlaces no tiene 'delay', asi que su
    propagacion es ~0 y no se lista. El builder del dataset usa este mapa para
    restar la propagacion estatica del target de delay: la rama de delay del
    RouteNetGauss oficial (colas + transmision) no tiene entrada de
    propagacion, asi que un componente fijo de 20-80 ms seria inaprendible."""
    lo, hi = args.inet_delay_min_ms, args.inet_delay_max_ms
    span = max(0, hi - lo)
    return {name: lo + (idx * 17) % (span + 1)
            for idx, (name, _sw, _ip) in enumerate(INET_HOSTS)}


def write_metadata(run_dir, args):
    meta_dir = Path(run_dir) / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "run_metadata.json").write_text(
        json.dumps(build_run_metadata(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (meta_dir / "host_switch.json").write_text(
        json.dumps(build_host_switch_map(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (meta_dir / "prop_delays.json").write_text(
        json.dumps(build_prop_delays_map(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def write_traffic_summary(run_dir):
    meta_dir = Path(run_dir) / "meta"
    summary = parse_traffic_logs(Path(run_dir) / "traffic_logs")
    (meta_dir / "traffic_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _parse_bytes_field(line):
    """Extrae el valor de 'bytes=N' de una linea CSV de ovs-ofctl dump-ports."""
    for field in line.split(","):
        field = field.strip()
        if field.startswith("bytes="):
            try:
                return int(field[6:])
            except ValueError:
                pass
    return 0


PROBE_SCRIPT = "$REPO_ROOT/gauss_training/udp_probe.py"


def start_udp_probe_servers(servers, run_dir, epoch, port, window, duration):
    """Un receptor UDP por servidor: mide one-way delay/jitter por (flujo, ventana)."""
    probe_dir = Path(run_dir) / "probe_logs"
    probe_dir.mkdir(parents=True, exist_ok=True)
    to_launch = []
    for host, name, _ip in servers:
        out = probe_dir / f"{name}.jsonl"
        cmd = (
            f"python3 {PROBE_SCRIPT} receiver "
            f"--port {port} --epoch {epoch:.6f} --window {window} "
            f"--duration {duration} --out {out} "
            f">/tmp/{name}.probe_rx.out 2>&1 &"
        )
        to_launch.append((host, cmd))
    print(f"*** Lanzando {len(to_launch)} receptores de sonda UDP...")
    _dispatch_cmds(to_launch)
    return [(h, n) for h, n, _ in servers]


def start_udp_probe_workers(clients, servers, run_dir, epoch, port, pps, pkt_size,
                            duration, max_senders=0):
    """Cada cliente emite un flujo UDP a un servidor aleatorio. El flow_id codifica
    src->dst con los NOMBRES que usa el controlador, para unir con controller_decisions.

    Si max_senders>0 y hay mas clientes, se muestrea un subconjunto al azar para no
    saturar el datapath OVS (userspace) con decenas de miles de pps."""
    sender_clients = list(clients)
    if max_senders and max_senders < len(sender_clients):
        sender_clients = random.sample(sender_clients, max_senders)
        print(f"*** Muestreando {max_senders}/{len(clients)} clientes como emisores de sonda.")
    server_pool = [(n, ip.split("/")[0]) for _, n, ip in servers]
    to_launch = []
    processes = []
    for host, name, _ip in sender_clients:
        dst_name, dst_ip = random.choice(server_pool)
        flow_id = f"{name}->{dst_name}:{port}"
        cmd = (
            f"python3 {PROBE_SCRIPT} sender "
            f"--target {dst_ip} --port {port} --flow-id '{flow_id}' "
            f"--pps {pps} --pkt-size {pkt_size} --duration {duration} "
            f">/tmp/{name}.probe_tx.out 2>&1 &"
        )
        to_launch.append((host, cmd))
        processes.append((host, name))
    print(f"*** Lanzando {len(to_launch)} emisores de sonda UDP...")
    _dispatch_cmds(to_launch)
    return processes


def plan_probe_flows(clients, servers, internet_hosts, args):
    """Planifica los flujos de sonda con una mezcla realista de trafico.

    Distribucion objetivo (configurable): ~90%% a la red EXTERNA (inet*, que
    simulan servidores externos), ~9%% a servidores INTERNOS (srv*), ~1%% host-host.
    Garantiza COBERTURA total: cada servidor interno y cada host inet reciben al
    menos un flujo (asignacion round-robin). Devuelve (assignments, receivers, plan).

    - assignments: lista de dicts {src_host, src_name, dst_name, dst_ip, flow_id}.
    - receivers: dict name -> (host_obj, ip) que necesitan receptor (servidores +
      inet + destinos host-host).
    """
    port = args.probe_port
    n_total = args.probe_flows if args.probe_flows > 0 else (args.probe_max_senders or len(clients))

    pe = max(0.0, args.probe_pct_external)
    pi = max(0.0, args.probe_pct_internal)
    ph = max(0.0, args.probe_pct_host)
    s = pe + pi + ph
    if s <= 0:
        pe, pi, ph, s = 90.0, 9.0, 1.0, 100.0

    n_ext = int(round(n_total * pe / s))
    n_int = int(round(n_total * pi / s))
    n_host = max(0, n_total - n_ext - n_int)
    # cobertura: cada inet y cada servidor reciben >=1 flujo
    if internet_hosts:
        n_ext = max(n_ext, len(internet_hosts))
    n_int = max(n_int, len(servers))
    if ph > 0:
        n_host = max(n_host, 1)

    srv_pool = [(n, ip.split("/")[0]) for _, n, ip in servers]
    inet_pool = [(n, ip.split("/")[0]) for _, n, ip in internet_hosts]
    cli_by_name = {n: (h, ip.split("/")[0]) for h, n, ip in clients}
    cli_names = list(cli_by_name.keys())
    host_obj_by_name = {n: h for h, n, ip in clients}

    # lista de destinos (name, ip) con round-robin para cubrir todos
    dests = []
    pool_for_ext = inet_pool if inet_pool else srv_pool
    for i in range(n_ext):
        dests.append(pool_for_ext[i % len(pool_for_ext)])
    for i in range(n_int):
        dests.append(srv_pool[i % len(srv_pool)])
    host_dest_names = []
    for _ in range(n_host):
        dn = random.choice(cli_names)
        _dh, dip = cli_by_name[dn]
        dests.append((dn, dip))  # (nombre, ip) como srv_pool/inet_pool
        host_dest_names.append(dn)
    random.shuffle(dests)

    n_flows = len(dests)
    fps = max(1, args.probe_flows_per_sender)
    n_senders = min(len(clients), max(1, (n_flows + fps - 1) // fps))
    sender_hosts = random.sample(clients, n_senders)  # (host, name, ip)

    # receptores: todos los servidores + todos los inet (siempre)
    receivers = {}
    for h, n, ip in servers:
        receivers[n] = (h, ip.split("/")[0])
    for h, n, ip in internet_hosts:
        receivers[n] = (h, ip.split("/")[0])

    assignments = []
    for i, (dn, dip) in enumerate(dests):
        sh, sname, _sip = sender_hosts[i % n_senders]
        if dn == sname:  # evitar src==dst en host-host
            for cand in sender_hosts:
                if cand[1] != dn:
                    sh, sname, _sip = cand
                    break
        assignments.append({
            "src_host": sh, "src_name": sname,
            "dst_name": dn, "dst_ip": dip,
            "flow_id": f"{sname}->{dn}:{port}",
        })
        if dn in host_obj_by_name:  # destino host-host necesita receptor propio
            receivers.setdefault(dn, (host_obj_by_name[dn], dip))

    plan = {
        "n_flows": n_flows, "n_ext": n_ext, "n_int": n_int, "n_host": n_host,
        "n_senders": n_senders, "n_receivers": len(receivers),
        "pct": {"external": pe, "internal": pi, "host": ph},
    }
    return assignments, receivers, plan


def start_udp_probe_receivers(receivers, run_dir, epoch, port, window, duration):
    """Lanza un receptor UDP por host destino (servidores + inet + host-host)."""
    probe_dir = Path(run_dir) / "probe_logs"
    probe_dir.mkdir(parents=True, exist_ok=True)
    to_launch = []
    for name, (host, _ip) in receivers.items():
        out = probe_dir / f"{name}.jsonl"
        cmd = (
            f"python3 {PROBE_SCRIPT} receiver "
            f"--port {port} --epoch {epoch:.6f} --window {window} "
            f"--duration {duration} --out {out} "
            f">/tmp/{name}.probe_rx.out 2>&1 &"
        )
        to_launch.append((host, cmd))
    print(f"*** Lanzando {len(to_launch)} receptores de sonda UDP (servidores+inet+host)...")
    _dispatch_cmds(to_launch)
    return list(receivers.keys())


def start_udp_probe_senders(assignments, port, pps, pkt_size, duration):
    """Agrupa los flujos por host emisor y lanza UN proceso multisender por host
    (un hilo por flujo). Asi N flujos usan ~N/flows_per_sender procesos, no N."""
    by_src = {}
    src_obj = {}
    for a in assignments:
        by_src.setdefault(a["src_name"], []).append(a)
        src_obj[a["src_name"]] = a["src_host"]
    to_launch = []
    processes = []
    for sname, flows in by_src.items():
        spec = ";".join(f"{f['dst_ip']}|{f['flow_id']}" for f in flows)
        cmd = (
            f"python3 {PROBE_SCRIPT} multisender "
            f"--port {port} --flows '{spec}' "
            f"--pps {pps} --pkt-size {pkt_size} --duration {duration} "
            f">/tmp/{sname}.probe_tx.out 2>&1 &"
        )
        to_launch.append((src_obj[sname], cmd))
        processes.append((src_obj[sname], sname))
    print(f"*** Lanzando {len(to_launch)} emisores multisender ({len(assignments)} flujos de sonda)...")
    _dispatch_cmds(to_launch)
    return processes


def stop_udp_probes(processes):
    if not processes:
        return
    _dispatch_cmds([(host, f"pkill -f {PROBE_SCRIPT} >/dev/null 2>&1 || true")
                    for host, _name in processes])


def collect_port_stats(run_dir, switches, stop_event):
    """Poll OVS port stats every 5s, write link_utilization.jsonl (funciona en STP y RouteNet)."""
    lu_path = Path(run_dir) / "meta" / "link_utilization.jsonl"
    lu_path.parent.mkdir(parents=True, exist_ok=True)
    prev_bytes = {}
    while not stop_event.is_set():
        ts_now = time.time()
        for sw_name, sw in list(switches.items()):
            try:
                out = sw.cmd(f"ovs-ofctl dump-ports {sw_name} 2>/dev/null")
                # ovs-ofctl format (por linea stripped):
                #   "port  1: rx pkts=X, bytes=Y, ..."
                #   "tx pkts=X, bytes=Y, ..."
                lines = [ln.strip() for ln in out.splitlines()]
                i = 0
                while i < len(lines):
                    line = lines[i]
                    # Linea de puerto: "port N: rx pkts=X, bytes=Y, ..."
                    if not (line.startswith("port ") and "rx pkts=" in line):
                        i += 1
                        continue
                    # Extraer numero de puerto: "port  1: ..." -> int("1")
                    colon_idx = line.index(":")
                    try:
                        port_no = int(line[:colon_idx].split()[-1])
                    except (ValueError, IndexError):
                        i += 1
                        continue  # saltar puerto LOCAL u otros no numericos
                    rx_bytes = _parse_bytes_field(line)
                    tx_bytes = 0
                    if i + 1 < len(lines) and lines[i + 1].startswith("tx pkts="):
                        tx_bytes = _parse_bytes_field(lines[i + 1])
                        i += 1
                    i += 1
                    if tx_bytes == 0:
                        continue
                    key = f"{sw_name}:{port_no}"
                    capacity_bps = 10_000_000 if sw_name in SLOW_SWITCHES else 100_000_000
                    capacity_kbps = capacity_bps // 1000
                    if key in prev_bytes:
                        prev = prev_bytes[key]
                        delta = tx_bytes - prev["tx"]
                        elapsed = ts_now - prev["ts"]
                        if elapsed > 0 and delta >= 0:
                            util = min(1.0, (delta * 8 / elapsed) / capacity_bps)
                            with open(lu_path, "a") as fh:
                                fh.write(json.dumps({
                                    "switch": sw_name, "port": port_no,
                                    "utilization": util,
                                    "capacity_kbps": capacity_kbps,
                                    "available_kbps": capacity_kbps * (1.0 - util),
                                    "ts": ts_now,
                                    "run_id": run_dir.name,
                                }) + "\n")
                    prev_bytes[key] = {"tx": tx_bytes, "ts": ts_now}
            except Exception:
                pass
        time.sleep(5)


def build_network_routenet(args):
    net = Mininet(
        controller=RemoteController,
        switch=OVSSwitch,
        autoSetMacs=True,
        autoStaticArp=False,
        waitConnected=False,
        build=False,
    )
    c0 = net.addController(
        "c0",
        controller=RemoteController,
        ip=args.controller_ip,
        port=args.controller_port,
    )
    switches = add_core_topology(net, args)
    router = add_router(net, switches, args)
    clients = add_clients(net, switches, args.hosts_per_switch, args.group3_hosts_per_switch, args)
    servers = add_servers(net, switches, args)
    internet_hosts = add_internet_hosts(net, switches, args)
    net.build()
    c0.start()
    for sw in switches.values():
        sw.start([c0])
    for sw in switches.values():
        sw.cmd(f"ovs-vsctl set Controller {sw.name} inactivity_probe=0")
    print(f"*** Esperando conexion de {len(switches)} switches al controlador...")
    _t0 = time.time()
    _total = len(switches)
    _deadline = _t0 + 120
    connected = 0
    while time.time() < _deadline:
        connected = sum(
            1 for sw in switches.values()
            if "true" in sw.cmd(f"ovs-vsctl get Controller {sw.name} is_connected").lower()
        )
        elapsed = time.time() - _t0
        print(f"\r    {connected}/{_total} conectados  ({elapsed:.1f}s)", end="", flush=True)
        if connected == _total:
            break
        time.sleep(1)
    elapsed = time.time() - _t0
    print(f"\r*** {connected}/{_total} switches conectados en {elapsed:.1f}s{' (timeout)' if connected < _total else ''}   ")
    # Instalar regla de flood para ARP en todos los switches.
    # Sin esta regla, en modo OpenFlow los paquetes ARP van al controlador como packet_in.
    # Si el controlador no los reenvía explícitamente, el ARP request nunca llega al destino
    # y el TCP connect falla con EHOSTUNREACH al cabo de ~3s (ARP timeout del kernel Linux).
    # Con esta regla, los paquetes ARP se inundan igual que en STP, garantizando resolución ARP.
    print("*** Instalando regla ARP flood en switches...")
    for sw_name, sw in switches.items():
        sw.cmd(f"ovs-ofctl add-flow {sw_name} 'priority=100,arp,actions=FLOOD'")
    restrict_broadcast_to_spanning_tree(net, switches)
    configure_router(router)
    return net, clients, servers, internet_hosts, router, switches, round(elapsed, 2)


def restrict_broadcast_to_spanning_tree(net, switches, root="s30"):
    """Evita la TORMENTA DE BROADCAST en la topologia mallada (anillos + estrella +
    enlaces inter-grupo). La regla 'arp,actions=FLOOD' inunda por TODOS los puertos;
    con loops fisicos eso hace que cada trama broadcast circule en bucle y se amplifique
    hasta saturar ovs-vswitchd/ksoftirqd y colgar la maquina.

    Solucion: calcular un arbol de expansion sobre el grafo switch-switch y marcar los
    puertos de los enlaces que CIERRAN loops (no pertenecen al arbol) como 'no-flood'.
    OVS los excluye de la accion FLOOD, asi que el broadcast solo recorre el arbol (una
    sola vez, sin bucle). El controlador SIGUE pudiendo usar esos enlaces para unicast
    (no-flood no afecta a output: explicitos), por lo que el ruteo RouteNet no cambia."""
    sw_names = set(switches)
    # Enlaces switch<->switch con sus puertos (Intf) en cada extremo.
    sw_links = []
    adj = {s: [] for s in sw_names}
    for link in net.links:
        n1, n2 = link.intf1.node, link.intf2.node
        if n1.name in sw_names and n2.name in sw_names:
            idx = len(sw_links)
            sw_links.append((n1, link.intf1, n2, link.intf2))
            adj[n1.name].append((n2.name, idx))
            adj[n2.name].append((n1.name, idx))

    # BFS desde la raiz: marca que indices de enlace forman el arbol de expansion.
    if root not in adj:
        root = next(iter(sw_names))
    tree_link_idx = set()
    visited = {root}
    queue = [root]
    while queue:
        cur = queue.pop(0)
        for neighbor, idx in adj[cur]:
            if neighbor not in visited:
                visited.add(neighbor)
                tree_link_idx.add(idx)
                queue.append(neighbor)

    # Enlaces que NO son del arbol = cierran loops -> marcar ambos puertos no-flood.
    blocked = 0
    for idx, (n1, intf1, n2, intf2) in enumerate(sw_links):
        if idx in tree_link_idx:
            continue
        p1 = n1.ports[intf1]
        p2 = n2.ports[intf2]
        n1.cmd(f"ovs-ofctl mod-port {n1.name} {p1} no-flood")
        n2.cmd(f"ovs-ofctl mod-port {n2.name} {p2} no-flood")
        blocked += 1
    print(f"*** Anti-tormenta: arbol de expansion sobre {len(visited)}/{len(sw_names)} switches; "
          f"{blocked} enlaces de loop marcados no-flood (broadcast sin bucle).")


def build_network(args):
    return build_network_routenet(args)


def start_load_watchdog(max_load_factor, stop_event):
    """Aborta la corrida (KeyboardInterrupt -> teardown limpio) si el load average
    de 1 min supera nucleos*factor durante 2 chequeos seguidos. Guardarrail anti-cuelgue."""
    if not max_load_factor or max_load_factor <= 0:
        return None
    ncpu = os.cpu_count() or 1
    threshold = ncpu * max_load_factor

    def _watch():
        breaches = 0
        while not stop_event.wait(5):
            try:
                load1 = os.getloadavg()[0]
            except OSError:
                continue
            if load1 > threshold:
                breaches += 1
                print(f"!!! GUARDARRAIL: load1={load1:.1f} > umbral {threshold:.1f} "
                      f"({ncpu} nucleos x {max_load_factor}). Aviso {breaches}/2.")
                if breaches >= 2:
                    print("!!! Carga critica sostenida: abortando para no colgar la maquina.")
                    _thread.interrupt_main()
                    return
            else:
                breaches = 0

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    print(f"*** Guardarrail de carga activo: aborta si load1 > {threshold:.1f}.")
    return t


def main():
    args = parse_args()
    global _LAUNCH_MAX_WORKERS, _LAUNCH_CHUNK_SLEEP
    _LAUNCH_MAX_WORKERS = max(1, args.max_launch_workers)
    _LAUNCH_CHUNK_SLEEP = max(0.0, args.launch_chunk_sleep)
    # En modo solo-sondas, las sondas son la fuente de verdad: no levantamos el
    # trafico HTTP/iperf masivo (lo que mas procesos forkea y mas satura).
    if args.probes_only:
        args.udp_probe = True
    setLogLevel("info")
    run_dir = Path(args.dataset_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    net, clients, servers, internet_hosts, _router, switches, _elapsed = build_network(args)
    topo_wait = max(10, args.topo_wait_seconds)
    print(f"*** Esperando {topo_wait}s para que el controlador descubra la topologia LLDP...")
    time.sleep(topo_wait)
    start_http_services(servers, internet_hosts, run_dir)

    workers = []
    iperf_workers = []
    probe_workers = []
    if (args.auto_web_traffic or args.collect_dataset) and not args.probes_only:
        start_iperf_servers(servers, internet_hosts)
        workers = start_workers(clients, servers, internet_hosts, run_dir, args.http_jitter_max)
        iperf_workers = start_iperf_workers(clients, servers, internet_hosts, run_dir, args.hosts_per_switch, args.group3_hosts_per_switch)
    elif args.probes_only:
        print("*** Modo solo-sondas: se omite el trafico HTTP/iperf masivo.")

    # Start OVS port stats collector (for B metric in all phases)
    stats_stop = threading.Event()
    stats_thread = threading.Thread(target=collect_port_stats, args=(run_dir, switches, stats_stop), daemon=True)
    stats_thread.start()
    # Guardarrail anti-cuelgue: comparte el stop_event con el colector de stats.
    start_load_watchdog(args.max_load_factor, stats_stop)

    try:
        if args.collect_dataset:
            if args.warmup_seconds > 0:
                print(f"*** Calentamiento: {args.warmup_seconds}s para que el controlador instale flows iniciales...")
                time.sleep(args.warmup_seconds)
            write_metadata(run_dir, args)
            if args.udp_probe:
                epoch = time.time()
                assignments, receivers, plan = plan_probe_flows(
                    clients, servers, internet_hosts, args)
                print(
                    f"*** Plan de sondas: {plan['n_flows']} flujos "
                    f"(externos={plan['n_ext']}, internos={plan['n_int']}, "
                    f"host-host={plan['n_host']}) desde {plan['n_senders']} emisores; "
                    f"{plan['n_receivers']} receptores."
                )
                start_udp_probe_receivers(
                    receivers, run_dir, epoch, args.probe_port,
                    args.probe_window, args.run_seconds + 5)
                time.sleep(1)  # dejar que los receptores escuchen antes de emitir
                probe_workers = start_udp_probe_senders(
                    assignments, args.probe_port, args.probe_pps,
                    args.probe_pkt_size, args.run_seconds)
                meta_dir = run_dir / "meta"
                meta_dir.mkdir(parents=True, exist_ok=True)
                (meta_dir / "probe_epoch.json").write_text(
                    json.dumps({"epoch": epoch, "window": args.probe_window}))
                (meta_dir / "probe_plan.json").write_text(
                    json.dumps(plan, indent=2))
            try:
                time.sleep(args.run_seconds)
            except KeyboardInterrupt:
                print("\n*** Interrupcion recibida, cerrando experimento...")
            stop_iperf(iperf_workers)
            stop_workers(workers)
            stop_udp_probes(probe_workers)
            write_traffic_summary(run_dir)
            print(run_dir)
        else:
            print("*** Topologia Mininet lista. Hosts cliente: h1..hN, servidores: srv1..srv34, internet: inet1..inet5")
            print("*** Ejemplo: h5 curl -I http://148.228.16.10")
            CLI(net)
    finally:
        stats_stop.set()
        stats_thread.join(timeout=3)
        stop_iperf(iperf_workers)
        stop_workers(workers)
        stop_udp_probes(probe_workers)
        net.stop()


if __name__ == "__main__":
    main()
