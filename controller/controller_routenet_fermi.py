#!/usr/bin/env python3

import importlib.util
import json
import os

ROUTE_FLOW_HARD_TIMEOUT = int(os.environ.get("ROUTENET_ROUTE_FLOW_HARD_TIMEOUT", "30"))
import time
import traceback
from itertools import islice

import networkx as nx
from os_ken.base import app_manager
from os_ken.controller import ofp_event
from os_ken.controller.handler import CONFIG_DISPATCHER, DEAD_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from os_ken.lib import hub
from os_ken.lib.packet import arp
from os_ken.lib.packet import ethernet
from os_ken.lib.packet import packet
from os_ken.lib.packet import ether_types
from os_ken.ofproto import ofproto_v1_3

from topologia_30_anillo_central_layout import (
    ADJACENCY_PORTS,
    CENTRAL_SWITCH,
    DPID_TO_SWITCH,
    GROUPS,
    GROUP_UPLINKS,
    NEIGHBOR_BY_PORT,
    SWITCH_LINKS,
    SWITCH_TO_DPID,
)
from topologia_30_servicios import SERVER_PUBLIC_GATEWAY_IP, INET_GATEWAY_IP, build_server_plan, build_inet_plan


# Traza de depuracion: vacia = desactivada (ver _debug_trace). NUNCA apuntarla
# a /tmp en corridas largas: crece ~GB/hora y llena el tmpfs.
_DEBUG_TRACE_FILE = os.environ.get("ROUTENET_DEBUG_TRACE_FILE", "").strip()

NORMALIZATION_BOUNDS = {
    "D": (0.0, 100.0),
    "J": (0.0, 20.0),
    "Q": (0.0, 50.0),
    "B": (0.0, 1000.0),
    "T": (0.0, 1000.0),
}


# ── Spanning Tree for initial fast-path routing ──────────────────────────────
_ST_FULL_GRAPH = nx.Graph()
_ST_FULL_GRAPH.add_edges_from(SWITCH_LINKS)
_ST_GRAPH = nx.Graph()
_ST_GRAPH.add_edges_from(nx.minimum_spanning_edges(_ST_FULL_GRAPH, data=False))
_ST_PORTS = {}
for sw_name in ADJACENCY_PORTS:
    _ST_PORTS[sw_name] = set()
for u, v in _ST_GRAPH.edges():
    if v in ADJACENCY_PORTS.get(u, {}):
        _ST_PORTS[u].add(ADJACENCY_PORTS[u][v])
    if u in ADJACENCY_PORTS.get(v, {}):
        _ST_PORTS[v].add(ADJACENCY_PORTS[v][u])

def _float_env(name, default):
    raw = os.environ.get(name)
    return float(raw) if raw is not None else float(default)


def classify_node_profile(node_name):
    if not node_name:
        return "unknown"
    if node_name.startswith("srv"):
        return "server"
    if not node_name.startswith("h"):
        return "infra"
    try:
        host_index = int(node_name[1:])
    except ValueError:
        return "unknown"
    bucket = host_index % 10
    if bucket == 0:
        return "heavy"
    if bucket in (1, 2):
        return "light"
    return "normal"


def current_phase_name(elapsed):
    cycle = elapsed % 240.0
    if cycle < 60.0:
        return "warmup"
    if cycle < 120.0:
        return "peak"
    if cycle < 180.0:
        return "recovery"
    return "steady"


class DatasetLogger:
    def __init__(self, logger):
        self.enabled = os.environ.get("ROUTENET_DATASET_ENABLED", "0") == "1"
        self.run_id = os.environ.get("ROUTENET_RUN_ID", f"run-{int(time.time())}")
        self.dataset_dir = os.environ.get("ROUTENET_DATASET_DIR", "/tmp/routenet-dataset")
        self.logger = logger
        self.started_at = time.time()
        self.decisions_path = None
        if self.enabled:
            os.makedirs(self.dataset_dir, exist_ok=True)
            self.decisions_path = os.path.join(self.dataset_dir, "controller_decisions.jsonl")
            self.utilization_path = os.path.join(self.dataset_dir, "link_utilization.jsonl")
            self.logger.info("Dataset logger activo en %s", self.decisions_path)

    def write_decision(self, payload):
        if not self.enabled or not self.decisions_path:
            return
        enriched = dict(payload)
        enriched.setdefault("run_id", self.run_id)
        enriched.setdefault("ts", time.time())
        enriched.setdefault("phase", current_phase_name(time.time() - self.started_at))
        with open(self.decisions_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(enriched, sort_keys=True) + "\n")

    def write_link_utilization(self, record):
        if not self.enabled or not self.utilization_path:
            return
        enriched = dict(record)
        enriched.setdefault("run_id", self.run_id)
        enriched.setdefault("ts", time.time())
        enriched.setdefault("phase", current_phase_name(time.time() - self.started_at))
        with open(self.utilization_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(enriched, sort_keys=True) + "\n")


class XGBoostCalibrator:
    def __init__(self, logger):
        self.logger = logger
        self.model_path = os.environ.get("ROUTENET_CALIBRATOR_MODEL")
        self.enabled = bool(self.model_path)
        self.booster = None
        self.feature_order = None
        if self.enabled:
            import xgboost as xgb
            self.booster = xgb.Booster()
            self.booster.load_model(self.model_path)
            features_path = self.model_path.replace(".json", "_features.json")
            self.feature_order = json.loads(open(features_path).read())
            self.logger.info("Calibrador XGBoost cargado desde %s", self.model_path)

    def predict(self, record):
        if not self.enabled or self.booster is None:
            return None
        import xgboost as xgb
        import numpy as np
        values = record["values"]
        row = np.array([[float(values.get(f, 0.0)) for f in self.feature_order]], dtype=np.float32)
        dmat = xgb.DMatrix(row)
        pred = float(self.booster.predict(dmat)[0])
        return max(0.0, pred)


class MandatoryRouteNetFermiRuntime:
    """
    Carga un adaptador local obligatorio para inferencia.

    El adaptador debe existir y exponer:

      class RouteNetFermiAdapter:
          def __init__(self, repo_path: str, model_path: str | None, logger): ...
          def predict_path_metrics(self, payload: dict) -> dict:
              return {"D": float, "J": float, "Q": float, "B": float, "T": float}

    Esto evita fingir una API de RouteNet-Fermi que el repo oficial no publica de forma estable.
    """

    def __init__(self, logger):
        self.logger = logger
        self.repo_path = os.environ.get("ROUTENET_FERMI_REPO")
        self.model_path = os.environ.get("ROUTENET_FERMI_MODEL")
        self.adapter_path = os.environ.get("ROUTENET_FERMI_ADAPTER")

        if not self.repo_path:
            raise RuntimeError("Falta ROUTENET_FERMI_REPO. RouteNet-Fermi ya no es opcional.")
        if not os.path.isdir(self.repo_path):
            raise RuntimeError(f"ROUTENET_FERMI_REPO no es un directorio valido: {self.repo_path}")
        if not self.adapter_path:
            raise RuntimeError("Falta ROUTENET_FERMI_ADAPTER. Debe apuntar a un adaptador de inferencia real.")
        if not os.path.isfile(self.adapter_path):
            raise RuntimeError(f"ROUTENET_FERMI_ADAPTER no existe: {self.adapter_path}")

        spec = importlib.util.spec_from_file_location("routenet_fermi_adapter_runtime", self.adapter_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"No se pudo cargar el adaptador RouteNet-Fermi: {self.adapter_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        adapter_class = getattr(module, "RouteNetFermiAdapter", None)
        if adapter_class is None:
            raise RuntimeError("El adaptador RouteNet-Fermi debe definir la clase RouteNetFermiAdapter")

        self.adapter = adapter_class(self.repo_path, self.model_path, logger)
        self.logger.info("RouteNet-Fermi obligatorio cargado con adaptador %s", self.adapter_path)

    def predict_path_metrics(self, payload):
        metrics = self.adapter.predict_path_metrics(payload)
        required = {"D", "J", "Q", "B", "T"}
        missing = required.difference(metrics)
        if missing:
            raise RuntimeError(f"El adaptador RouteNet-Fermi no devolvio metricas obligatorias: {sorted(missing)}")
        return {name: float(metrics[name]) for name in required}


class RouteNetFermiController(app_manager.OSKenApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mac_to_port = {}
        self.host_locations = {}
        self.static_macs = set()
        self.mac_to_host = {}
        self.host_ips = {}
        self.ip_to_host = {}
        self.ip_to_mac = {}
        self.datapaths = {}
        self.initialized_dpids = set()
        self.graph = nx.Graph()
        self.graph.add_edges_from(SWITCH_LINKS)
        self.max_candidate_paths = int(os.environ.get("ROUTENET_MAX_CANDIDATE_PATHS", "20"))
        self.hosts_per_switch = int(os.environ.get("ROUTENET_HOSTS_PER_SWITCH", "10"))
        self._path_cache = {}
        self._path_cache_ttl = 30
        self._port_stats = {}
        self._port_poll_interval = 10
        self._discovered_hosts = set()
        self.host_mac_offset = int(os.environ.get("ROUTENET_HOST_MAC_OFFSET", "1"))
        self.runtime = MandatoryRouteNetFermiRuntime(self.logger)
        self.lglobal = None
        self.dataset = DatasetLogger(self.logger)
        self.calibrator = XGBoostCalibrator(self.logger)
        self.tree_graph = _ST_GRAPH.copy()
        self.st_ports = _ST_PORTS
        self.saturated_links = set()
        self.tree_saturation_threshold = float(os.environ.get("ROUTENET_TREE_SATURATION_THRESHOLD", "0.7"))
        self._last_stats_request = 0
        # --- Anti-oscilacion (Hallazgo 5, ver experimentos.tex) ---
        # _macpair_rates: tasa medida por par (eth_src, eth_dst) via flow-stats
        #   periodicos. Sirve para la AUTO-EXCLUSION: al re-evaluar un flujo,
        #   restar su propio trafico de los enlaces de su ruta actual (si no,
        #   el flujo "huye de si mismo" y la congestion viaja con el).
        # _last_route: ultima ruta elegida por par de switches (sin TTL), para
        #   saber de que ruta descontar y para aplicar HISTERESIS: solo se
        #   cambia de ruta si la mejora supera un umbral.
        self._macpair_rates = {}
        self._flowstat_prev = {}
        self._recent_install = {}
        self._last_route = {}
        self._hyst_abs = float(os.environ.get("ROUTENET_HYST_ABS", "0.5"))
        self._hyst_rel = float(os.environ.get("ROUTENET_HYST_REL", "0.25"))
        # Penalizacion heuristica por congestion (ver _congestion_penalty).
        # 0 = desactivada: decide SOLO el D del modelo.
        self._penalty_weight = float(os.environ.get("ROUTENET_CONGESTION_PENALTY", "4.0"))
        self._penalty_threshold = float(os.environ.get("ROUTENET_CONGESTION_THRESHOLD", "0.7"))
        # Sondeo PERIODICO de contadores de puerto, desacoplado de packet_in
        # (Hallazgo 2 del Experimento 1, ver experimentos.tex): el sondeo que
        # vive dentro de packet_in_handler deja de dispararse cuando los flows
        # ya estan instalados (no llegan packet_in), y la telemetria de trafico
        # que consume RouteNet se queda con lecturas viejas o con el valor de
        # respaldo sintetico. Este hilo garantiza datos frescos cada
        # _port_poll_interval segundos aunque no haya packet_in.
        self._poll_thread = hub.spawn(self._port_poll_loop)
        self._init_discovery()
        self._debug_trace("controller_init_complete")
        self.logger.info("Controlador RouteNet-Fermi con politica min delay + congestion listo")

    def _port_poll_loop(self):
        while True:
            hub.sleep(self._port_poll_interval / 2.0)
            now = time.time()
            if now - self._last_stats_request < self._port_poll_interval / 2.0:
                continue
            self._last_stats_request = now
            for dp in list(self.datapaths.values()):
                try:
                    self._request_port_stats(dp)
                    dp.send_msg(dp.ofproto_parser.OFPFlowStatsRequest(dp))
                except Exception:
                    pass

    @staticmethod
    def _debug_trace(message):
        """Traza de depuracion, DESACTIVADA por defecto.

        Escribia en CADA packet_in el JSON completo de los 8 caminos
        candidatos a /tmp/routenet-controller-debug.log. En corridas de
        recoleccion (horas de trafico intenso) llego a 6.3 GB y lleno el tmpfs
        de /tmp (7.4 GB), dejando al controlador inservible y arruinando en
        silencio dos lotes de recoleccion completos (escenarios 250+, todos con
        cero paquetes capturados). Ahora hay que pedirla explicitamente y
        conviene apuntarla FUERA de /tmp:
            ROUTENET_DEBUG_TRACE_FILE=/ruta/en/disco/traza.log
        """
        if not _DEBUG_TRACE_FILE:
            return
        try:
            with open(_DEBUG_TRACE_FILE, "a", encoding="utf-8") as handle:
                handle.write(message + "\n")
        except Exception:
            pass

    def _format_path_decision(self, src_mac, dst_mac, src_switch, dst_switch, path, details):
        src_name = self._host_label(src_mac)
        dst_name = self._host_label(dst_mac)
        return f"{src_name} -> {dst_name} | camino: {' -> '.join(path)}"

    def _host_label(self, mac_address):
        learned = self.mac_to_host.get(mac_address)
        if learned:
            return learned

        parts = mac_address.split(":")
        if len(parts) == 6:
            try:
                value = int("".join(parts), 16)
            except ValueError:
                return mac_address
            host_index = value - self.host_mac_offset
            if host_index > 0:
                return f"h{host_index}"
        return mac_address

    def _mac_from_host_index(self, host_index):
        raw = f"{host_index + self.host_mac_offset:012x}"
        return ":".join(raw[index:index + 2] for index in range(0, 12, 2))


    def _init_discovery(self):
        self._probed_switches = set()
        self._preload_static_config()

    def _preload_static_config(self):
        # Router: ubicacion + ARP proxy
        router_mac = "00:00:00:00:00:01"
        router_port = len(ADJACENCY_PORTS[CENTRAL_SWITCH]) + 1
        self.host_locations[router_mac] = (CENTRAL_SWITCH, router_port)
        self.static_macs.add(router_mac)
        self.mac_to_host[router_mac] = "r1"
        self.host_ips["r1"] = "10.0.255.254"
        self.ip_to_host["10.0.255.254"] = "r1"
        self.ip_to_mac["10.0.255.254"] = router_mac
        self.ip_to_host[SERVER_PUBLIC_GATEWAY_IP] = "r1"
        self.ip_to_mac[SERVER_PUBLIC_GATEWAY_IP] = router_mac
        self.ip_to_host[INET_GATEWAY_IP] = "r1"
        self.ip_to_mac[INET_GATEWAY_IP] = router_mac

        # Servidores: ubicacion + ARP proxy
        server_port_offsets = {}
        server_mac_index = 1
        for server_name, switch_name, server_ip_with_mask in build_server_plan():
            server_ip = server_ip_with_mask.split("/", 1)[0]
            mac = self._mac_from_host_index(server_mac_index)
            if switch_name not in server_port_offsets:
                switch_adj = ADJACENCY_PORTS.get(switch_name, {})
                server_port_offsets[switch_name] = len(switch_adj) + 1 + self.hosts_per_switch
            server_port = server_port_offsets[switch_name]
            server_port_offsets[switch_name] += 1
            self.host_locations[mac] = (switch_name, server_port)
            self.static_macs.add(mac)
            self.mac_to_host[mac] = server_name
            self.host_ips[server_name] = server_ip
            self.ip_to_host[server_ip] = server_name
            self.ip_to_mac[server_ip] = mac
            server_mac_index += 1

        # Hosts inet: ubicacion en s30
        inet_base_port = len(ADJACENCY_PORTS[CENTRAL_SWITCH]) + 2
        inet_mac_index = server_mac_index
        for i, (inet_name, switch_name, inet_ip_with_mask) in enumerate(build_inet_plan()):
            inet_ip = inet_ip_with_mask.split("/", 1)[0]
            mac = self._mac_from_host_index(inet_mac_index)
            inet_port = inet_base_port + i
            self.host_locations[mac] = (switch_name, inet_port)
            self.static_macs.add(mac)
            self.mac_to_host[mac] = inet_name
            self.host_ips[inet_name] = inet_ip
            self.ip_to_host[inet_ip] = inet_name
            self.ip_to_mac[inet_ip] = mac
            inet_mac_index += 1

        self.logger.info(
            "Config estatica precargada: %s servidores, %s inet, 1 router",
            len(build_server_plan()), len(build_inet_plan()),
        )

# Rutas h->r1->server se instalan bajo demanda via shortest-path rapido

    def _discover_hosts_on_switch(self, switch_name, datapath):
        if switch_name in self._probed_switches:
            return
        self._probed_switches.add(switch_name)

        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto

        # Identificar puertos de acceso (no inter-switch)
        switch_ports = set(ADJACENCY_PORTS.get(switch_name, {}).values())
        max_port = len(ADJACENCY_PORTS.get(switch_name, {})) + self.hosts_per_switch + 10

        for port in range(1, max_port + 1):
            if port in switch_ports:
                continue
            # Enviar ARP probe por cada IP de servidor conocida
            for server_ip in self.ip_to_mac:
                if not server_ip.startswith("148.228.16.") and not server_ip.startswith("203.0.113."):
                    continue
                target_mac = self.ip_to_mac.get(server_ip)
                if not target_mac:
                    continue
                arp_pkt = packet.Packet()
                arp_pkt.add_protocol(
                    ethernet.ethernet(
                        ethertype=ether_types.ETH_TYPE_ARP,
                        dst="ff:ff:ff:ff:ff:ff",
                        src="00:00:00:00:00:ff",
                    )
                )
                arp_pkt.add_protocol(
                    arp.arp(
                        opcode=arp.ARP_REQUEST,
                        src_mac="00:00:00:00:00:ff",
                        src_ip="10.0.255.253",
                        dst_mac="00:00:00:00:00:00",
                        dst_ip=server_ip,
                    )
                )
                arp_pkt.serialize()
                actions = [parser.OFPActionOutput(port)]
                out = parser.OFPPacketOut(
                    datapath=datapath,
                    buffer_id=ofproto.OFP_NO_BUFFER,
                    in_port=ofproto.OFPP_ANY,
                    actions=actions,
                    data=arp_pkt.data,
                )
                datapath.send_msg(out)

        # Enviar ARP probe para el router en cada puerto de acceso
        for port in range(1, max_port + 1):
            if port in switch_ports:
                continue
            arp_pkt = packet.Packet()
            arp_pkt.add_protocol(
                ethernet.ethernet(
                    ethertype=ether_types.ETH_TYPE_ARP,
                    dst="ff:ff:ff:ff:ff:ff",
                    src="00:00:00:00:00:ff",
                )
            )
            arp_pkt.add_protocol(
                arp.arp(
                    opcode=arp.ARP_REQUEST,
                    src_mac="00:00:00:00:00:ff",
                    src_ip="10.0.255.253",
                    dst_mac="00:00:00:00:00:00",
                    dst_ip="10.0.255.254",
                )
            )
            arp_pkt.serialize()
            actions = [parser.OFPActionOutput(port)]
            out = parser.OFPPacketOut(
                datapath=datapath,
                buffer_id=ofproto.OFP_NO_BUFFER,
                in_port=ofproto.OFPP_ANY,
                actions=actions,
                data=arp_pkt.data,
            )
            datapath.send_msg(out)

        self.logger.info("Probe de descubrimiento lanzado en switch %s", switch_name)
        self._debug_trace(f"discovery_probe switch={switch_name} ports_probed={max_port - len(switch_ports)}")

    def _on_host_discovered(self, mac, switch_name, port):
        if mac in self._discovered_hosts:
            return
        self._discovered_hosts.add(mac)

        host_name = self._host_label(mac)
        self.logger.info("Host descubierto: %s (%s) en %s:%s", host_name, mac, switch_name, port)
        self._debug_trace(f"host_discovered mac={mac} host={host_name} switch={switch_name} port={port}")

        # Instalar ruta rapida (shortest-hop) hacia r1, sin RouteNet
        r1_mac = "00:00:00:00:00:01"
        if mac != r1_mac and r1_mac in self.host_locations:
            try:
                self._fast_install_bidirectional(mac, r1_mac)
                self._debug_trace(f"fast_install host_to_r1 host={host_name} mac={mac}")
            except Exception as exc:
                self._debug_trace(f"fast_install_failed host_to_r1 host={host_name} err={exc}")

        # Las rutas h->server pasan por r1, ya instaladas en _preload_static_config

    def _shortest_path(self, src_switch, dst_switch):
        if src_switch == dst_switch:
            return [src_switch]
        working_tree = self.tree_graph.copy()
        for a, b in list(self.saturated_links):
            if working_tree.has_edge(a, b):
                working_tree.remove_edge(a, b)
        try:
            return nx.shortest_path(working_tree, src_switch, dst_switch)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def _fast_install_bidirectional(self, src_mac, dst_mac):
        # Guard anti-tormenta (Hallazgo 6, ver experimentos.tex): a alta tasa,
        # un flujo sin regla genera MILES de packet_in/s; reinstalar los flows
        # de todo el camino y re-registrar la decision en CADA uno ahoga el
        # event loop (single-thread) y los flow-mods nunca salen -> agujero
        # negro permanente + decisiones a GB/hora. Si este par se instalo hace
        # <2 s, los flow-mods ya estan en vuelo: devolver el resultado cacheado
        # (el caller solo hace packet-out) sin reinstalar ni re-registrar.
        now = time.time()
        recent = self._recent_install.get((src_mac, dst_mac))
        if recent is not None and now - recent["ts"] < 2.0:
            cached = dict(recent["result"])
            cached["already_installed"] = True
            return cached

        src_switch, src_port = self.host_locations[src_mac]
        dst_switch, dst_port = self.host_locations[dst_mac]

        # RouteNet decide la ruta en CADA flujo (ya no se usa el arbol de
        # expansion como fast-path). El cache por par de switches en choose_path
        # evita recomputar la inferencia para flujos equivalentes.
        forward_path, forward_details = self.choose_path(src_switch, dst_switch, src_mac, dst_mac)
        reverse_path, reverse_details = self.choose_path(dst_switch, src_switch, dst_mac, src_mac)
        fwd_ok = self.install_path(self.datapaths, forward_path, src_mac, dst_mac, dst_port)
        rev_ok = self.install_path(self.datapaths, reverse_path, dst_mac, src_mac, src_port)
        result = {
            "forward_installed": fwd_ok, "reverse_installed": rev_ok,
            "forward_path": forward_path, "reverse_path": reverse_path,
            "src_switch": src_switch, "dst_switch": dst_switch,
            "src_port": src_port, "dst_port": dst_port,
            "forward_details": forward_details,
            "reverse_details": reverse_details,
            "already_installed": False,
        }
        if fwd_ok:
            self._recent_install[(src_mac, dst_mac)] = {"ts": now, "result": result}
        return result


    def _port_stat_key(self, switch_name, port):
        return (switch_name, port)

    def _get_port_utilization(self, switch_name, peer_switch):
        """Lectura PURA de la utilizacion del puerto (0..1).

        La tasa se calcula entre REPLICAS CONSECUTIVAS de port-stats (en
        _handle_port_stats_reply), no aqui. La version anterior calculaba el
        delta de bytes perezosamente en cada lectura y ademas lo reseteaba:
        dos lecturas entre dos replicas -> la segunda daba 0, y el modelo
        recibia utilizaciones alternando entre 0 y el valor real (Hallazgo 3
        del Experimento 2, ver experimentos.tex)."""
        port = ADJACENCY_PORTS.get(switch_name, {}).get(peer_switch)
        if port is None:
            return 0.0
        stats = self._port_stats.get(self._port_stat_key(switch_name, port))
        if stats is None:
            # Sin replicas aun (solo los primeros ~5 s tras conectar el switch,
            # gracias al sondeo periodico). 0.0 honesto en vez del antiguo
            # valor sintetico ~0.38: la telemetria que ve el modelo es siempre
            # medida o cero, nunca inventada.
            return 0.0
        return stats.get("utilization", 0.0)

    def _check_tree_saturation(self):
        for u, v in self.tree_graph.edges():
            if (u, v) in self.saturated_links:
                continue
            util = self._get_port_utilization(u, v)
            if util >= self.tree_saturation_threshold:
                self.saturated_links.add((u, v))
                self.saturated_links.add((v, u))
                self.logger.info("Enlace del arbol saturado: %s <-> %s (util=%.2f)", u, v, util)
                self._debug_trace(f"tree_link_saturated {u}<->{v} util={util:.3f}")

    def _link_telemetry(self, path, exclude_bps=0.0, exclude_links=None):
        """Telemetria por enlace del camino, para el payload de prediccion.

        capacity y T deben ser REALES (derivados de los mismos contadores de
        OVS que usa _get_port_utilization), no una capacidad ficticia fija:
        el adaptador de RouteNet-Fermi los usa directamente como 'capacity' y
        'traffic' de la entrada del modelo (ver routenet_fermi_adapter.py).
        Antes esta funcion reportaba speed_mbps=1000 fijo para TODOS los
        enlaces (aunque los reales son de 100 Mbps via tc), lo que desviaba
        la capacidad que ve el modelo en 10x de la real.
        """
        telemetry = []
        exclude_links = exclude_links or set()
        for switch_a, switch_b in zip(path, path[1:]):
            util = self._get_port_utilization(switch_a, switch_b)
            port = ADJACENCY_PORTS.get(switch_a, {}).get(switch_b)
            stats = self._port_stats.get(self._port_stat_key(switch_a, port)) if port is not None else None
            capacity_mbps = (stats.get("capacity_bps", 100_000_000) if stats else 100_000_000) / 1e6
            if (switch_a, switch_b) in exclude_links and exclude_bps > 0:
                # auto-exclusion: este enlace carga hoy el trafico del propio
                # flujo que se esta re-evaluando; se descuenta para evaluar
                # "la red sin mi" (Hallazgo 5)
                util = max(0.0, util - exclude_bps / (capacity_mbps * 1e6))
            throughput_mbps = util * capacity_mbps
            free_bandwidth = max(0.0, capacity_mbps - throughput_mbps)
            queue_len = min(50.0, max(0.0, util * 40.0))
            telemetry.append(
                {
                    "D": min(100.0, 1.0 + util * 5.0 + queue_len / 3.0),
                    "J": min(20.0, 0.3 + util * 0.8 + queue_len / 12.0),
                    "Q": queue_len,
                    "B": free_bandwidth,
                    "T": throughput_mbps,
                    "capacity": capacity_mbps,
                    "queue_size": 50.0,
                    "packets": 1.0,
                    "utilization": util,
                }
            )
        return telemetry

    def _request_port_stats(self, datapath):
        parser = datapath.ofproto_parser
        req = parser.OFPPortStatsRequest(datapath, 0, datapath.ofproto.OFPP_ANY)
        datapath.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_reply_handler(self, ev):
        """Tasa por par (eth_src, eth_dst) entre replicas consecutivas.

        Todos los switches del camino ven los mismos bytes del flujo, asi que
        basta la lectura mas reciente de cualquiera de ellos. Alimenta la
        auto-exclusion de choose_path (Hallazgo 5)."""
        msg = ev.msg
        dpid = msg.datapath.id
        now = time.time()
        for stat in msg.body:
            try:
                src = stat.match["eth_src"]
                dst = stat.match["eth_dst"]
            except Exception:
                continue  # flujos sin par MAC (table-miss, ARP, etc.)
            key = (dpid, src, dst)
            prev = self._flowstat_prev.get(key)
            self._flowstat_prev[key] = (stat.byte_count, now)
            if prev is None:
                continue
            elapsed = max(now - prev[1], 0.1)
            bps = max(0.0, (stat.byte_count - prev[0]) * 8.0 / elapsed)
            self._macpair_rates[(src, dst)] = {"bps": bps, "ts": now}
            if bps > 1e6:
                self._debug_trace(f"flowrate dpid={dpid} {src}->{dst} "
                                  f"bps={bps/1e6:.1f}M")

    def _pair_own_rate(self, src_switch, dst_switch):
        """Trafico (bps) que actualmente cursa por la ruta instalada del par de
        switches: la suma de las tasas de los pares MAC cuyos extremos cuelgan
        de esos switches. Es lo que hay que DESCONTAR al re-evaluar."""
        now = time.time()
        total = 0.0
        for (src_mac, dst_mac), rec in list(self._macpair_rates.items()):
            if now - rec["ts"] > 30.0:
                continue
            loc_s = self.host_locations.get(src_mac)
            loc_d = self.host_locations.get(dst_mac)
            if loc_s and loc_d and loc_s[0] == src_switch and loc_d[0] == dst_switch:
                total += rec["bps"]
        return total

    def _handle_port_stats_reply(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        switch_name = DPID_TO_SWITCH.get(f"{datapath.id:016x}")
        if not switch_name:
            return
        now = time.time()
        for stat in msg.body:
            port_no = stat.port_no
            key = self._port_stat_key(switch_name, port_no)
            prev = self._port_stats.get(key)
            capacity_bps = 100_000_000
            # Tasa entre replicas consecutivas: la unica ventana en la que los
            # contadores de OVS realmente avanzan (Hallazgo 3, ver docstring de
            # _get_port_utilization).
            if prev and "_reply_time" in prev:
                elapsed = max(now - prev["_reply_time"], 0.1)
                bps = max(0, (stat.tx_bytes - prev.get("tx_bytes", stat.tx_bytes)) * 8) / elapsed
                util = min(1.0, bps / capacity_bps)
            else:
                util = 0.0
            self._port_stats[key] = {
                "tx_bytes": stat.tx_bytes,
                "rx_bytes": stat.rx_bytes,
                "tx_packets": stat.tx_packets,
                "rx_packets": stat.rx_packets,
                "duration_sec": stat.duration_sec,
                "capacity_bps": capacity_bps,
                "utilization": util,
                "_reply_time": now,
            }
            peer = NEIGHBOR_BY_PORT.get(switch_name, {}).get(port_no)
            if peer:
                self.dataset.write_link_utilization({
                    "switch": switch_name, "port": port_no,
                    "peer": peer, "utilization": util,
                    "capacity_kbps": 100_000,
                    "available_kbps": 100_000 * (1.0 - util),
                })

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats_reply_handler(self, ev):
        self._handle_port_stats_reply(ev)
        # NO re-pedir stats aqui: re-pedir sin throttle creaba un bucle
        # reply->request->reply a maxima velocidad que escribia
        # link_utilization.jsonl sin limite (llego a 80GB en ~9h y lleno el
        # disco, matando la corrida). El polling periodico lo maneja
        # packet_in_handler cada _port_poll_interval (10s). Si no hay trafico,
        # no hay packet_in -> no se sondea -> no crece el log (deseado).
        self._check_tree_saturation()

    def add_flow(self, datapath, priority, match, actions, buffer_id=None, hard_timeout=0):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        instructions = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]

        if buffer_id is not None:
            mod = parser.OFPFlowMod(
                datapath=datapath,
                buffer_id=buffer_id,
                priority=priority,
                match=match,
                instructions=instructions,
                hard_timeout=hard_timeout,
            )
        else:
            mod = parser.OFPFlowMod(
                datapath=datapath,
                priority=priority,
                match=match,
                instructions=instructions,
                hard_timeout=hard_timeout,
            )
        datapath.send_msg(mod)

    def delete_flows(self, datapath):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        mod = parser.OFPFlowMod(
            datapath=datapath,
            command=ofproto.OFPFC_DELETE,
            out_port=ofproto.OFPP_ANY,
            out_group=ofproto.OFPG_ANY,
            priority=1,
            match=parser.OFPMatch(),
        )
        datapath.send_msg(mod)

    def install_default_controller_flow(self, datapath):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)]
        self.add_flow(datapath, 0, match, actions)

    def _forwarding_graph(self):
        return self.graph

    def _candidate_paths(self, src_switch, dst_switch):
        graph = self._forwarding_graph()
        if not nx.has_path(graph, src_switch, dst_switch):
            graph = self.graph

        return list(
            islice(
                nx.shortest_simple_paths(graph, src_switch, dst_switch),
                self.max_candidate_paths,
            )
        )

    def _build_prediction_payload(self, path, src_mac, dst_mac,
                                  exclude_bps=0.0, exclude_links=None):
        return {
            "path": path,
            "src_mac": src_mac,
            "dst_mac": dst_mac,
            "topology_edges": SWITCH_LINKS,
            "normalization_bounds": NORMALIZATION_BOUNDS,
            "telemetry": self._link_telemetry(path, exclude_bps, exclude_links),
        }

    def _congestion_penalty(self, path, exclude_bps=0.0, exclude_links=None):
        """Penalizacion heuristica por congestion, ADICIONAL al D del modelo.

        Nota de diseno: es REDUNDANTE con el modelo --- el retardo que estima
        RouteNet ya ES, en su mayor parte, espera en colas (congestion). Se
        heredo del controlador original, de cuando no habia un modelo fiable, y
        actua como red de seguridad. Con el modelo entrenado y la carga por
        enlace correcta (Hallazgo 10), el modelo distingue la congestion por si
        solo, y esta penalizacion cuenta la congestion DOS VECES ademas de
        mezclar escalas (un numero inventado con milisegundos estimados).
        ROUTENET_CONGESTION_PENALTY=0 la desactiva para que decida solo el
        modelo (ver Experimento 6 en experimentos.tex)."""
        if self._penalty_weight <= 0.0:
            return 0.0
        exclude_links = exclude_links or set()
        penalty = 0.0
        for a, b in zip(path, path[1:]):
            util = self._get_port_utilization(a, b)
            if (a, b) in exclude_links and exclude_bps > 0:
                stats = self._port_stats.get(
                    self._port_stat_key(a, ADJACENCY_PORTS.get(a, {}).get(b)))
                cap = stats.get("capacity_bps", 100_000_000) if stats else 100_000_000
                util = max(0.0, util - exclude_bps / cap)
            if util >= self._penalty_threshold:
                penalty += self._penalty_weight * util
        return penalty

    def choose_path(self, src_switch, dst_switch, src_mac, dst_mac):
        if src_switch == dst_switch:
            details = {"delay": 0.0, "congestion_penalty": 0.0}
            if self.calibrator.enabled:
                details["CalibratedDelay"] = 0.0
            return [src_switch], details

        cache_key = (src_switch, dst_switch)
        cached = self._path_cache.get(cache_key)
        if cached is not None:
            cached_path, cached_details, cached_ts = cached
            if time.time() - cached_ts < self._path_cache_ttl:
                return cached_path, cached_details

        src_name = self._host_label(src_mac)
        dst_name = self._host_label(dst_mac)
        src_profile = classify_node_profile(src_name)
        dst_profile = classify_node_profile(dst_name)
        category = self._flow_category(src_name, dst_name)
        phase = current_phase_name(time.time() - self.dataset.started_at)
        # Auto-exclusion (Hallazgo 5): si este par ya tiene ruta instalada, su
        # propio trafico esta sentado en los enlaces de esa ruta; se descuenta
        # de la telemetria de TODOS los candidatos (la carga se movera con el
        # flujo, no debe contar como congestion ajena).
        prev_route = self._last_route.get(cache_key)
        own_bps = self._pair_own_rate(src_switch, dst_switch) if prev_route else 0.0
        exclude_links = set(zip(prev_route, prev_route[1:])) if prev_route else set()
        self._debug_trace(f"choose_path {src_switch}->{dst_switch} prev={prev_route} "
                          f"own={own_bps/1e6:.2f}M rates={len(self._macpair_rates)}")
        evaluated_paths = []
        for path in self._candidate_paths(src_switch, dst_switch):
            payload = self._build_prediction_payload(path, src_mac, dst_mac,
                                                     own_bps, exclude_links)
            metrics = self.runtime.predict_path_metrics(payload)
            congestion = self._congestion_penalty(path, own_bps, exclude_links)
            delay = metrics["D"] + congestion
            details = {
                "metrics": metrics,
                "delay": delay,
                "congestion_penalty": congestion,
                "phase": phase,
                "src_profile": src_profile,
                "dst_profile": dst_profile,
                "category": category,
                "hops": max(0, len(path) - 1),
            }

            if self.calibrator.enabled:
                calibrated_delay = self.calibrator.predict(
                    {"values": {
                        "phase": phase,
                        "src_profile": src_profile,
                        "dst_profile": dst_profile,
                        "category": category,
                        "hops": details["hops"],
                        "candidate_count": len(path),
                        "D": metrics["D"],
                        "J": metrics["J"],
                        "Q": metrics["Q"],
                        "B": metrics["B"],
                        "T": metrics["T"],
                        "congestion_penalty": congestion,
                    }}
                )
                details["CalibratedDelay"] = calibrated_delay
                decision_cost = calibrated_delay
            else:
                decision_cost = delay

            details["DecisionCost"] = decision_cost
            evaluated_paths.append((decision_cost, path, details))

        evaluated_paths.sort(key=lambda item: (item[0], len(item[1])))
        _, best_path, best_details = evaluated_paths[0]
        # Histeresis (Hallazgo 5): solo abandonar la ruta actual si la mejora
        # supera un umbral absoluto Y relativo; evita el ping-pong por empates
        # ruidosos entre candidatos casi iguales.
        if prev_route is not None and best_path != prev_route:
            prev_entry = next((e for e in evaluated_paths if e[1] == prev_route), None)
            if prev_entry is not None:
                best_cost = evaluated_paths[0][0]
                prev_cost = prev_entry[0]
                if (prev_cost - best_cost) <= max(self._hyst_abs,
                                                  self._hyst_rel * prev_cost):
                    _, best_path, best_details = prev_entry
                    best_details["hysteresis_hold"] = True
        best_details["own_rate_bps"] = own_bps
        self._last_route[cache_key] = best_path
        best_details["candidate_count"] = len(evaluated_paths)
        self._path_cache[cache_key] = (best_path, best_details, time.time())
        best_details["candidate_paths"] = [
            {
                "path": path,
                "decision_cost": cost,
                "delay": details.get("delay"),
                "calibrated_delay": details.get("CalibratedDelay"),
                "metrics": details.get("metrics", {}),
            }
            for cost, path, details in evaluated_paths
        ]
        return best_path, best_details

    def install_path(self, datapaths, path, src_mac, dst_mac, dst_port):
        for index, switch_name in enumerate(path):
            datapath = datapaths.get(switch_name)
            if datapath is None:
                self._debug_trace(
                    f"install_path_missing_datapath switch={switch_name} "
                    f"path={' -> '.join(path)} src={src_mac} dst={dst_mac}"
                )
                return False

            parser = datapath.ofproto_parser
            if index == len(path) - 1:
                out_port = dst_port
            else:
                next_hop = path[index + 1]
                out_port = ADJACENCY_PORTS[switch_name][next_hop]

            match = parser.OFPMatch(eth_src=src_mac, eth_dst=dst_mac)
            actions = [parser.OFPActionOutput(out_port)]
            # hard_timeout: los flows de camino caducan periodicamente para que
            # cada flujo activo VUELVA a disparar packet_in -> choose_path ->
            # _record_decision. Sin esto, los flows instalados en el arranque
            # (antes de la fase de sondas) suprimen el packet_in de la sonda y su
            # par de switches nunca se registra (cobertura solo ~13/29 switches).
            self.add_flow(datapath, 10, match, actions,
                          hard_timeout=ROUTE_FLOW_HARD_TIMEOUT)

        return True

    def install_bidirectional_paths(self, src_mac, dst_mac):
        src_switch, src_port = self.host_locations[src_mac]
        dst_switch, dst_port = self.host_locations[dst_mac]

        forward_path, forward_details = self.choose_path(src_switch, dst_switch, src_mac, dst_mac)
        reverse_path, reverse_details = self.choose_path(dst_switch, src_switch, dst_mac, src_mac)

        forward_installed = self.install_path(self.datapaths, forward_path, src_mac, dst_mac, dst_port)
        reverse_installed = self.install_path(self.datapaths, reverse_path, dst_mac, src_mac, src_port)

        return {
            "forward_installed": forward_installed,
            "reverse_installed": reverse_installed,
            "forward_path": forward_path,
            "reverse_path": reverse_path,
            "forward_details": forward_details,
            "reverse_details": reverse_details,
            "src_switch": src_switch,
            "dst_switch": dst_switch,
            "src_port": src_port,
            "dst_port": dst_port,
        }

    def _flow_category(self, src_name, dst_name):
        if dst_name == "r1":
            return "to_router"
        if src_name == "r1":
            return "from_router"
        if src_name.startswith("srv") or dst_name.startswith("srv"):
            return "internal_server"
        if src_name.startswith("h") and dst_name.startswith("h"):
            return "host_to_host"
        return "other"

    def _record_decision(self, src_mac, dst_mac, install_result):
        src_name = self._host_label(src_mac)
        dst_name = self._host_label(dst_mac)
        forward_details = install_result["forward_details"]
        reverse_details = install_result["reverse_details"]
        record = {
            "src_mac": src_mac,
            "dst_mac": dst_mac,
            "src_name": src_name,
            "dst_name": dst_name,
            "src_profile": classify_node_profile(src_name),
            "dst_profile": classify_node_profile(dst_name),
            "category": self._flow_category(src_name, dst_name),
            "src_switch": install_result["src_switch"],
            "dst_switch": install_result["dst_switch"],
            "forward_path": install_result["forward_path"],
            "reverse_path": install_result["reverse_path"],
            "forward_hops": max(0, len(install_result["forward_path"]) - 1),
            "reverse_hops": max(0, len(install_result["reverse_path"]) - 1),
            "forward_delay": forward_details.get("delay", 0.0),
            "reverse_delay": reverse_details.get("delay", 0.0),
            "forward_congestion_penalty": forward_details.get("congestion_penalty", 0.0),
            "reverse_congestion_penalty": reverse_details.get("congestion_penalty", 0.0),
            "forward_calibrated_delay": forward_details.get("CalibratedDelay"),
            "reverse_calibrated_delay": reverse_details.get("CalibratedDelay"),
            "forward_metrics": forward_details.get("metrics", {}),
            "reverse_metrics": reverse_details.get("metrics", {}),
            "forward_norm": {
                key: value for key, value in forward_details.items() if key.endswith("_prime")
            },
            "reverse_norm": {
                key: value for key, value in reverse_details.items() if key.endswith("_prime")
            },
            "forward_candidate_count": forward_details.get("candidate_count", 0),
            "reverse_candidate_count": reverse_details.get("candidate_count", 0),
            "forward_candidates": forward_details.get("candidate_paths", []),
            "reverse_candidates": reverse_details.get("candidate_paths", []),
            "forward_decision_cost": forward_details.get("DecisionCost", forward_details.get("delay", 0.0)),
            "reverse_decision_cost": reverse_details.get("DecisionCost", reverse_details.get("delay", 0.0)),
                        "forward_installed": install_result["forward_installed"],
            "reverse_installed": install_result["reverse_installed"],
        }
        self.dataset.write_decision(record)

    def _send_arp_reply(self, datapath, out_port, src_mac, src_ip, dst_mac, dst_ip):
        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto

        arp_reply = packet.Packet()
        arp_reply.add_protocol(
            ethernet.ethernet(
                ethertype=ether_types.ETH_TYPE_ARP,
                dst=dst_mac,
                src=src_mac,
            )
        )
        arp_reply.add_protocol(
            arp.arp(
                opcode=arp.ARP_REPLY,
                src_mac=src_mac,
                src_ip=src_ip,
                dst_mac=dst_mac,
                dst_ip=dst_ip,
            )
        )
        arp_reply.serialize()

        actions = [parser.OFPActionOutput(out_port)]
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=ofproto.OFP_NO_BUFFER,
            in_port=ofproto.OFPP_ANY,
            actions=actions,
            data=arp_reply.data,
        )
        datapath.send_msg(out)

    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def state_change_handler(self, ev):
        datapath = ev.datapath
        switch_name = DPID_TO_SWITCH.get(f"{datapath.id:016x}")
        if not switch_name:
            return

        if ev.state == MAIN_DISPATCHER:
            self.datapaths[switch_name] = datapath
        elif ev.state == DEAD_DISPATCHER:
            self.datapaths.pop(switch_name, None)

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        switch_name = DPID_TO_SWITCH.get(f"{datapath.id:016x}", f"dpid-{datapath.id:016x}")
        # Registrar aqui tambien el datapath evita depender solo de
        # EventOFPStateChange, que en esta topologia no siempre deja
        # poblado self.datapaths a tiempo para instalar la ruta completa.
        self.datapaths[switch_name] = datapath
        self._debug_trace(f"switch_features {switch_name} {datapath.id:016x}")
        self.logger.info("Switch conectado: %s (%016x)", switch_name, datapath.id)
        if datapath.id not in self.initialized_dpids:
            self.delete_flows(datapath)
            self.initialized_dpids.add(datapath.id)
        self.install_default_controller_flow(datapath)
        # Iniciar polling de estadisticas de puertos
        self._request_port_stats(datapath)
        # Lanzar descubrimiento de hosts (diferido 5s para dejar establecerse al switch)
        self._discover_hosts_on_switch(switch_name, datapath)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match["in_port"]
        dpid_hex = f"{datapath.id:016x}"
        switch_name = DPID_TO_SWITCH.get(dpid_hex)
        if switch_name is None:
            return

        # Registrar el datapath en CADA packet_in: no depender del timing de
        # switch_features/state_change. s30 (donde esta r1) se registraba tarde,
        # sepultado bajo la avalancha de packet_ins de arranque, por lo que TODO
        # flujo via r1/s30 fallaba la instalacion -> se inundaba -> el ARP resolvia
        # por flood -> no se volvia a disparar packet_in -> la decision NUNCA se
        # registraba. Registrar aqui garantiza datapath disponible para instalar.
        self.datapaths[switch_name] = datapath

        now = time.time()
        if now - self._last_stats_request > self._port_poll_interval:
            self._last_stats_request = now
            for dp in list(self.datapaths.values()):
                self._request_port_stats(dp)

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None or eth.ethertype == 0x88CC:
            return
        arp_pkt = pkt.get_protocol(arp.arp)

        src = eth.src
        dst = eth.dst
        self._debug_trace(f"packet_in switch={switch_name} src={src} dst={dst} in_port={in_port}")
        self.mac_to_port.setdefault(datapath.id, {})
        self.mac_to_port[datapath.id][src] = in_port

        # Solo aprender hosts desde puertos de acceso.
        # Si reaprendemos una MAC de host desde un enlace entre switches,
        # los bucles de la topologia corrompen el mapa host->switch.
        is_switch_uplink = in_port in NEIGHBOR_BY_PORT.get(switch_name, {})
        if not is_switch_uplink:
            learned_location = (switch_name, in_port)
            known_location = self.host_locations.get(src)
            self.host_locations[src] = learned_location
            if src not in self.mac_to_host:
                self.mac_to_host[src] = self._host_label(src)
            self._on_host_discovered(src, switch_name, in_port)
        else:
            self._debug_trace(f"ignore_relearn_from_uplink switch={switch_name} src={src} in_port={in_port}")

        if arp_pkt is not None:
            # Aprender de cualquier ARP (request o reply)
            if not is_switch_uplink:
                learned_location = (switch_name, in_port)
                self.host_locations[src] = learned_location
                if src not in self.mac_to_host:
                    self.mac_to_host[src] = self._host_label(src)
                self._on_host_discovered(src, switch_name, in_port)
        if arp_pkt is not None and arp_pkt.opcode == arp.ARP_REQUEST and arp_pkt.dst_ip in self.ip_to_mac:
            target_mac = self.ip_to_mac[arp_pkt.dst_ip]
            try:
                install_result = self._fast_install_bidirectional(src, target_mac)
                src_switch = install_result["src_switch"]
                dst_switch = install_result["dst_switch"]
                src_port = install_result["src_port"]
                dst_port = install_result["dst_port"]
                path = install_result["forward_path"]

                if install_result["forward_installed"] and switch_name == src_switch and in_port == src_port:
                    if not install_result.get("already_installed"):
                        self._record_decision(src, target_mac, install_result)
                    self._send_arp_reply(
                        datapath,
                        out_port=in_port,
                        src_mac=target_mac,
                        src_ip=arp_pkt.dst_ip,
                        dst_mac=src,
                        dst_ip=arp_pkt.src_ip,
                    )
                    self._debug_trace(
                        f"proxy_arp_reply src_ip={arp_pkt.dst_ip} dst_ip={arp_pkt.src_ip} "
                        f"src_mac={target_mac} dst_mac={src} path={' -> '.join(path)}"
                    )
                    return

                self._debug_trace(
                    f"forward_arp_request_suppressed src={src} target_mac={target_mac} "
                    f"switch={switch_name} src_switch={src_switch} in_port={in_port} src_port={src_port}"
                )
            except Exception as exc:
                self._debug_trace(f"proxy_arp_install_exception src={src} target_mac={target_mac} err={exc!r}")
            return

        if eth.ethertype == ether_types.ETH_TYPE_IPV6 or dst.startswith("33:33:"):
            self._debug_trace(f"drop_ipv6_or_multicast src={src} dst={dst}")
            return

        if dst in self.host_locations:
            try:
                install_result = self._fast_install_bidirectional(src, dst)
                src_switch = install_result["src_switch"]
                dst_switch = install_result["dst_switch"]
                src_port = install_result["src_port"]
                dst_port = install_result["dst_port"]
                path = install_result["forward_path"]
                details = install_result["forward_details"]
                self._debug_trace(
                    f"known_dst src_switch={src_switch} dst_switch={dst_switch} dst_port={dst_port}"
                )
                self._debug_trace(f"path={' -> '.join(path)} details={json.dumps(details, sort_keys=True)}")
                if install_result["forward_installed"]:
                    if not install_result.get("already_installed"):
                        self._record_decision(src, dst, install_result)
                    if switch_name != src_switch or in_port != src_port:
                        self._debug_trace(
                            f"suppress_duplicate_packetout switch={switch_name} src_switch={src_switch} "
                            f"in_port={in_port} src_port={src_port}"
                        )
                        return
                    if switch_name == dst_switch:
                        out_port = dst_port
                    else:
                        out_port = ADJACENCY_PORTS[switch_name][path[path.index(switch_name) + 1]]
                    readable_path = self._format_path_decision(src, dst, src_switch, dst_switch, path, details)
                    self.logger.info(readable_path)
                    self._debug_trace(readable_path)
                    self._debug_trace(f"installed src={src} dst={dst} out_port={out_port}")
                else:
                    out_port = ofproto.OFPP_FLOOD
                    self.logger.warning("No se pudo instalar la ruta completa para %s", dst)
                    self._debug_trace(f"install_failed src={src} dst={dst}")
            except Exception as exc:
                out_port = ofproto.OFPP_FLOOD
                self.logger.exception("Error calculando o instalando ruta para %s -> %s: %s", src, dst, exc)
                self._debug_trace(f"exception src={src} dst={dst} err={exc!r}")
                self._debug_trace(traceback.format_exc())
        elif dst == "ff:ff:ff:ff:ff:ff" or arp_pkt is not None:
            self._debug_trace(f"drop_broadcast_or_unknown_arp src={src} dst={dst}")
            return
        else:
            self._debug_trace(f"drop_unknown_dst src={src} dst={dst}")
            return

        actions = [parser.OFPActionOutput(out_port)]
        data = msg.data if msg.buffer_id == ofproto.OFP_NO_BUFFER else None
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=data,
        )
        datapath.send_msg(out)
