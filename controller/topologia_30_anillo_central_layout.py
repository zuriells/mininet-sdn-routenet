#!/usr/bin/env python3

from collections import defaultdict


GROUP_SIZES = [6, 7, 8, 8]
CENTRAL_SWITCH = "s30"
CONTROLLER_IP = "192.168.1.8"
CONTROLLER_PORT = 6653


def build_groups():
    groups = []
    current = 1
    for size in GROUP_SIZES:
        groups.append([f"s{index}" for index in range(current, current + size)])
        current += size
    return groups


GROUPS = build_groups()
GROUP_UPLINKS = [group[0] for group in GROUPS]
GROUP_NAMES = [f"g{index}" for index in range(1, len(GROUPS) + 1)]
GROUP_TO_SWITCHES = dict(zip(GROUP_NAMES, GROUPS))
GROUP_TO_UPLINK = dict(zip(GROUP_NAMES, GROUP_UPLINKS))

# Cada enlace entre grupos usa switches distintos del uplink al centro.
INTERGROUP_LINKS = [
    ("s2", "s8"),
    ("s9", "s15"),
    ("s16", "s23"),
    ("s24", "s3"),
]


def ring_edges(nodes):
    return [(nodes[index], nodes[(index + 1) % len(nodes)]) for index in range(len(nodes))]


def build_switch_links():
    links = []
    seen = set()

    def add_link(switch_a, switch_b):
        canonical = tuple(sorted((switch_a, switch_b)))
        if canonical in seen:
            return
        seen.add(canonical)
        links.append((switch_a, switch_b))

    for group in GROUPS:
        uplink = group[0]
        peripheral_switches = group[1:]
        add_link(uplink, CENTRAL_SWITCH)

        for switch in peripheral_switches:
            add_link(uplink, switch)

        for switch_a, switch_b in ring_edges(peripheral_switches):
            add_link(switch_a, switch_b)

    for switch_a, switch_b in INTERGROUP_LINKS:
        add_link(switch_a, switch_b)
    return links


SWITCH_LINKS = build_switch_links()
ALL_SWITCHES = [switch for group in GROUPS for switch in group] + [CENTRAL_SWITCH]
SWITCH_TO_DPID = {switch: f"{int(switch[1:]):016x}" for switch in ALL_SWITCHES}
DPID_TO_SWITCH = {dpid: switch for switch, dpid in SWITCH_TO_DPID.items()}


def build_port_maps():
    next_port = defaultdict(lambda: 1)
    ports_by_edge = {}
    adjacency = defaultdict(dict)
    neighbors_by_port = defaultdict(dict)

    for switch_a, switch_b in SWITCH_LINKS:
        port_a = next_port[switch_a]
        port_b = next_port[switch_b]
        next_port[switch_a] += 1
        next_port[switch_b] += 1

        ports_by_edge[(switch_a, switch_b)] = (port_a, port_b)
        adjacency[switch_a][switch_b] = port_a
        adjacency[switch_b][switch_a] = port_b
        neighbors_by_port[switch_a][port_a] = switch_b
        neighbors_by_port[switch_b][port_b] = switch_a

    return (
        dict(ports_by_edge),
        {node: dict(neighbors) for node, neighbors in adjacency.items()},
        {node: dict(neighbors) for node, neighbors in neighbors_by_port.items()},
    )


PORTS_BY_EDGE, ADJACENCY_PORTS, NEIGHBOR_BY_PORT = build_port_maps()


def validate_layout():
    if len(ALL_SWITCHES) != 30:
        raise ValueError(f"Se esperaban 30 switches y hay {len(ALL_SWITCHES)}")

    seen = set()
    for edge in SWITCH_LINKS:
        canonical = tuple(sorted(edge))
        if canonical in seen:
            raise ValueError(f"Enlace duplicado detectado: {edge}")
        seen.add(canonical)

    for group in GROUPS:
        uplink = group[0]
        if uplink == CENTRAL_SWITCH:
            raise ValueError("El uplink del grupo no puede ser el switch central")

        if len(group) > 2:
            peripheral_switches = group[1:]
            peripheral_edges = {
                tuple(sorted((switch_a, switch_b)))
                for switch_a, switch_b in SWITCH_LINKS
                if switch_a in peripheral_switches and switch_b in peripheral_switches
            }
            if len(peripheral_edges) != len(peripheral_switches):
                raise ValueError(
                    f"El anillo periferico del grupo {group} no tiene el numero esperado de enlaces"
                )

        for switch_a, switch_b in INTERGROUP_LINKS:
            if switch_a in group and switch_a == uplink:
                raise ValueError(f"El enlace intergrupo usa el uplink central {switch_a}")
            if switch_b in group and switch_b == uplink:
                raise ValueError(f"El enlace intergrupo usa el uplink central {switch_b}")


validate_layout()
