import heapq
import math

# Node koordinat nyata di Kota Kendari (Lat, Lon)
NODES_KENDARI = {
    "Kel. Sambuli (Zona Rawan Abeli)": (-3.9965, 122.6180),
    "Kel. Tobimeita (Zona Rawan Abeli)": (-3.9875, 122.5960),
    "Jembatan Teluk Kendari": (-3.9752, 122.5878),
    "Kel. Kendari Caddi / Kota Lama": (-3.9688, 122.5895),
    "Pelabuhan Nusantara (Titik Evakuasi 1)": (-3.9705, 122.5812),
    "Kel. Sodohoa (Kendari Barat)": (-3.9642, 122.5645),
    "Lapangan Benu-Benua (Titik Evakuasi 2)": (-3.9660, 122.5535),
    "Kel. Wawombalata (Zona Rawan Mandonga)": (-3.9565, 122.5365),
    "Kel. Mandonga (Zona Rawan)": (-3.9635, 122.5285),
    "Kantor Wali Kota Kendari (Titik Evakuasi 3)": (-3.9745, 122.5152),
    "Kel. Puuwatu (Zona Rawan)": (-3.9610, 122.4950),
    "RSUD Kota Kendari (Titik Evakuasi 4)": (-3.9885, 122.5015),
    "Jl. Bypass / MTQ Kendari": (-3.9810, 122.5315),
    "Jl. Poros Anduonohu": (-3.9980, 122.5540),
}

TITIK_EVAKUASI = [
    "Pelabuhan Nusantara (Titik Evakuasi 1)",
    "Lapangan Benu-Benua (Titik Evakuasi 2)",
    "Kantor Wali Kota Kendari (Titik Evakuasi 3)",
    "RSUD Kota Kendari (Titik Evakuasi 4)",
]

# Daftar ruas jalan antar-titik (jarak km & tingkat kerawanan lereng bawaan)
EDGES_KENDARI = [
    ("Kel. Sambuli (Zona Rawan Abeli)", "Kel. Tobimeita (Zona Rawan Abeli)", 3.1, "tinggi"),
    ("Kel. Sambuli (Zona Rawan Abeli)", "Jl. Poros Anduonohu", 7.4, "rendah"),
    ("Kel. Tobimeita (Zona Rawan Abeli)", "Jembatan Teluk Kendari", 2.2, "sedang"),
    ("Kel. Tobimeita (Zona Rawan Abeli)", "Jl. Poros Anduonohu", 5.6, "rendah"),
    ("Jembatan Teluk Kendari", "Kel. Kendari Caddi / Kota Lama", 1.3, "rendah"),
    ("Jembatan Teluk Kendari", "Pelabuhan Nusantara (Titik Evakuasi 1)", 1.5, "rendah"),
    ("Kel. Kendari Caddi / Kota Lama", "Pelabuhan Nusantara (Titik Evakuasi 1)", 1.1, "rendah"),
    ("Kel. Kendari Caddi / Kota Lama", "Kel. Sodohoa (Kendari Barat)", 3.2, "tinggi"),
    ("Kel. Sodohoa (Kendari Barat)", "Lapangan Benu-Benua (Titik Evakuasi 2)", 1.4, "rendah"),
    ("Kel. Sodohoa (Kendari Barat)", "Kel. Wawombalata (Zona Rawan Mandonga)", 3.6, "tinggi"),
    ("Lapangan Benu-Benua (Titik Evakuasi 2)", "Jl. Bypass / MTQ Kendari", 3.4, "rendah"),
    ("Kel. Wawombalata (Zona Rawan Mandonga)", "Kel. Mandonga (Zona Rawan)", 1.6, "tinggi"),
    ("Kel. Wawombalata (Zona Rawan Mandonga)", "Jl. Bypass / MTQ Kendari", 3.1, "sedang"),
    ("Kel. Mandonga (Zona Rawan)", "Kantor Wali Kota Kendari (Titik Evakuasi 3)", 2.3, "rendah"),
    ("Kel. Mandonga (Zona Rawan)", "Kel. Puuwatu (Zona Rawan)", 4.1, "sedang"),
    ("Kel. Puuwatu (Zona Rawan)", "Kantor Wali Kota Kendari (Titik Evakuasi 3)", 3.0, "rendah"),
    ("Kel. Puuwatu (Zona Rawan)", "RSUD Kota Kendari (Titik Evakuasi 4)", 3.8, "rendah"),
    ("Jl. Bypass / MTQ Kendari", "Kantor Wali Kota Kendari (Titik Evakuasi 3)", 2.1, "rendah"),
    ("Jl. Bypass / MTQ Kendari", "Jl. Poros Anduonohu", 3.9, "rendah"),
    ("Kantor Wali Kota Kendari (Titik Evakuasi 3)", "RSUD Kota Kendari (Titik Evakuasi 4)", 2.6, "rendah"),
]

def build_graph(status_peringatan="Waspada"):
    """
    Membangun graf berbiaya berdasarkan status peringatan model ML.
    Jika status 'Siaga' atau 'Awas', ruas jalan berkerawanan tinggi diberi penalti biaya 25x
    agar UCS menghindari jalur longsor.
    """
    graph = {node: [] for node in NODES_KENDARI}
    penalty_high = 25.0 if status_peringatan in ["Siaga", "Awas"] else 1.2
    penalty_med = 3.5 if status_peringatan == "Awas" else 1.0

    for u, v, dist_km, risk in EDGES_KENDARI:
        multiplier = 1.0
        if risk == "tinggi":
            multiplier = penalty_high
        elif risk == "sedang":
            multiplier = penalty_med

        cost = round(dist_km * multiplier, 2)
        graph[u].append((v, cost, dist_km, risk))
        graph[v].append((u, cost, dist_km, risk))
    return graph

def uniform_cost_search(start_node, goal_nodes, status_peringatan="Waspada"):
    graph = build_graph(status_peringatan)
    # Priority queue: (cumulative_cost, total_distance_km, current_node, path, edge_risks)
    pq = [(0.0, 0.0, start_node, [start_node], [])]
    visited = {}

    while pq:
        cost, dist, current, path, risks = heapq.heappop(pq)

        if current in goal_nodes:
            # Estimasi waktu tempuh evakuasi rata-rata 30 km/jam di jalur perkotaan
            est_minutes = round((dist / 30.0) * 60.0, 1)
            return {
                "tujuan": current,
                "rute": path,
                "total_biaya_ucs": round(cost, 2),
                "total_jarak_km": round(dist, 2),
                "estimasi_waktu_menit": est_minutes,
                "risiko_ruas": risks
            }

        if current in visited and visited[current] <= cost:
            continue
        visited[current] = cost

        for neighbor, edge_cost, edge_dist, risk in graph[current]:
            new_cost = cost + edge_cost
            if neighbor not in visited or new_cost < visited[neighbor]:
                heapq.heappush(
                    pq,
                    (new_cost, dist + edge_dist, neighbor, path + [neighbor], risks + [risk])
                )
    return None

if __name__ == "__main__":
    hasil = uniform_cost_search("Kel. Sambuli (Zona Rawan Abeli)", TITIK_EVAKUASI, "Awas")
    print("=== SIMULASI RUTE EVAKUASI UCS (STATUS: AWAS) ===")
    print(hasil)