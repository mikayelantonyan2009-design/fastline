"""Diagnostic: listen for F1 UDP telemetry and print the real packet layout.

Run this (with the game streaming to the same port) when the normal recorder
misbehaves — e.g. an out-of-range player index. It prints, per packet id, the
packet length, player indices, and format, so the parser's car-count/stride
constants can be matched to what the game actually sends. It does not write any
CSV; stop it with Ctrl+C.

    python -m workspace.f1_probe            # default port 20777
    python -m workspace.f1_probe 20777
"""
import socket
import struct
import sys

from .f1_logger import PORT, HEADER_SIZE


def parse_header(data):
    (packet_format, game_year, major, minor, packet_version, packet_id,
     session_uid, session_time, frame_id, overall_frame,
     player_idx, secondary_idx) = struct.unpack_from("<HBBBBBQfIIBB", data, 0)
    return {
        "format": packet_format, "year": game_year, "id": packet_id,
        "player": player_idx, "secondary": secondary_idx,
    }


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    print(f"Probing F1 UDP on port {port}. Start driving; Ctrl+C to stop.\n")
    print(f"{'id':>3} {'length':>6} {'player':>6} {'2nd':>4} "
          f"{'fmt':>5} {'year':>4}   candidate player-index bytes "
          f"(offset:value)")

    seen = {}
    try:
        while True:
            data, _ = sock.recvfrom(4096)
            if len(data) < HEADER_SIZE:
                continue
            h = parse_header(data)
            key = (h["id"], len(data))
            if key in seen:
                continue
            seen[key] = True
            # dump the bytes near the documented player-index offset (27) so a
            # shifted header layout is easy to spot.
            window = {off: data[off] for off in range(24, 31) if off < len(data)}
            cand = " ".join(f"{o}:{v}" for o, v in window.items())
            print(f"{h['id']:>3} {len(data):>6} {h['player']:>6} "
                  f"{h['secondary']:>4} {h['format']:>5} {h['year']:>4}   {cand}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
