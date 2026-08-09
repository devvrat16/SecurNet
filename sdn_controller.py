import csv
import os
import time

import joblib
import numpy as np
import pandas as pd
try:
    import tensorflow as tf
except Exception:
    tf = None
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import (
    CONFIG_DISPATCHER,
    DEAD_DISPATCHER,
    MAIN_DISPATCHER,
    set_ev_cls,
)
from ryu.lib import hub
from ryu.lib.packet import ethernet, ipv4, packet
from ryu.ofproto import ofproto_v1_3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "ddos_dnn_model.h5")
LEGACY_MODEL_PATH = os.path.join(BASE_DIR, "models", "ddos_dnn.h5")
SCALER_PATH = os.path.join(BASE_DIR, "datasets", "scaler.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "datasets", "feature_names.npy")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "datasets", "label_encoder.pkl")
LOG_PATH = os.path.join(BASE_DIR, "datasets", "sdn_attack_log.csv")
POLL_INTERVAL = 2.0
THRESHOLD = 0.8

# Minimum packets/s rate to bother running the model at all.
# Prevents false negatives from zero-delta poll cycles.
MIN_PKT_RATE_FOR_DETECTION = 100  # pps — well below any real flood, above idle


class DDoSDetectionController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(DDoSDetectionController, self).__init__(*args, **kwargs)
        self.model = self._load_model()
        self.scaler = self._load_scaler()
        self.feature_names = self._load_feature_names()
        self.label_encoder = self._load_label_encoder()
        self.normal_class_index = self._resolve_normal_class_index()

        self.datapaths = {}
        self.mac_to_port = {}
        self.blocked_ips = set()
        self.flow_stats = {}

        self.monitor_thread = hub.spawn(self._monitor)

    # ------------------------------------------------------------------ #
    # Model / artifact loading (unchanged)
    # ------------------------------------------------------------------ #

    def _load_model(self):
        if tf is None:
            self.logger.warning("TensorFlow is unavailable; detection is disabled.")
            return None
        for path in (MODEL_PATH, LEGACY_MODEL_PATH):
            if not os.path.exists(path):
                continue
            try:
                model = tf.keras.models.load_model(path, compile=False)
                self.logger.info(f"Loaded DNN model: {path}")
                return model
            except Exception as exc:
                self.logger.error(f"Failed to load model from {path}: {exc}")
        self.logger.warning("No DNN model found; detection is disabled.")
        return None

    def _load_scaler(self):
        if not os.path.exists(SCALER_PATH):
            self.logger.warning("Scaler not found; detection is disabled.")
            return None
        try:
            scaler = joblib.load(SCALER_PATH)
            self.logger.info(f"Loaded scaler: {SCALER_PATH}")
            return scaler
        except Exception as exc:
            self.logger.error(f"Failed to load scaler: {exc}")
            return None

    def _load_feature_names(self):
        if not os.path.exists(FEATURES_PATH):
            self.logger.warning("Feature names file not found; detection is disabled.")
            return []
        try:
            names = np.load(FEATURES_PATH, allow_pickle=True).tolist()
            self.logger.info(f"Loaded {len(names)} feature names.")
            return names
        except Exception as exc:
            self.logger.error(f"Failed to load feature names: {exc}")
            return []

    def _load_label_encoder(self):
        if not os.path.exists(LABEL_ENCODER_PATH):
            self.logger.warning("Label encoder not found; using fallback class scoring.")
            return None
        try:
            encoder = joblib.load(LABEL_ENCODER_PATH)
            self.logger.info(f"Loaded label encoder: {LABEL_ENCODER_PATH}")
            return encoder
        except Exception as exc:
            self.logger.error(f"Failed to load label encoder: {exc}")
            return None

    def _resolve_normal_class_index(self):
        if self.label_encoder is None or not hasattr(self.label_encoder, "classes_"):
            return None
        try:
            classes = [str(c).strip().lower() for c in self.label_encoder.classes_]
            if "normal" in classes:
                return classes.index("normal")
        except Exception:
            return None
        return None

    # ------------------------------------------------------------------ #
    # OpenFlow event handlers
    # ------------------------------------------------------------------ #

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        if datapath.id not in self.datapaths:
            self.datapaths[datapath.id] = datapath
            self.mac_to_port.setdefault(datapath.id, {})
            self.logger.info("Registered datapath=%s (via features)", datapath.id)

        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                          ofproto.OFPCML_MAX)]
        self.add_flow(datapath, 0, match, actions)

    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def state_change_handler(self, ev):
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            if datapath.id not in self.datapaths:
                self.datapaths[datapath.id] = datapath
                self.mac_to_port.setdefault(datapath.id, {})
                self.logger.info("Registered datapath=%s", datapath.id)
        elif ev.state == DEAD_DISPATCHER:
            if datapath.id in self.datapaths:
                del self.datapaths[datapath.id]
                self.logger.info("Unregistered datapath=%s", datapath.id)

    def add_flow(self, datapath, priority, match, actions, buffer_id=None):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        if buffer_id:
            mod = parser.OFPFlowMod(datapath=datapath, buffer_id=buffer_id,
                                    priority=priority, match=match,
                                    instructions=inst)
        else:
            mod = parser.OFPFlowMod(datapath=datapath, priority=priority,
                                    match=match, instructions=inst)
        datapath.send_msg(mod)

    def _monitor(self):
        while True:
            for datapath in list(self.datapaths.values()):
                self._request_stats(datapath)
            hub.sleep(POLL_INTERVAL)

    def _request_stats(self, datapath):
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match.get("in_port")

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]

        if eth.ethertype == 0x88CC:
            return

        dst = eth.dst
        src = eth.src

        dpid = datapath.id
        self.mac_to_port.setdefault(dpid, {})
        self.mac_to_port[dpid][src] = in_port

        out_port = self.mac_to_port[dpid].get(dst, ofproto.OFPP_FLOOD)
        actions = [parser.OFPActionOutput(out_port)]

        if out_port != ofproto.OFPP_FLOOD:
            ip_pkt = pkt.get_protocol(ipv4.ipv4)
            if ip_pkt:
                # FIX: Check if source is already blocked before installing a
                # forwarding rule — prevents attacker traffic sneaking through
                # before the block rule propagates.
                if ip_pkt.src in self.blocked_ips:
                    return

                match = parser.OFPMatch(
                    in_port=in_port,
                    eth_type=0x0800,
                    ipv4_src=ip_pkt.src,
                    ipv4_dst=ip_pkt.dst,
                    ip_proto=ip_pkt.proto,
                )
            else:
                match = parser.OFPMatch(in_port=in_port, eth_dst=dst, eth_src=src)

            if msg.buffer_id != ofproto.OFP_NO_BUFFER:
                self.add_flow(datapath, 1, match, actions, msg.buffer_id)
                return
            self.add_flow(datapath, 1, match, actions)

        data = None
        if msg.buffer_id == ofproto.OFP_NO_BUFFER:
            data = msg.data

        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=data,
        )
        datapath.send_msg(out)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_reply_handler(self, ev):
        if self.model is None or self.scaler is None or not self.feature_names:
            return

        datapath = ev.msg.datapath
        body = ev.msg.body

        for stat in body:
            if stat.priority == 0:
                continue

            src_ip = stat.match.get("ipv4_src")
            dst_ip = stat.match.get("ipv4_dst")
            if not src_ip or not dst_ip:
                continue
            if src_ip in self.blocked_ips:
                continue

            ip_proto = int(stat.match.get("ip_proto", 0))
            src_port = int(stat.match.get("tcp_src", stat.match.get("udp_src", 0)))
            dst_port = int(stat.match.get("tcp_dst", stat.match.get("udp_dst", 0)))

            flow_id = (datapath.id, src_ip, dst_ip, src_port, dst_port, ip_proto)
            now = time.time()

            duration = float(stat.duration_sec) + float(stat.duration_nsec) / 1e9
            packet_count = int(stat.packet_count)
            byte_count = int(stat.byte_count)

            prev = self.flow_stats.get(flow_id)
            self.flow_stats[flow_id] = {
                "timestamp": now,
                "packet_count": packet_count,
                "byte_count": byte_count,
                "duration": duration,
            }

            # FIX: On first observation we have no delta — store and skip.
            # This is correct; on the SECOND poll we will have a real delta.
            if prev is None:
                self.logger.debug(
                    "First observation for flow %s→%s, skipping (no delta yet)",
                    src_ip, dst_ip,
                )
                continue

            dt = max(now - prev["timestamp"], 1e-6)
            dpkts = max(packet_count - prev["packet_count"], 0)
            dbytes = max(byte_count - prev["byte_count"], 0)

            # FIX: Skip flows with zero delta — these are idle/completed flows
            # that haven't changed since the last poll. Running the model on
            # them produces a near-zero pkt_rate and will never fire, but adds
            # noise and wastes inference time.
            if dpkts == 0:
                self.logger.debug(
                    "Zero delta for flow %s→%s, skipping", src_ip, dst_ip
                )
                continue

            pkt_rate = dpkts / dt
            byte_rate = dbytes / dt

            # FIX: Guard against zero-delta polls producing misleading features.
            # A real SYN flood from hping3 --flood will be 50k–500k pps.
            # If pkt_rate is below our minimum threshold, the flow is idle and
            # the model will never classify it as an attack anyway — skip it.
            if pkt_rate < MIN_PKT_RATE_FOR_DETECTION:
                self.logger.debug(
                    "Flow %s→%s pkt_rate=%.1f below minimum, skipping",
                    src_ip, dst_ip, pkt_rate,
                )
                continue

            self.logger.info(
                "Evaluating flow %s→%s dpkts=%d pkt_rate=%.0f pps",
                src_ip, dst_ip, dpkts, pkt_rate,
            )

            feature_row = self._build_live_feature_row(
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                ip_proto=ip_proto,
                packet_count=packet_count,
                byte_count=byte_count,
                duration=max(duration, 1e-6),
                delta_packets=dpkts,
                delta_bytes=dbytes,
                delta_seconds=dt,
            )

            attack_prob = self._predict_attack_probability(feature_row)

            # Always log the prediction result so we can see what the model says
            self.logger.info(
                "Flow %s→%s attack_prob=%.4f (threshold=%.2f)",
                src_ip, dst_ip, attack_prob, THRESHOLD,
            )

            if attack_prob <= THRESHOLD:
                continue

            self.logger.warning(
                "*** DDoS DETECTED *** dpid=%s src=%s dst=%s proto=%d "
                "pkt_rate=%.0f pps prob=%.4f",
                datapath.id, src_ip, dst_ip, ip_proto, pkt_rate, attack_prob,
            )
            self._log_attack(
                datapath.id, src_ip, dst_ip, src_port, dst_port,
                ip_proto, packet_count, byte_count, duration, attack_prob,
            )
            self.block_source_packet(datapath, src_ip)
            self.blocked_ips.add(src_ip)

    def _build_live_feature_row(
        self,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        ip_proto,
        packet_count,
        byte_count,
        duration,
        delta_packets,
        delta_bytes,
        delta_seconds,
    ):
        pkt_rate = delta_packets / delta_seconds
        byte_rate = delta_bytes / delta_seconds

        # FIX: avg_pkt_size must use delta values only — not cumulative.
        # Cumulative byte_count / cumulative packet_count would be correct too,
        # but using delta keeps it consistent with the poll window.
        avg_pkt_size = (delta_bytes / delta_packets) if delta_packets > 0 else 0.0

        # FIX: SYN Flag Cnt should use delta_packets not cumulative packet_count.
        # The model was trained on per-flow-window features. Using cumulative
        # inflates SYN count for long-running flows and deflates it for new ones.
        syn_flag_cnt = delta_packets if ip_proto == 6 else 0

        duration_us = duration * 1e6  # model expects microseconds

        base = {
            "Src Port": src_port,
            "Dst Port": dst_port,
            "Flow Duration": duration_us,
            "Tot Fwd Pkts": delta_packets,          # FIX: use delta not cumulative
            "Tot Bwd Pkts": 0,
            "TotLen Fwd Pkts": delta_bytes,         # FIX: use delta not cumulative
            "TotLen Bwd Pkts": 0,
            "Fwd Pkt Len Max": avg_pkt_size,
            "Fwd Pkt Len Min": avg_pkt_size,
            "Fwd Pkt Len Mean": avg_pkt_size,
            "Fwd Pkt Len Std": 0,
            "Bwd Pkt Len Max": 0,
            "Bwd Pkt Len Min": 0,
            "Bwd Pkt Len Mean": 0,
            "Bwd Pkt Len Std": 0,
            "Flow Byts/s": byte_rate,
            "Flow Pkts/s": pkt_rate,
            "Flow IAT Mean": 0,
            "Flow IAT Std": 0,
            "Flow IAT Max": 0,
            "Flow IAT Min": 0,
            "Fwd IAT Tot": 0,
            "Fwd IAT Mean": 0,
            "Fwd IAT Std": 0,
            "Fwd IAT Max": 0,
            "Fwd IAT Min": 0,
            "Bwd IAT Tot": 0,
            "Bwd IAT Mean": 0,
            "Bwd IAT Std": 0,
            "Bwd IAT Max": 0,
            "Bwd IAT Min": 0,
            "Fwd PSH Flags": 0,
            "Bwd PSH Flags": 0,
            "Fwd URG Flags": 0,
            "Bwd URG Flags": 0,
            "Fwd Header Len": delta_packets * 20,   # FIX: use delta
            "Bwd Header Len": 0,
            "Fwd Pkts/s": pkt_rate,
            "Bwd Pkts/s": 0,
            "Pkt Len Min": avg_pkt_size,
            "Pkt Len Max": avg_pkt_size,
            "Pkt Len Mean": avg_pkt_size,
            "Pkt Len Std": 0,
            "Pkt Len Var": 0,
            "FIN Flag Cnt": 0,
            "SYN Flag Cnt": syn_flag_cnt,           # FIX: use delta
            "RST Flag Cnt": 0,
            "PSH Flag Cnt": 0,
            "ACK Flag Cnt": 0,
            "URG Flag Cnt": 0,
            "CWE Flag Count": 0,
            "ECE Flag Cnt": 0,
            "Down/Up Ratio": 0,
            "Pkt Size Avg": avg_pkt_size,
            "Fwd Seg Size Avg": avg_pkt_size,
            "Bwd Seg Size Avg": 0,
            "Fwd Byts/b Avg": 0,
            "Fwd Pkts/b Avg": 0,
            "Fwd Blk Rate Avg": 0,
            "Bwd Byts/b Avg": 0,
            "Bwd Pkts/b Avg": 0,
            "Bwd Blk Rate Avg": 0,
            "Subflow Fwd Pkts": delta_packets,      # FIX: use delta
            "Subflow Fwd Byts": delta_bytes,        # FIX: use delta
            "Subflow Bwd Pkts": 0,
            "Subflow Bwd Byts": 0,
            "Init Fwd Win Byts": 0,
            "Init Bwd Win Byts": 0,
            "Fwd Act Data Pkts": delta_packets,     # FIX: use delta
            "Fwd Seg Size Min": avg_pkt_size,
            "Active Mean": 0,
            "Active Std": 0,
            "Active Max": 0,
            "Active Min": 0,
            "Idle Mean": 0,
            "Idle Std": 0,
            "Idle Max": 0,
            "Idle Min": 0,
            "Protocol_0": 1 if ip_proto == 0 else 0,
            "Protocol_6": 1 if ip_proto == 6 else 0,
            "Protocol_17": 1 if ip_proto == 17 else 0,
        }
        return base

    def _predict_attack_probability(self, feature_row):
        frame = pd.DataFrame([feature_row])
        frame = frame.reindex(columns=self.feature_names, fill_value=0)
        frame = frame.apply(pd.to_numeric, errors="coerce").fillna(0)

        scaled = self.scaler.transform(frame)
        prediction = self.model.predict(scaled, verbose=0)

        if prediction.ndim == 2 and prediction.shape[1] > 1:
            probs = prediction[0]
            normal_idx = self.normal_class_index
            if normal_idx is None or normal_idx >= len(probs):
                normal_idx = int(np.argmax(probs)) if len(probs) else 0
            return float(max(0.0, 1.0 - probs[normal_idx]))

        return float(prediction.ravel()[0])

    def block_source_packet(self, datapath, src_ip):
        """Install a high-priority drop rule for attacker source IP."""
        parser = datapath.ofproto_parser
        match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
        actions = []
        self.add_flow(datapath, 100, match, actions)
        self.logger.info("Blocked attacker IP: %s", src_ip)

    def _log_attack(
        self, dpid, src_ip, dst_ip, src_port, dst_port,
        protocol, packet_count, byte_count, duration, probability,
    ):
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        file_exists = os.path.exists(LOG_PATH)
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if not file_exists:
                writer.writerow([
                    "timestamp", "dpid", "src_ip", "dst_ip", "src_port",
                    "dst_port", "protocol", "packet_count", "byte_count",
                    "duration", "attack_probability",
                ])
            writer.writerow([
                int(time.time()), dpid, src_ip, dst_ip, src_port, dst_port,
                protocol, packet_count, byte_count, duration, probability,
            ])

    def ip_to_numeric(self, ip_address):
        try:
            ip_parts = [int(part) for part in ip_address.split(".")]
            return sum(ip_parts[i] << (24 - 8 * i) for i in range(4))
        except Exception:
            return 0