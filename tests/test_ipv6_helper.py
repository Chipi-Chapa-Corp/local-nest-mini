import errno
import io
import json
import socket
import struct
import threading
import unittest
from unittest.mock import patch

from nest_network_helper import (RawLink, arp_reply, checksum, ipv6_frame, ipv6_tcp_rst,
                                 ipv6_udp_frame, link_local, macbytes, monitor_nest,
                                 neighbor_advertisement, reassert_needed)


class FakeSocket:
    def __init__(self, sends=(), recvs=()):
        self.sends, self.recvs, self.sent, self.closed = list(sends), list(recvs), [], False

    @staticmethod
    def _next(script, value):
        result = script.pop(0) if script else value
        if isinstance(result, BaseException):
            raise result
        return result

    def send(self, frame):
        self._next(self.sends, None)
        self.sent.append(frame)

    def recv(self, _size):
        return self._next(self.recvs, b"frame")

    def close(self):
        self.closed = True


class RawLinkTest(unittest.TestCase):
    def link(self, *openings):
        events, opened = [], []
        script = list(openings)

        def opener(interface):
            self.assertEqual(interface, "eno1")
            result = script.pop(0)
            if isinstance(result, BaseException):
                raise result
            opened.append(result)
            return result
        return RawLink("eno1", lambda **event: events.append(event["kind"]), opener), events, opened

    def test_link_down_waits_rebinds_and_resumes(self):
        down = OSError(errno.ENETDOWN, "Network is down")
        first = FakeSocket(sends=[down])
        second = FakeSocket(sends=[down])
        third = FakeSocket()
        link, events, opened = self.link(
            first, OSError(errno.ENODEV, "No such device"), second, third)
        self.assertFalse(link.send(b"arp"))  # the crash from the service journal
        self.assertTrue(first.closed and link.down)
        self.assertFalse(link.send(b"arp"))  # interface missing while it is re-created
        self.assertFalse(link.send(b"arp"))  # back, but still without carrier
        self.assertTrue(link.send(b"arp"))
        self.assertEqual(third.sent, [b"arp"])
        self.assertEqual(opened, [first, second, third])
        self.assertEqual(events, ["link_down", "link_up"])  # one event per outage
        self.assertFalse(link.down)

    def test_recv_reports_timeout_and_link_errors_as_no_frame(self):
        first = FakeSocket(recvs=[socket.timeout(), OSError(errno.ENETDOWN, "Network is down")])
        second = FakeSocket(recvs=[b"frame"])
        link, events, _ = self.link(first, second)
        self.assertIsNone(link.recv())
        self.assertFalse(link.down)
        self.assertIsNone(link.recv())
        self.assertTrue(link.down)
        self.assertEqual(link.recv(), b"frame")
        self.assertEqual(events, ["link_down"])  # recovered only once a send succeeds

    def test_unexpected_socket_errors_still_raise(self):
        link, _, _ = self.link(FakeSocket(sends=[OSError(errno.EINVAL, "Invalid argument")]))
        with self.assertRaises(OSError):
            link.send(b"arp")
        broken, _, _ = self.link(FakeSocket(sends=[OSError(errno.ENETDOWN, "down")]),
                                 PermissionError(errno.EPERM, "denied"))
        self.assertFalse(broken.send(b"arp"))
        with self.assertRaises(PermissionError):
            broken.send(b"arp")


class IPv6HelperTest(unittest.TestCase):
    def test_offline_start_disconnect_and_reconnect_keep_retrying(self):
        connected, stop = threading.Event(), threading.Event()
        events, states = [], []
        mac = "02:00:00:00:00:01"

        def device(value):
            return io.BytesIO(json.dumps({"mac_address": value}).encode())

        def next_check(seconds):
            states.append(connected.is_set())
            if len(states) == 6:
                stop.set()

        with patch("nest_network_helper.urllib.request.urlopen", side_effect=[
                OSError("No route to host"), device(mac), TimeoutError(), TimeoutError(),
                device(mac), device("02:00:00:00:00:02")]), patch.object(stop, "wait", side_effect=next_check):
            monitor_nest("192.0.2.2", mac, connected,
                         lambda **event: events.append(event["kind"]), stop)
        self.assertEqual(states, [False, True, True, False, True, False])
        self.assertEqual(events, ["nest_disconnected", "nest_connected", "nest_disconnected",
                                  "nest_connected", "nest_identity_mismatch"])
        self.assertFalse(connected.is_set())

    def test_ipv6_tcp_syn_gets_immediate_rst_ack_with_valid_checksum(self):
        pc = macbytes("bc:fc:e7:05:4e:61")
        nest = macbytes("02:00:00:00:00:01")
        src_ip, dst_ip = "2a02:830a:b00b:4300::1234", "2001:4860:4845:400::"
        syn = struct.pack("!HHIIBBHHH", 54321, 443, 1000, 0, 0x50, 0x02, 65535, 0, 0)
        packet6 = (struct.pack("!IHBB", 6 << 28, len(syn), 6, 64)
                   + socket.inet_pton(socket.AF_INET6, src_ip)
                   + socket.inet_pton(socket.AF_INET6, dst_ip) + syn)
        frame = ipv6_tcp_rst(pc, nest, packet6)
        self.assertIsNotNone(frame)
        self.assertEqual(frame[:14], nest + pc + b"\x86\xdd")
        hdr, tcp = frame[14:54], frame[54:]
        self.assertEqual(hdr[6], 6)
        self.assertEqual(socket.inet_ntop(socket.AF_INET6, hdr[8:24]), dst_ip)
        self.assertEqual(socket.inet_ntop(socket.AF_INET6, hdr[24:40]), src_ip)
        s_port, d_port, seq, ack, _off, flags = struct.unpack("!HHIIBB", tcp[:14])
        self.assertEqual((s_port, d_port, seq, ack, flags), (443, 54321, 0, 1001, 0x14))
        pseudo = hdr[8:40] + struct.pack("!I3xB", len(tcp), 6)
        self.assertEqual(checksum(pseudo + tcp), 0)
        # Never reply to an incoming RST.
        rst_in = struct.pack("!HHIIBBHHH", 54321, 443, 1000, 0, 0x50, 0x04, 0, 0, 0)
        self.assertIsNone(ipv6_tcp_rst(pc, nest, packet6[:40] + rst_in))

    def test_ipv6_udp_frame_has_valid_checksum(self):
        pc = macbytes("bc:fc:e7:05:4e:61")
        nest = macbytes("02:00:00:00:00:01")
        frame = ipv6_udp_frame(pc, nest, "2a00:11b4:4110::a", "2a02:830a:b00b:4300::1234",
                               53, 55555, b"dns-reply")
        hdr, udp = frame[14:54], frame[54:]
        self.assertEqual(hdr[6], 17)
        pseudo = hdr[8:40] + struct.pack("!I3xB", len(udp), 17)
        self.assertEqual(checksum(pseudo + udp), 0)

    def test_reassert_needed_triggers_on_router_ra_and_gateway_arp(self):
        pc = macbytes("bc:fc:e7:05:4e:61")
        nest = macbytes("02:00:00:00:00:01")
        gw = macbytes("70:df:f7:d2:88:d6")
        other = macbytes("aa:bb:cc:dd:ee:ff")
        gw_ip = socket.inet_aton("192.168.0.1")
        kwargs = dict(nest_mac=nest, gateway_ip_bytes=gw_ip, gateway_mac=gw, gateway6_mac=gw)
        # Nest ARP request asking for gateway -> reassert ARP.
        arp_req = (b"\xff" * 6 + nest + b"\x08\x06"
                   + struct.pack("!HHBBH", 1, 0x0800, 6, 4, 1)
                   + nest + socket.inet_aton("192.168.0.206") + b"\x00" * 6 + gw_ip)
        self.assertEqual(reassert_needed(arp_req, **kwargs), (True, False))
        # Router ARP reply for gateway -> reassert ARP.
        router_arp = arp_reply(gw, "192.168.0.1", nest, "192.168.0.206")
        self.assertEqual(reassert_needed(router_arp, **kwargs), (True, False))
        # Unrelated ARP -> ignore.
        other_arp = arp_reply(other, "192.168.0.50", nest, "192.168.0.206")
        self.assertEqual(reassert_needed(other_arp, **kwargs), (False, False))
        # Router IPv6 Router Advertisement (ICMPv6 type 134) -> reassert ND.
        ra = ipv6_frame(gw, b"\x33\x33\x00\x00\x00\x01", "fe80::1", "ff02::1",
                        struct.pack("!BBHI", 134, 0, 0, 0) + b"\x00" * 8)
        self.assertEqual(reassert_needed(ra, **kwargs), (False, True))
        # Nest Neighbor Solicitation (ICMPv6 type 135) -> reassert ND.
        ns = ipv6_frame(nest, gw, "fe80::2", "fe80::1",
                        struct.pack("!BBHI", 135, 0, 0, 0) + socket.inet_pton(socket.AF_INET6, "fe80::1"))
        self.assertEqual(reassert_needed(ns, **kwargs), (False, True))
        # Our own unicast NA -> ignore (no loop).
        own_na = neighbor_advertisement(pc, nest, "fe80::1", link_local(nest), pc)
        self.assertEqual(reassert_needed(own_na, **kwargs), (False, False))

    def test_targeted_neighbor_update_has_valid_ipv6_checksum(self):
        pc = macbytes("bc:fc:e7:05:4e:61")
        nest = macbytes("02:00:00:00:00:01")
        router = "fe80::1"
        address = link_local(nest)
        self.assertEqual(address, "fe80::ff:fe00:1")
        packet = neighbor_advertisement(pc, nest, router, address, pc)
        self.assertEqual(packet[:6], nest)  # unicast to the owned device
        self.assertEqual(packet[6:12], pc)  # never teach the switch a moved router MAC
        header, payload = packet[14:54], packet[54:]
        self.assertEqual(header[7], 255)
        self.assertEqual(header[8:24], socket.inet_pton(socket.AF_INET6, router))
        self.assertEqual(header[24:40], socket.inet_pton(socket.AF_INET6, address))
        self.assertEqual(payload[0], 136)
        pseudo = header[8:40] + struct.pack('!I3xB', len(payload), 58)
        self.assertEqual(checksum(pseudo + payload), 0)
        self.assertEqual(payload[-8:], b'\x02\x01' + pc)

    def test_restore_advertises_real_router_mac_to_only_nest(self):
        pc, nest, router = (macbytes(x) for x in
                            ("bc:fc:e7:05:4e:61", "02:00:00:00:00:01", "70:df:f7:d2:88:d6"))
        packet = neighbor_advertisement(pc, nest, "fe80::1", link_local(nest), router)
        self.assertEqual(packet[:12], nest + pc)
        self.assertEqual(packet[-6:], router)


if __name__ == "__main__":
    unittest.main()
