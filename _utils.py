"""Utility functions."""

import socket

def recvall(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    pos = 0
    while pos < n:
        nbytes = sock.recv_into(view[pos:])
        if nbytes == 0:
            raise ConnectionError("Connection closed during recv")
        pos += nbytes
    return bytes(buf)