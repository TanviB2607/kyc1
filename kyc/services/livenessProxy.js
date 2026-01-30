import { io } from "socket.io-client";

export function createLivenessProxy() {
  const url = process.env.LIVENESS_URL || "http://127.0.0.1:5002";
  const path = process.env.LIVENESS_PATH || "/socket.io";

  const socket = io(url, {
    path,
    transports: ["websocket"],
    timeout: 10000,
    reconnection: true,
    reconnectionAttempts: 5
  });

  let lastUpdate = null;

  socket.on("server_update", (data) => {
    lastUpdate = data;
  });

  function start() {
    socket.emit("liveness_start");
  }

  function sendFrame(jpegBuffer) {
    socket.emit("liveness_frame", jpegBuffer);
  }

  function finish() {
    socket.emit("liveness_finish");
  }

  function close() {
    socket.disconnect();
  }

  return { socket, start, sendFrame, finish, close, getLastUpdate: () => lastUpdate };
}
