import express from "express";
import crypto from "crypto";
import { createLivenessProxy } from "../services/livenessProxy.js";

const router = express.Router();
const SESS = new Map();

// POST /api/liveness/start
router.post("/start", (req, res) => {
  const sessionId = crypto.randomUUID();
  const proxy = createLivenessProxy();

  proxy.socket.on("connect", () => {
    proxy.start();
  });

  SESS.set(sessionId, proxy);
  res.json({ ok: true, sessionId });
});

// POST /api/liveness/frame/:sessionId  (raw jpeg)
router.post(
  "/frame/:sessionId",
  express.raw({ type: "image/jpeg", limit: "2mb" }),
  (req, res) => {
    const { sessionId } = req.params;
    const proxy = SESS.get(sessionId);

    if (!proxy) return res.status(404).json({ ok: false, error: "session_not_found" });
    if (!Buffer.isBuffer(req.body) || req.body.length < 50) {
      return res.status(400).json({ ok: false, error: "invalid_jpeg" });
    }

    proxy.sendFrame(req.body);
    res.json({ ok: true, update: proxy.getLastUpdate() });
  }
);

// POST /api/liveness/finish/:sessionId
router.post("/finish/:sessionId", (req, res) => {
  const { sessionId } = req.params;
  const proxy = SESS.get(sessionId);

  if (!proxy) return res.status(404).json({ ok: false, error: "session_not_found" });

  proxy.finish();

  setTimeout(() => {
    const update = proxy.getLastUpdate();
    proxy.close();
    SESS.delete(sessionId);
    res.json({ ok: true, update });
  }, 300);
});

export default router;
