#!/usr/bin/env node
// The same reference agent in Node, to demonstrate that the protocol really is
// language-agnostic: newline-delimited JSON over a TCP socket, nothing else.
//
//     pacman-agent play --agent-cmd "node examples/random_agent.js"

const net = require("net");

const HOST = process.env.PACMAN_AGENT_HOST || "127.0.0.1";
const PORT = parseInt(process.env.PACMAN_AGENT_PORT || "8901", 10);

const sock = net.createConnection({ host: HOST, port: PORT }, () => {
  send({
    type: "hello",
    protocol: 1,
    name: "example-random-node",
    trigger: "decision_point",
    requires: ["position", "maze"],
    strict_moves: true,
  });
});

function send(packet) {
  sock.write(JSON.stringify(packet) + "\n");
}

let buffer = "";
sock.on("data", (chunk) => {
  buffer += chunk.toString();
  let newline;
  while ((newline = buffer.indexOf("\n")) >= 0) {
    const line = buffer.slice(0, newline);
    buffer = buffer.slice(newline + 1);
    if (!line.trim()) continue;
    const packet = JSON.parse(line);
    if (packet.type === "bye") {
      sock.end();
      return;
    }
    if (packet.type !== "state") continue;
    const legal = packet.view.legal_moves;
    const value = legal.length
      ? legal[Math.floor(Math.random() * legal.length)]
      : "HOLD";
    send({ type: "instruction", value });
  }
});
